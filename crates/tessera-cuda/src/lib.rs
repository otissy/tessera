//! CUDA backend through the NVIDIA driver API, loaded at runtime (nvcuda.dll / libcuda.so.1): no CUDA toolkit is
//! needed to run, only the driver. Kernels are PTX (kernels/matvec.cu, compiled by nvcc in CI) that the driver
//! compiles for the GPU it finds.

use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;
use tessera_cpu::gpu::{Backend, DevMat};
use tessera_gguf::GgmlType;

type CuResult = i32;
type CuDevice = i32;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevPtr = u64;

/// PTX built from kernels/matvec.cu (empty when this build had neither nvcc nor the checked-in PTX).
pub const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/matvec.ptx"));

macro_rules! api {
    ($($name:ident : fn($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "system" fn($($arg),*) -> CuResult,)* }
        impl Api {
            unsafe fn load(lib: &Lib) -> Result<Api, String> {
                Ok(Api { $($name: std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) -> CuResult>(lib.sym(stringify!($name))?),)* })
            }
        }
    };
}

api! {
    cuInit: fn(u32);
    cuDeviceGetCount: fn(*mut i32);
    cuDeviceGet: fn(*mut CuDevice, i32);
    cuDeviceGetName: fn(*mut c_char, i32, CuDevice);
    cuDeviceTotalMem_v2: fn(*mut usize, CuDevice);
    cuDevicePrimaryCtxRetain: fn(*mut CuContext, CuDevice);
    cuCtxSetCurrent: fn(CuContext);
    cuCtxSynchronize: fn();
    cuMemGetInfo_v2: fn(*mut usize, *mut usize);
    cuModuleLoadData: fn(*mut CuModule, *const c_void);
    cuModuleGetFunction: fn(*mut CuFunction, CuModule, *const c_char);
    cuMemAlloc_v2: fn(*mut CuDevPtr, usize);
    cuMemFree_v2: fn(CuDevPtr);
    cuMemcpyHtoD_v2: fn(CuDevPtr, *const c_void, usize);
    cuMemcpyDtoH_v2: fn(*mut c_void, CuDevPtr, usize);
    cuLaunchKernel: fn(CuFunction, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void);
    cuGetErrorName: fn(CuResult, *mut *const c_char);
}

// ---- the shared library ----

struct Lib(*mut c_void);

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}
#[cfg(unix)]
extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

impl Lib {
    fn open() -> Result<Lib, String> {
        #[cfg(windows)]
        let h = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
        #[cfg(unix)]
        let h = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) };
        #[cfg(not(any(windows, unix)))]
        let h: *mut c_void = std::ptr::null_mut();
        if h.is_null() {
            Err("no NVIDIA driver found (nvcuda.dll / libcuda.so.1)".into())
        } else {
            Ok(Lib(h))
        }
    }

    fn sym(&self, name: &str) -> Result<*mut c_void, String> {
        let c = std::ffi::CString::new(name).unwrap();
        #[cfg(windows)]
        let p = unsafe { GetProcAddress(self.0, c.as_ptr()) };
        #[cfg(unix)]
        let p = unsafe { dlsym(self.0, c.as_ptr()) };
        #[cfg(not(any(windows, unix)))]
        let p: *mut c_void = std::ptr::null_mut();
        if p.is_null() {
            Err(format!("the NVIDIA driver has no {name} (driver too old?)"))
        } else {
            Ok(p)
        }
    }
}

// ---- the backend ----

struct Scratch {
    x: CuDevPtr,
    x_cap: usize,
    y: CuDevPtr,
    y_cap: usize,
}

pub struct Cuda {
    api: Api,
    ctx: CuContext,
    funcs: Vec<(GgmlType, CuFunction)>,
    name: String,
    total: usize,
    bufs: Mutex<Vec<(CuDevPtr, usize)>>,
    scratch: Mutex<Scratch>,
}

// The context is made current on every call; the driver API is thread-safe.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

const KERNELS: &[(GgmlType, &str)] = &[
    (GgmlType::F32, "mv_f32"),
    (GgmlType::F16, "mv_f16"),
    (GgmlType::Bf16, "mv_bf16"),
    (GgmlType::Q4_0, "mv_q4_0"),
    (GgmlType::Q4_1, "mv_q4_1"),
    (GgmlType::Q5_0, "mv_q5_0"),
    (GgmlType::Q5_1, "mv_q5_1"),
    (GgmlType::Q8_0, "mv_q8_0"),
    (GgmlType::Iq4Nl, "mv_iq4_nl"),
    (GgmlType::Q2K, "mv_q2_k"),
    (GgmlType::Q3K, "mv_q3_k"),
    (GgmlType::Q4K, "mv_q4_k"),
    (GgmlType::Q5K, "mv_q5_k"),
    (GgmlType::Q6K, "mv_q6_k"),
    (GgmlType::Iq4Xs, "mv_iq4_xs"),
];

impl Cuda {
    fn check(&self, r: CuResult, what: &str) -> Result<(), String> {
        check(&self.api, r, what)
    }

    /// Open GPU number `index` (0 = the first NVIDIA GPU).
    pub fn open(index: i32) -> Result<Cuda, String> {
        if PTX.trim().is_empty() {
            return Err("this build has no CUDA kernels (built without nvcc and without kernels/matvec.ptx)".into());
        }
        let lib = Lib::open()?;
        // SAFETY: function pointers from the driver with the documented signatures
        let api = unsafe { Api::load(&lib)? };
        std::mem::forget(lib); // keep the driver loaded for the life of the process
        unsafe {
            check(&api, (api.cuInit)(0), "cuInit")?;
            let mut n = 0;
            check(&api, (api.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
            if index >= n {
                return Err(format!("there are {n} NVIDIA GPUs, no number {index}"));
            }
            let mut dev = 0;
            check(&api, (api.cuDeviceGet)(&mut dev, index), "cuDeviceGet")?;
            let mut name = [0 as c_char; 256];
            check(&api, (api.cuDeviceGetName)(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut total = 0usize;
            check(&api, (api.cuDeviceTotalMem_v2)(&mut total, dev), "cuDeviceTotalMem")?;
            let mut ctx = std::ptr::null_mut();
            check(&api, (api.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(&api, (api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let ptx = std::ffi::CString::new(PTX).map_err(|_| "PTX contains a zero byte")?;
            let mut module = std::ptr::null_mut();
            check(&api, (api.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void), "loading the kernels (cuModuleLoadData)")?;
            let mut funcs = Vec::new();
            for (ty, k) in KERNELS {
                let mut f = std::ptr::null_mut();
                let kn = std::ffi::CString::new(*k).unwrap();
                check(&api, (api.cuModuleGetFunction)(&mut f, module, kn.as_ptr()), k)?;
                funcs.push((*ty, f));
            }
            Ok(Cuda {
                api,
                ctx,
                funcs,
                name,
                total,
                bufs: Mutex::new(Vec::new()),
                scratch: Mutex::new(Scratch { x: 0, x_cap: 0, y: 0, y_cap: 0 }),
            })
        }
    }

    fn current(&self) -> Result<(), String> {
        self.check(unsafe { (self.api.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }

    fn alloc(&self, bytes: usize) -> Result<CuDevPtr, String> {
        let mut p = 0;
        self.check(unsafe { (self.api.cuMemAlloc_v2)(&mut p, bytes.max(4)) }, "cuMemAlloc")?;
        Ok(p)
    }
}

fn check(api: &Api, r: CuResult, what: &str) -> Result<(), String> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    unsafe { (api.cuGetErrorName)(r, &mut s) };
    let name = if s.is_null() { format!("error {r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(format!("CUDA {what}: {name}"))
}

impl Backend for Cuda {
    fn name(&self) -> String {
        format!("CUDA: {} ({:.1} GB)", self.name, self.total as f64 / 1e9)
    }

    fn free_memory(&self) -> u64 {
        let (mut free, mut total) = (0usize, 0usize);
        if self.current().is_err() || unsafe { (self.api.cuMemGetInfo_v2)(&mut free, &mut total) } != 0 {
            return 0;
        }
        free as u64
    }

    fn supports(&self, ty: GgmlType) -> bool {
        self.funcs.iter().any(|(t, _)| *t == ty)
    }

    fn upload(&self, bytes: &[u8]) -> Result<usize, String> {
        self.current()?;
        let p = self.alloc(bytes.len())?;
        self.check(unsafe { (self.api.cuMemcpyHtoD_v2)(p, bytes.as_ptr() as *const c_void, bytes.len()) }, "copying weights to the GPU")?;
        let mut bufs = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        bufs.push((p, bytes.len()));
        Ok(bufs.len() - 1)
    }

    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: &[f32], nb: usize, out: &mut [f32]) -> Result<(), String> {
        let f = self.funcs.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f).ok_or_else(|| format!("no CUDA kernel for {ty}"))?;
        assert_eq!(x.len(), nb * cols);
        assert_eq!(out.len(), nb * rows);
        self.current()?;
        let base = self.bufs.lock().unwrap_or_else(|e| e.into_inner())[w.buf].0 + w.offset as u64;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let (xb, yb) = (x.len() * 4, out.len() * 4);
        if s.x_cap < xb {
            if s.x != 0 {
                unsafe { (self.api.cuMemFree_v2)(s.x) };
            }
            s.x = self.alloc(xb)?;
            s.x_cap = xb;
        }
        if s.y_cap < yb {
            if s.y != 0 {
                unsafe { (self.api.cuMemFree_v2)(s.y) };
            }
            s.y = self.alloc(yb)?;
            s.y_cap = yb;
        }
        self.check(unsafe { (self.api.cuMemcpyHtoD_v2)(s.x, x.as_ptr() as *const c_void, xb) }, "copying activations")?;
        let (mut wp, mut xp, mut yp, mut r, mut c) = (base, s.x, s.y, rows as i32, cols as i32);
        let mut params: [*mut c_void; 5] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        const WARPS: u32 = 4;
        let grid_x = (rows as u32).div_ceil(WARPS);
        self.check(
            unsafe { (self.api.cuLaunchKernel)(f, grid_x, nb as u32, 1, 32 * WARPS, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()) },
            "launching a kernel",
        )?;
        self.check(unsafe { (self.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, s.y, yb) }, "copying results back")?;
        Ok(())
    }
}
