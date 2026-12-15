//! CUDA backend through the NVIDIA driver API, loaded at runtime (nvcuda.dll / libcuda.so.1): no CUDA toolkit is
//! needed to run, only the driver. Kernels are PTX (kernels/matvec.cu, compiled by nvcc in CI) that the driver
//! compiles for the GPU it finds.

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Mutex;
use tessera_cpu::gpu::{norm_chain_steps, Backend, DevF, DevMat, GdnPass, Graph, MoePass, NormChain, QkvPost};
use tessera_gguf::GgmlType;

type CuResult = i32;
type CuDevice = i32;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevPtr = u64;

/// PTX built from kernels/matvec.cu (empty when this build had neither nvcc nor the checked-in PTX).
pub const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/matvec.ptx"));
/// Tensor-core kernels (kernels/gemm.cu, compute_70); empty when not built.
pub const GEMM_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/gemm.ptx"));
/// int8 tensor-core kernels (kernels/mmq.cu, compute_80); empty when not built.
pub const MMQ_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mmq.ptx"));

/// The PTX of module `name` (matvec, gemm, mmq): from TESSERA_PTX_DIR/<name>.ptx when that is set and the file
/// exists (to try kernel changes without rebuilding Tessera: same kernel names and arguments), else the built-in one.
fn ptx_text(name: &str, built_in: &'static str) -> std::borrow::Cow<'static, str> {
    if let Some(dir) = std::env::var_os("TESSERA_PTX_DIR") {
        let p = std::path::Path::new(&dir).join(format!("{name}.ptx"));
        if let Ok(t) = std::fs::read_to_string(&p) {
            eprintln!("tessera: CUDA kernels from {}", p.display());
            return t.into();
        }
    }
    built_in.into()
}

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
    cuDeviceGetAttribute: fn(*mut i32, i32, CuDevice);
    cuDevicePrimaryCtxRetain: fn(*mut CuContext, CuDevice);
    cuCtxSetCurrent: fn(CuContext);
    cuCtxSynchronize: fn();
    cuMemGetInfo_v2: fn(*mut usize, *mut usize);
    cuModuleLoadData: fn(*mut CuModule, *const c_void);
    cuModuleGetFunction: fn(*mut CuFunction, CuModule, *const c_char);
    cuMemAlloc_v2: fn(*mut CuDevPtr, usize);
    cuMemFree_v2: fn(CuDevPtr);
    cuMemcpyHtoD_v2: fn(CuDevPtr, *const c_void, usize);
    cuMemcpyHtoDAsync_v2: fn(CuDevPtr, *const c_void, usize, *mut c_void);
    cuMemcpyDtoH_v2: fn(*mut c_void, CuDevPtr, usize);
    cuLaunchKernel: fn(CuFunction, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void);
    cuGetErrorName: fn(CuResult, *mut *const c_char);
    cuStreamCreate: fn(*mut *mut c_void, u32);
    cuStreamSynchronize: fn(*mut c_void);
    cuStreamQuery: fn(*mut c_void);
    cuStreamBeginCapture_v2: fn(*mut c_void, u32);
    cuStreamEndCapture: fn(*mut c_void, *mut *mut c_void);
    cuGraphInstantiateWithFlags: fn(*mut *mut c_void, *mut c_void, u64);
    cuGraphExecUpdate_v2: fn(*mut c_void, *mut c_void, *mut [u64; 3]);
    cuGraphLaunch: fn(*mut c_void, *mut c_void);
    cuGraphDestroy: fn(*mut c_void);
    cuGraphExecDestroy: fn(*mut c_void);
    cuEventCreate: fn(*mut *mut c_void, u32);
    cuEventRecord: fn(*mut c_void, *mut c_void);
    cuEventSynchronize: fn(*mut c_void);
    cuEventElapsedTime: fn(*mut f32, *mut c_void, *mut c_void);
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

/// TESSERA_CUDA_PROFILE=1: every kernel is timed with a pair of events (graphs off).
struct Prof {
    ev: [*mut c_void; 2],
    /// (label, milliseconds, launches)
    table: Vec<(String, f64, u64)>,
}

/// The recorded forward pass (CUDA Graph) replayed every token.
struct Replay {
    exec: *mut c_void,
    /// what the recording was made for (None: it used values that change, so it can't be replayed)
    key: Option<u64>,
    /// `Cuda::moved` when it was made
    moved: u64,
}

pub struct Cuda {
    api: Api,
    ctx: CuContext,
    /// all kernels go to this stream (so they can be recorded)
    stream: *mut c_void,
    /// recordings by slot (key >> 16: session and segment of the pass)
    replay: Mutex<std::collections::HashMap<u64, Replay>>,
    graphs: bool,
    /// device int with the current position (read by the _p kernels), the value last written (-1: none)
    pos_dev: CuDevPtr,
    /// one counter per KV head for flash_decode2's in-kernel merge (zero between launches)
    cnt_dev: CuDevPtr,
    pos_now: AtomicI64,
    /// false once the current recording used an immediate position
    replayable: AtomicBool,
    /// bumped whenever a scratch buffer is reallocated (recordings that use the old one are stale)
    moved: AtomicU64,
    funcs: Vec<(GgmlType, CuFunction)>,
    /// faster kernels (decode once, up to 8 tokens per weight pass) for the common formats
    fast: Vec<(GgmlType, CuFunction)>,
    /// single-token kernels on 8-bit activations with dp4a, plus the activation quantiser
    dp4a: Vec<(GgmlType, CuFunction)>,
    /// the same with gate, up and the GLU in one pass
    dp4a_glu: Vec<(GgmlType, CuFunction)>,
    /// mixture of experts: products whose matrix is picked by an expert id in GPU memory (f32 and dp4a), and the
    /// fused gate/up/GLU one
    mv_id: Vec<(GgmlType, CuFunction)>,
    dp4a_id: Vec<(GgmlType, CuFunction)>,
    dp4a_id_glu: Vec<(GgmlType, CuFunction)>,
    /// (activation, length) the 8-bit scratch holds now: q/k/v and gate/up read the same input, quantise it once.
    /// Cleared by every other launch and every copy to the GPU.
    q8_src: Mutex<Option<(u64, usize)>>,
    /// (activation, length, xq, xd) of an 8-bit copy kept elsewhere in the scratch (the GLU output's)
    q8_y: Mutex<Option<(u64, usize, u64, u64)>>,
    quantize: Option<CuFunction>,
    /// device scratch for the 8-bit activation (capacity in values)
    q8: Mutex<(u64, u64, usize)>,
    /// tensor cores: unpack-to-f16 kernels per format, to_f16, gemm_f16; scratch (w f16, x f16) with capacities
    deq: Vec<(GgmlType, CuFunction)>,
    to_f16: Option<CuFunction>,
    gemm: Option<CuFunction>,
    /// the tiled tensor-core GEMM (shared-memory slices, double-buffered); t2: 128 x 128 tiles for long prompts
    gemm_t: Option<CuFunction>,
    gemm_t2: Option<CuFunction>,
    /// flash attention on tensor cores for prompts (f16 cache), by head size 64 / 128
    flash_tc: Vec<(usize, CuFunction)>,
    /// tensor-core GEMM straight from the quantised weights (no unpack pass), per format
    gemm_q: Vec<(GgmlType, CuFunction)>,
    /// int8 tensor cores (Ampere+): token quantiser and products per format; scratch (xq, xd, xs, capacity in values)
    /// and which activation it holds
    mmq_quant: Option<CuFunction>,
    mmq: Vec<(GgmlType, CuFunction)>,
    mmq_buf: Mutex<(u64, u64, u64, usize)>,
    mmq_src: Mutex<Option<(u64, usize)>>,
    /// the activation the f16 scratch holds a copy of: (source, values, scratch); matrices on the same input (q, k,
    /// v; gate, up) convert it once
    f16_src: Mutex<Option<(u64, usize, u64)>>,
    /// delta-net prompt scratch (conv output): address, floats
    gdn_tmp: Mutex<(u64, usize)>,
    /// unpack to f16, 16 values per thread
    deq16: Vec<(GgmlType, CuFunction)>,
    f16s: Mutex<(u64, usize, u64, usize)>,
    ops: Vec<(&'static str, CuFunction)>,
    name: String,
    total: usize,
    bufs: Mutex<Vec<(CuDevPtr, usize)>>,
    scratch: Mutex<Scratch>,
    /// kernel names for the profiler
    names: Vec<(CuFunction, String)>,
    /// streaming multiprocessors (to size the flash attention key splits)
    sms: usize,
    flash: bool,
    prof: Option<Mutex<Prof>>,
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
            let mut sms = 0i32;
            // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            if (api.cuDeviceGetAttribute)(&mut sms, 16, dev) != 0 {
                sms = 16;
            }
            let mut ctx = std::ptr::null_mut();
            check(&api, (api.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(&api, (api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let mut stream = std::ptr::null_mut();
            check(&api, (api.cuStreamCreate)(&mut stream, 1), "cuStreamCreate")?;
            let ptx = std::ffi::CString::new(ptx_text("matvec", PTX).into_owned()).map_err(|_| "PTX contains a zero byte")?;
            let mut module = std::ptr::null_mut();
            check(&api, (api.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void), "loading the kernels (cuModuleLoadData)")?;
            let mut funcs = Vec::new();
            for (ty, k) in KERNELS {
                let mut f = std::ptr::null_mut();
                let kn = std::ffi::CString::new(*k).unwrap();
                check(&api, (api.cuModuleGetFunction)(&mut f, module, kn.as_ptr()), k)?;
                funcs.push((*ty, f));
            }
            let mut fast = Vec::new();
            for (ty, k) in [(GgmlType::Q8_0, "mvf_q8_0"), (GgmlType::Q4_0, "mvf_q4_0"), (GgmlType::Q4K, "mvf_q4_k"), (GgmlType::Q5K, "mvf_q5_k"), (GgmlType::Q6K, "mvf_q6_k")] {
                let mut f = std::ptr::null_mut();
                let kn = std::ffi::CString::new(k).unwrap();
                if std::env::var_os("TESSERA_CUDA_SIMPLE").is_none() && (api.cuModuleGetFunction)(&mut f, module, kn.as_ptr()) == 0 {
                    fast.push((ty, f));
                }
            }
            let get = |k: &str| {
                let mut f = std::ptr::null_mut();
                let kn = std::ffi::CString::new(k).unwrap();
                ((api.cuModuleGetFunction)(&mut f, module, kn.as_ptr()) == 0).then_some(f)
            };
            let quantize = get("quantize_q8").filter(|_| std::env::var_os("TESSERA_CUDA_NO_DP4A").is_none());
            let mut mv_id = Vec::new();
            for (ty, k) in KERNELS {
                if let Some(f) = get(&k.replacen("mv_", "mv_id_", 1)) {
                    mv_id.push((*ty, f));
                }
            }
            let (mut dp4a_id, mut dp4a_id_glu) = (Vec::new(), Vec::new());
            let mut dp4a = Vec::new();
            let mut dp4a_glu = Vec::new();
            if quantize.is_some() {
                for (ty, k) in [(GgmlType::Q8_0, "q8_0"), (GgmlType::Q4_0, "q4_0"), (GgmlType::Q4K, "q4_k"), (GgmlType::Q5K, "q5_k"), (GgmlType::Q6K, "q6_k")] {
                    if let Some(f) = get(&format!("mvq_{k}")) {
                        dp4a.push((ty, f));
                    }
                    if let Some(f) = get(&format!("mvq_glu_{k}")).filter(|_| std::env::var_os("TESSERA_CUDA_NO_FUSE").is_none()) {
                        dp4a_glu.push((ty, f));
                    }
                    if let Some(f) = get(&format!("mvq_id_{k}")) {
                        dp4a_id.push((ty, f));
                    }
                    if let Some(f) = get(&format!("mvq_id_glu_{k}")) {
                        dp4a_id_glu.push((ty, f));
                    }
                }
            }
            // tensor cores (Volta and newer): a second module; older GPUs can't load it and keep the plain kernels
            let (mut deq, mut to_f16, mut gemm, mut gemm_t, mut gemm_t2) = (Vec::new(), None, None, None, None);
            let mut flash_tc = Vec::new();
            let mut gemm_q = Vec::new();
            let mut deq16 = Vec::new();
            if !GEMM_PTX.trim().is_empty() && std::env::var_os("TESSERA_CUDA_NO_TC").is_none() {
                let src = std::ffi::CString::new(ptx_text("gemm", GEMM_PTX).into_owned()).map_err(|_| "PTX contains a zero byte")?;
                let mut gm = std::ptr::null_mut();
                if (api.cuModuleLoadData)(&mut gm, src.as_ptr() as *const c_void) == 0 {
                    let g2 = |k: &str| {
                        let mut f = std::ptr::null_mut();
                        let kn = std::ffi::CString::new(k).unwrap();
                        ((api.cuModuleGetFunction)(&mut f, gm, kn.as_ptr()) == 0).then_some(f)
                    };
                    for (ty, k) in [(GgmlType::Q8_0, "deq_q8_0"), (GgmlType::Q4_0, "deq_q4_0"), (GgmlType::Q4K, "deq_q4_k"), (GgmlType::Q5K, "deq_q5_k"), (GgmlType::Q6K, "deq_q6_k"), (GgmlType::F16, "deq_f16"), (GgmlType::F32, "deq_f32")] {
                        if let Some(f) = g2(k) {
                            deq.push((ty, f));
                        }
                    }
                    to_f16 = g2("to_f16");
                    gemm = g2("gemm_f16");
                    gemm_t = g2("gemm_f16_t").filter(|_| std::env::var_os("TESSERA_CUDA_NO_TILED").is_none());
                    gemm_t2 = g2("gemm_f16_t2").filter(|_| std::env::var_os("TESSERA_CUDA_NO_TILED2").is_none());
                    if std::env::var_os("TESSERA_CUDA_NO_GEMMQ").is_none() {
                        for (ty, k) in [
                            (GgmlType::Q8_0, "q8_0"),
                            (GgmlType::Q4_0, "q4_0"),
                            (GgmlType::Q4K, "q4_k"),
                            (GgmlType::Q5K, "q5_k"),
                            (GgmlType::Q6K, "q6_k"),
                            (GgmlType::F16, "f16"),
                            (GgmlType::F32, "f32"),
                        ] {
                            if let Some(f) = g2(&format!("gemm_q_{k}")) {
                                gemm_q.push((ty, f));
                            }
                        }
                    }
                    for (ty, k) in [(GgmlType::Q8_0, "q8_0"), (GgmlType::Q4_0, "q4_0"), (GgmlType::Q4K, "q4_k"), (GgmlType::Q5K, "q5_k"), (GgmlType::Q6K, "q6_k")] {
                        if let Some(f) = g2(&format!("deq16_{k}")) {
                            deq16.push((ty, f));
                        }
                    }
                    if std::env::var_os("TESSERA_CUDA_NO_FLASH_TC").is_none() {
                        for hd in [64usize, 128, 256] {
                            if let Some(f) = g2(&format!("flash_tc_{hd}")) {
                                flash_tc.push((hd, f));
                            }
                        }
                    }
                }
            }
            // int8 tensor cores (Ampere and newer): a third module; older GPUs can't load it
            let (mut mmq_quant, mut mmq) = (None, Vec::new());
            // on by default (TESSERA_CUDA_MMQ=0: off): from 65 tokens it beats unpacking to f16 (Qwen3-0.6B 512-token
            // prompt: 7,550 vs 6,080 tok/s on an RTX 3050)
            if !MMQ_PTX.trim().is_empty() && std::env::var("TESSERA_CUDA_MMQ").map_or(true, |v| v != "0") {
                let src = std::ffi::CString::new(ptx_text("mmq", MMQ_PTX).into_owned()).map_err(|_| "PTX contains a zero byte")?;
                let mut mm = std::ptr::null_mut();
                if (api.cuModuleLoadData)(&mut mm, src.as_ptr() as *const c_void) == 0 {
                    let g3 = |k: &str| {
                        let mut f = std::ptr::null_mut();
                        let kn = std::ffi::CString::new(k).unwrap();
                        ((api.cuModuleGetFunction)(&mut f, mm, kn.as_ptr()) == 0).then_some(f)
                    };
                    mmq_quant = g3("quantize_q8_1");
                    for (ty, k) in [(GgmlType::Q8_0, "q8_0"), (GgmlType::Q4_0, "q4_0"), (GgmlType::Q4K, "q4_k"), (GgmlType::Q5K, "q5_k"), (GgmlType::Q6K, "q6_k")] {
                        if let Some(f) = g3(&format!("mmq_{k}")) {
                            mmq.push((ty, f));
                        }
                    }
                    // one-pass prompt attention (same blocks and arguments as flash_tc), head sizes 64 and 128;
                    // TESSERA_CUDA_FLASH1=1 keeps the two-pass kernel
                    if std::env::var_os("TESSERA_CUDA_FLASH1").is_none() && std::env::var_os("TESSERA_CUDA_NO_FLASH_TC").is_none() {
                        for hd in [64usize, 128] {
                            if let Some(f) = g3(&format!("flash2_{hd}")) {
                                flash_tc.retain(|(m, _)| *m != hd);
                                flash_tc.push((hd, f));
                            }
                        }
                    }
                }
            }
            // whole-layer kernels: optional, older PTX may not have them
            let mut ops = Vec::new();
            for k in [
                "rms_norm", "rope", "attention", "add", "add_bias", "glu", "store_kv", "attention2", "rope_x", "store_kv_x", "attention2_x", "flash_attn_64",
                "flash_attn_128", "flash_attn_256", "flash_combine", "add_rms_norm", "qkv_post", "moe_route", "moe_combine", "qkv_post_h",
                "qkv_post_w", "qkv_post_w_h",
                "flash_attn_h_64", "flash_attn_h_128", "flash_attn_h_256", "flash_decode_64", "flash_decode_128", "flash_decode_256",
                "flash_decode_h_64", "flash_decode_h_128", "flash_decode_h_256", "rms_norm_q8", "mvq3", "flash_decode2_64",
                "flash_decode2_128", "flash_decode2_256", "flash_decode2_h_64", "flash_decode2_h_128", "flash_decode2_h_256",
                "mvq_glu_q8_q8_0", "mvq_glu_q8_q4_0", "mvq_glu_q8_q4_k", "mvq_glu_q8_q5_k", "mvq_glu_q8_q6_k", "gdn_conv", "gdn_rec_64", "gdn_rec_128",
                "gdn_rec_256", "gdn_norm", "split_gate", "mul_sigmoid", "gdn_conv_par", "gdn_hist", "gdn_qknorm", "gdn_rec2_64",
                "gdn_rec2_128", "gdn_rec2_256", "attention2_x512", "scale", "glu_rows", "attn_dec_w_128",
                "attn_dec_w_256", "attn_dec_w_512", "attn_dec_w_h_128", "attn_dec_w_h_256", "flash_combine_w", "norm_chain", "mv_glu_row_f32",
                "mv_glu_row_f16",
            ] {
                let mut f = std::ptr::null_mut();
                let kn = std::ffi::CString::new(k).unwrap();
                if (api.cuModuleGetFunction)(&mut f, module, kn.as_ptr()) == 0 {
                    ops.push((k, f));
                }
            }
            let mut pos_dev = 0;
            check(&api, (api.cuMemAlloc_v2)(&mut pos_dev, 256), "cuMemAlloc")?;
            let mut cnt_dev = 0;
            check(&api, (api.cuMemAlloc_v2)(&mut cnt_dev, 4096 * 4), "cuMemAlloc")?;
            let zeros = vec![0u8; 4096 * 4];
            check(&api, (api.cuMemcpyHtoD_v2)(cnt_dev, zeros.as_ptr() as *const c_void, zeros.len()), "copying to the GPU")?;
            let mut names: Vec<(CuFunction, String)> = Vec::new();
            for (ty, f) in funcs.iter().chain(&fast).chain(&dp4a).chain(&deq) {
                names.push((*f, format!("{ty}")));
            }
            for (ty, k) in KERNELS {
                if let Some(e) = names.iter_mut().find(|(f, _)| funcs.iter().any(|(t, g)| t == ty && g == f)) {
                    e.1 = k.to_string();
                }
            }
            let kind = |list: &Vec<(GgmlType, CuFunction)>, pre: &str, names: &mut Vec<(CuFunction, String)>| {
                for (ty, f) in list {
                    if let Some(e) = names.iter_mut().find(|(g, _)| g == f) {
                        e.1 = format!("{pre}{ty}");
                    }
                }
            };
            kind(&fast, "fast ", &mut names);
            kind(&dp4a, "dp4a ", &mut names);
            for (ty, f) in &dp4a_glu {
                names.push((*f, format!("dp4a gate+up+glu {ty}")));
            }
            for (ty, f) in &mv_id {
                names.push((*f, format!("experts {ty}")));
            }
            for (ty, f) in &dp4a_id {
                names.push((*f, format!("experts dp4a {ty}")));
            }
            for (ty, f) in &dp4a_id_glu {
                names.push((*f, format!("experts dp4a gate+up+glu {ty}")));
            }
            kind(&deq, "unpack ", &mut names);
            for (ty, f) in &mmq {
                names.push((*f, format!("mmq {ty} (int8 tensor cores)")));
            }
            if let Some(f) = mmq_quant {
                names.push((f, "quantize_q8_1".to_string()));
            }
            for (ty, f) in &deq16 {
                names.push((*f, format!("unpack {ty} (16 per thread)")));
            }
            for (ty, f) in &gemm_q {
                names.push((*f, format!("gemm from {ty} (tensor cores)")));
            }
            for (hd, f) in &flash_tc {
                names.push((*f, format!("flash attention, tensor cores, head {hd}")));
            }
            for (f, n) in [(quantize, "quantize_q8"), (to_f16, "to_f16"), (gemm, "gemm_f16 (tensor cores)"), (gemm_t, "gemm_f16_t (tensor cores, tiled)"), (gemm_t2, "gemm_f16_t2 (tensor cores, 128x128)")] {
                if let Some(f) = f {
                    names.push((f, n.to_string()));
                }
            }
            for (k, f) in &ops {
                names.push((*f, k.to_string()));
            }
            let prof = if std::env::var_os("TESSERA_CUDA_PROFILE").is_some() {
                let mut ev = [std::ptr::null_mut(); 2];
                for e in ev.iter_mut() {
                    check(&api, (api.cuEventCreate)(e, 0), "cuEventCreate")?;
                }
                Some(Mutex::new(Prof { ev, table: Vec::new() }))
            } else {
                None
            };
            // the 8-bit activation scratch, big enough for any model up front (growing it means a sync, which a
            // recording can't contain)
            const Q8_CAP: usize = 1 << 17;
            let (mut q8x, mut q8d) = (0, 0);
            check(&api, (api.cuMemAlloc_v2)(&mut q8x, Q8_CAP), "cuMemAlloc")?;
            // (two floats per 32 values: the scale and the scaled sum)
            check(&api, (api.cuMemAlloc_v2)(&mut q8d, Q8_CAP / 32 * 8), "cuMemAlloc")?;
            Ok(Cuda {
                api,
                ctx,
                stream,
                replay: Mutex::new(std::collections::HashMap::new()),
                graphs: std::env::var_os("TESSERA_CUDA_NO_GRAPHS").is_none() && prof.is_none(),
                pos_dev,
                cnt_dev,
                pos_now: AtomicI64::new(-1),
                replayable: AtomicBool::new(false),
                moved: AtomicU64::new(0),
                funcs,
                fast,
                dp4a,
                dp4a_glu,
                mv_id,
                dp4a_id,
                dp4a_id_glu,
                q8_src: Mutex::new(None),
                q8_y: Mutex::new(None),
                quantize,
                q8: Mutex::new((q8x, q8d, Q8_CAP)),
                deq,
                to_f16,
                gemm,
                gemm_t,
                gemm_t2,
                flash_tc,
                gemm_q,
                mmq_quant,
                mmq,
                mmq_buf: Mutex::new((0, 0, 0, 0)),
                mmq_src: Mutex::new(None),
                f16_src: Mutex::new(None),
                gdn_tmp: Mutex::new((0, 0)),
                deq16,
                f16s: Mutex::new((0, 0, 0, 0)),
                ops,
                name,
                total,
                bufs: Mutex::new(Vec::new()),
                scratch: Mutex::new(Scratch { x: 0, x_cap: 0, y: 0, y_cap: 0 }),
                names,
                prof,
                sms: sms.max(1) as usize,
                flash: std::env::var_os("TESSERA_CUDA_NO_FLASH").is_none(),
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

/// Kernel arguments: each value is copied into a slot and passed by address, as cuLaunchKernel wants.
struct Args {
    slots: Vec<[u8; 8]>,
}

impl Args {
    fn new() -> Args {
        Args { slots: Vec::with_capacity(16) }
    }
    fn p(mut self, v: u64) -> Args {
        self.slots.push(v.to_le_bytes());
        self
    }
    fn i(mut self, v: i32) -> Args {
        let mut s = [0u8; 8];
        s[..4].copy_from_slice(&v.to_le_bytes());
        self.slots.push(s);
        self
    }
    fn f(mut self, v: f32) -> Args {
        let mut s = [0u8; 8];
        s[..4].copy_from_slice(&v.to_le_bytes());
        self.slots.push(s);
        self
    }
}

impl Cuda {
    fn op(&self, name: &str) -> Result<CuFunction, String> {
        self.ops.iter().find(|(n, _)| *n == name).map(|(_, f)| *f).ok_or_else(|| format!("this CUDA build has no {name} kernel"))
    }

    fn launch(&self, f: CuFunction, grid: (u32, u32), block: u32, a: Args) -> Result<(), String> {
        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.q8_y.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.mmq_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.f16_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.launch_keep(f, grid, block, a)
    }

    /// `launch` that keeps the 8-bit copy of the activation valid (for kernels that only read it).
    fn launch_keep(&self, f: CuFunction, grid: (u32, u32), block: u32, mut a: Args) -> Result<(), String> {
        let mut ptrs: Vec<*mut c_void> = a.slots.iter_mut().map(|s| s.as_mut_ptr() as *mut c_void).collect();
        let mut prof = self.prof.as_ref().map(|p| p.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(p) = &prof {
            self.check(unsafe { (self.api.cuEventRecord)(p.ev[0], self.stream) }, "cuEventRecord")?;
        }
        self.check(
            unsafe { (self.api.cuLaunchKernel)(f, grid.0.max(1), grid.1.max(1), 1, block, 1, 1, 0, self.stream, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            "launching a kernel",
        )?;
        if let Some(p) = &mut prof {
            let mut ms = 0f32;
            unsafe {
                self.check((self.api.cuEventRecord)(p.ev[1], self.stream), "cuEventRecord")?;
                self.check((self.api.cuEventSynchronize)(p.ev[1]), "cuEventSynchronize")?;
                self.check((self.api.cuEventElapsedTime)(&mut ms, p.ev[0], p.ev[1]), "cuEventElapsedTime")?;
            }
            let name = self.names.iter().find(|(g, _)| *g == f).map_or("?", |(_, n)| n.as_str());
            let label = format!("{name} [{}x{}]", grid.0.max(1), grid.1.max(1));
            match p.table.iter_mut().find(|e| e.0 == label) {
                Some(e) => {
                    e.1 += ms as f64;
                    e.2 += 1;
                }
                None => p.table.push((label, ms as f64, 1)),
            }
        }
        Ok(())
    }

    /// y = W x for nb activations already on the GPU (queued, no wait)
    #[allow(clippy::too_many_arguments)]
    fn launch_matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: u64, y: u64, nb: usize) -> Result<(), String> {
        const WARPS: u32 = 4;
        let gx = (rows as u32).div_ceil(WARPS);
        // 65+ tokens on the int8 tensor cores (Ampere+): tokens rounded to 8 bits once per input, products straight
        // from the quantised weights
        // (from 65 tokens: a tile is 128 tokens wide; 16 to 64 go to the f16 kernels below)
        if nb > 64 && cols % 128 == 0 {
            if let (Some(q), Some(f)) = (self.mmq_quant, self.mmq.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f)) {
                let n = nb * cols;
                let mut b = self.mmq_buf.lock().unwrap_or_else(|e| e.into_inner());
                if b.3 < n {
                    // grow without freeing (queued or recorded work may still use the old buffers)
                    let cap = n.next_power_of_two().max(1 << 16);
                    *b = (self.alloc(cap)?, self.alloc(cap / 32 * 4)?, self.alloc(cap / 32 * 4)?, cap);
                    self.moved.fetch_add(1, Ordering::Relaxed);
                }
                let (xq, xd, xs) = (b.0, b.1, b.2);
                drop(b);
                if *self.mmq_src.lock().unwrap_or_else(|e| e.into_inner()) != Some((x, n)) {
                    self.launch(q, ((n as u32 / 32).div_ceil(4), 1), 128, Args::new().p(x).p(xq).p(xd).p(xs).i(n as i32))?;
                    *self.mmq_src.lock().unwrap_or_else(|e| e.into_inner()) = Some((x, n));
                }
                let a = Args::new().p(self.base(w)).p(xq).p(xd).p(xs).p(y).i(rows as i32).i(cols as i32).i(nb as i32);
                // 128 weight rows x 128 tokens per block, 8 warps (kernels/mmq.cu)
                return self.launch_keep(f, ((rows as u32).div_ceil(128), (nb as u32).div_ceil(128)), 256, a);
            }
        }
        // 16 to 64 tokens straight from the quantised weights on the tensor cores (one 64-token tile, so every weight
        // is unpacked once; for more tokens unpacking W to f16 first costs less than unpacking it per tile)
        if (16..=64).contains(&nb) && cols % 32 == 0 {
            if let Some(f) = self.gemm_q.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f) {
                let a = Args::new().p(self.base(w)).p(x).p(y).i(rows as i32).i(cols as i32).i(nb as i32);
                return self.launch(f, ((rows as u32).div_ceil(128), (nb as u32).div_ceil(64)), 256, a);
            }
        }
        // a batch of 16+ tokens: unpack W to f16 once, tensor cores multiply (prompt processing)
        if nb >= 16 && rows % 16 == 0 && cols % 16 == 0 && rows <= 65535 {
            if let (Some(dq), Some(tf), Some(gm)) = (self.deq.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f), self.to_f16, self.gemm) {
                let nbp = nb.div_ceil(16) * 16;
                let mut sc = self.f16s.lock().unwrap_or_else(|e| e.into_inner());
                // grow without freeing (queued or recorded work may still use the old buffers)
                if sc.1 < rows * cols {
                    sc.1 = rows * cols;
                    sc.0 = self.alloc(sc.1 * 2)?;
                    self.moved.fetch_add(1, Ordering::Relaxed);
                }
                if sc.3 < nbp * cols {
                    sc.3 = nbp * cols;
                    sc.2 = self.alloc(sc.3 * 2)?;
                    self.moved.fetch_add(1, Ordering::Relaxed);
                }
                let (wf, xf) = (sc.0, sc.2);
                drop(sc);
                // these kernels write only the scratch and y: the converted input stays valid for the next matrix
                // on the same input (y is never that input); other cached copies are dropped as usual
                *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *self.q8_y.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *self.mmq_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
                match self.deq16.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f).filter(|_| cols % 32 == 0) {
                    Some(d16) => self.launch_keep(d16, ((cols as u32 / 16).div_ceil(256), rows as u32), 256, Args::new().p(self.base(w)).p(wf).i(rows as i32).i(cols as i32))?,
                    None => self.launch_keep(dq, ((cols as u32).div_ceil(256), rows as u32), 256, Args::new().p(self.base(w)).p(wf).i(rows as i32).i(cols as i32))?,
                }
                let total = nbp * cols;
                let src = (x, nb * cols, xf);
                let mut fs = self.f16_src.lock().unwrap_or_else(|e| e.into_inner());
                if *fs != Some(src) || y == x {
                    self.launch_keep(tf, ((total as u32).div_ceil(256), 1), 256, Args::new().p(x).p(xf).i((nb * cols) as i32).i(total as i32))?;
                    *fs = Some(src);
                }
                drop(fs);
                let a = Args::new().p(wf).p(xf).p(y).i(rows as i32).i(cols as i32).i(nbp as i32).i(nb as i32);
                // 128 x 128 tiles only when there are enough of them to fill the GPU (about 4 per SM)
                let big_tiles = rows.div_ceil(128) * nbp.div_ceil(128);
                if y == x {
                    // in place: the input copy is gone after this
                    *self.f16_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
                }
                if let Some(g2) = self.gemm_t2.filter(|_| cols % 32 == 0 && nb >= 128 && big_tiles >= 4 * self.sms) {
                    return self.launch_keep(g2, ((rows as u32).div_ceil(128), (nbp as u32).div_ceil(128)), 256, a);
                }
                if let Some(gt) = self.gemm_t.filter(|_| cols % 32 == 0) {
                    return self.launch_keep(gt, ((rows as u32).div_ceil(128), (nbp as u32).div_ceil(64)), 256, a);
                }
                return self.launch_keep(gm, ((rows as u32).div_ceil(64), (nbp as u32).div_ceil(64)), 128, a);
            }
        }
        // one token on a format with a dp4a kernel: 8-bit activation, integer dot products
        if nb == 1 && cols % 32 == 0 {
            if let (Some(q), Some(f)) = (self.quantize, self.dp4a.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f)) {
                let mut sc = self.q8.lock().unwrap_or_else(|e| e.into_inner());
                if sc.2 < cols {
                    if sc.2 > 0 {
                        // queued kernels may still read the old buffers
                        self.check(unsafe { (self.api.cuCtxSynchronize)() }, "cuCtxSynchronize")?;
                        unsafe {
                            (self.api.cuMemFree_v2)(sc.0);
                            (self.api.cuMemFree_v2)(sc.1);
                        }
                    }
                    let cap = cols.next_power_of_two().max(4096);
                    *sc = (self.alloc(cap)?, self.alloc(cap / 32 * 8)?, cap);
                    self.moved.fetch_add(1, Ordering::Relaxed);
                }
                let (mut xq, mut xd) = (sc.0, sc.1);
                drop(sc);
                let y8 = *self.q8_y.lock().unwrap_or_else(|e| e.into_inner());
                match y8 {
                    Some((src, n, yq, yd)) if src == x && n == cols => {
                        xq = yq;
                        xd = yd;
                    }
                    _ => self.quantize_once(q, x, cols, xq, xd)?,
                }
                return self.launch_keep(f, (gx, 1), 32 * WARPS, Args::new().p(self.base(w)).p(xq).p(xd).p(y).i(rows as i32).i(cols as i32));
            }
        }
        // one token: the lane-interleaved kernel reads memory in step (faster); batches: decode once, 8 tokens a pass
        let fast = if nb >= 4 { self.fast.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f) } else { None };
        if let Some(f) = fast {
            let a = Args::new().p(self.base(w)).p(x).p(y).i(rows as i32).i(cols as i32).i(nb as i32);
            return self.launch(f, (gx, (nb as u32).div_ceil(8)), 32 * WARPS, a);
        }
        let f = self.funcs.iter().find(|(t, _)| *t == ty).map(|(_, f)| *f).ok_or_else(|| format!("no CUDA kernel for {ty}"))?;
        self.launch(f, (gx, nb as u32), 32 * WARPS, Args::new().p(self.base(w)).p(x).p(y).i(rows as i32).i(cols as i32))
    }

    /// For the _x kernels: the device position when it holds `pos0`, else 0 (the kernel then uses pos0, and the
    /// recording can't be replayed).
    fn pos_ptr(&self, pos0: usize) -> u64 {
        if self.pos_now.load(Ordering::Relaxed) == pos0 as i64 {
            self.pos_dev
        } else {
            self.replayable.store(false, Ordering::Relaxed);
            0
        }
    }

    /// An older kernel with the position as a value: the recording can't be replayed.
    fn fixed_pos(&self) {
        self.replayable.store(false, Ordering::Relaxed);
    }

    /// One row's RMS norm (after the residual add when y != 0) that also leaves the 8-bit copy of its output in the
    /// dp4a scratch, so the products that follow skip their quantise launch. False: not available here.
    fn norm_q8(&self, x: DevF, y: DevF, w: DevF, out: DevF, n: usize, eps: f32) -> Result<bool, String> {
        let Ok(f) = self.op("rms_norm_q8") else { return Ok(false) };
        if self.quantize.is_none() || n % 32 != 0 || std::env::var_os("TESSERA_CUDA_NO_FUSE").is_some() || std::env::var_os("TESSERA_CUDA_NO_DP4A").is_some() {
            return Ok(false);
        }
        let sc = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
        if sc.2 < n {
            return Ok(false);
        }
        let block = (n.div_ceil(32) * 32).clamp(32, 1024) as u32;
        self.launch(f, (1, 1), block, Args::new().p(x).p(y).p(w).p(out).p(sc.0).p(sc.1).i(n as i32).f(eps))?;
        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = Some((out, n));
        Ok(true)
    }

    /// The flash attention variant (largest head size) for heads of `hd` values.
    fn flash_hd(hd: usize) -> Option<usize> {
        match hd {
            1..=64 => Some(64),
            65..=128 => Some(128),
            129..=256 => Some(256),
            _ => None,
        }
    }

    /// Quantise x to the 8-bit scratch unless it already holds it.
    fn quantize_once(&self, q: CuFunction, x: u64, cols: usize, xq: u64, xd: u64) -> Result<(), String> {
        if *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) == Some((x, cols)) {
            return Ok(());
        }
        const WARPS: u32 = 4;
        self.launch(q, ((cols as u32 / 32).div_ceil(WARPS), 1), 32 * WARPS, Args::new().p(x).p(xq).p(xd).i(cols as i32))?;
        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = Some((x, cols));
        Ok(())
    }

    /// Copy to the GPU on this backend's stream, so the copy is ordered with the kernels around it. (The plain
    /// copy runs on the legacy default stream, which the non-blocking kernel stream does not wait for: a kernel
    /// could read the buffer before the copy landed.) From pageable memory the source is staged before this
    /// returns, so the caller may reuse it.
    fn h2d(&self, dst: u64, src: *const c_void, bytes: usize) -> Result<(), String> {
        self.check(unsafe { (self.api.cuMemcpyHtoDAsync_v2)(dst, src, bytes, self.stream) }, "copying to the GPU")
    }

    fn sync(&self) -> Result<(), String> {
        self.check(unsafe { (self.api.cuStreamSynchronize)(self.stream) }, "cuStreamSynchronize")
    }

    fn base(&self, w: DevMat) -> u64 {
        self.bufs.lock().unwrap_or_else(|e| e.into_inner())[w.buf].0 + w.offset as u64
    }
}

impl Graph for Cuda {
    fn flush(&self) -> Result<(), String> {
        // on Windows (WDDM) launches are batched until something waits or queries: a query submits them
        // (it answers "not ready" while work runs, which is not an error here)
        self.current()?;
        unsafe { (self.api.cuStreamQuery)(self.stream) };
        Ok(())
    }

    fn alloc(&self, n: usize) -> Result<DevF, String> {
        self.current()?;
        self.alloc(n * 4)
    }

    fn write(&self, d: DevF, x: &[f32]) -> Result<(), String> {
        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.q8_y.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.mmq_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.f16_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.h2d(d, x.as_ptr() as *const c_void, x.len() * 4)
    }

    fn read(&self, d: DevF, out: &mut [f32]) -> Result<(), String> {
        self.sync()?;
        self.check(unsafe { (self.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, d, out.len() * 4) }, "copying from the GPU")
    }

    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: DevF, y: DevF, nb: usize) -> Result<(), String> {
        self.launch_matmul(w, ty, rows, cols, x, y, nb)
    }

    fn rms_norm(&self, x: DevF, w: DevF, out: DevF, n: usize, rows: usize, eps: f32) -> Result<(), String> {
        if rows == 1 && out != x && self.norm_q8(x, 0, w, out, n, eps)? {
            return Ok(());
        }
        self.launch(self.op("rms_norm")?, (rows as u32, 1), 256, Args::new().p(x).p(w).p(out).i(n as i32).f(eps))
    }

    fn rope(&self, x: DevF, nb: usize, heads: usize, hd: usize, n_dims: usize, pos0: usize, pscale: f32, base: f32, ff: Option<DevF>, neox: bool, mscale: f32) -> Result<(), String> {
        let (grid, block) = ((heads as u32, nb as u32), (n_dims as u32 / 2).max(1));
        let a = Args::new().p(x).i(heads as i32).i(hd as i32).i(n_dims as i32).i(pos0 as i32);
        if let Ok(f) = self.op("rope_x") {
            let a = a.p(self.pos_ptr(pos0)).f(pscale).f(base).p(ff.unwrap_or(0)).i(neox as i32).f(mscale);
            return self.launch(f, grid, block, a);
        }
        if mscale != 1.0 {
            return Err("this CUDA build's rope kernel has no scale (needs rope_x)".into());
        }
        self.fixed_pos();
        self.launch(self.op("rope")?, grid, block, a.f(pscale).f(base).p(ff.unwrap_or(0)).i(neox as i32))
    }

    fn attention(&self, q: DevF, kc: DevF, vc: DevF, out: DevF, scratch: DevF, nb: usize, n_head: usize, group: usize, hd: usize, kv_dim: usize, pos0: usize, window: usize, scale: f32, n_ctx: usize) -> Result<(), String> {
        self.attention_rows(q, kc, vc, out, scratch, nb, n_head, group, hd, kv_dim, pos0, window, scale, n_ctx, n_ctx)
    }

    fn attention_rows(&self, q: DevF, kc: DevF, vc: DevF, out: DevF, scratch: DevF, nb: usize, n_head: usize, group: usize, hd: usize, kv_dim: usize, pos0: usize, window: usize, scale: f32, n_ctx: usize, srow: usize) -> Result<(), String> {
        // flash attention: K/V tiles through shared memory, online softmax, key splits when there are few blocks.
        // Generation (a few rows per KV head): the decode kernel, its four warps on different keys.
        let half = self.kv_half(hd);
        let h = if half { "_h" } else { "" };
        let n_kv = n_head / group;
        // the most keys a row sees (sliding layers: the window)
        let keys_max = if window > 0 { window.min(n_ctx) } else { n_ctx };
        // Few KV heads (Gemma: one) in generation, or heads too wide for the flash kernels: a warp per query head, all
        // on the same keys (the cache is read once per KV head); generation splits the keys over the GPU.
        let wide = hd > 256;
        if (1..=8).contains(&group) && ((nb <= 4 && n_kv * nb * 4 <= self.sms) || wide) && std::env::var_os("TESSERA_NO_DEC_W").is_none() {
            let hdm = [128, 256, 512].into_iter().find(|&m| m == hd);
            if let Some(hdm) = hdm {
                if let (Ok(f), Ok(comb)) = (self.op(&format!("attn_dec_w{h}_{hdm}")), self.op("flash_combine_w")) {
                    let stride = hdm + 2;
                    let n_split = (2 * self.sms).div_ceil(n_kv * nb).min(keys_max.div_ceil(16)).min(64).min(srow / stride).max(1);
                    let a = Args::new()
                        .p(q)
                        .p(kc)
                        .p(vc)
                        .p(out)
                        .p(scratch)
                        .i(n_head as i32)
                        .i(group as i32)
                        .i(hd as i32)
                        .i(kv_dim as i32)
                        .i(pos0 as i32)
                        .p(self.pos_ptr(pos0))
                        .i(window as i32)
                        .f(scale)
                        .i(n_split as i32);
                    self.launch(f, ((n_kv * n_split) as u32, nb as u32), (32 * group) as u32, a)?;
                    if n_split > 1 {
                        let rows = nb * n_head;
                        // one token: the merge leaves the 8-bit copy of its output for the output product
                        let sc = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
                        let (xq, xd) = if nb == 1 && self.quantize.is_some() && rows * hd <= sc.2 { (sc.0, sc.1) } else { (0, 0) };
                        let a = Args::new().p(scratch).p(out).i(rows as i32).i(hd as i32).i(n_split as i32).i(stride as i32).p(xq).p(xd);
                        self.launch(comb, ((rows * hd.div_ceil(32)).div_ceil(4) as u32, 1), 128, a)?;
                        if xq != 0 {
                            *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = Some((out, rows * hd));
                        }
                    }
                    return Ok(());
                }
            }
        }
        let dec2 = |hdm: usize| self.op(&format!("flash_decode2{h}_{hdm}")).is_ok();
        let fa = Self::flash_hd(hd).filter(|_| hd % 4 == 0).map(|hdm| {
            let decode = nb * group <= 8 && hd % 8 == 0;
            let rows_per_block = if decode { 8 } else { 4 * 4 * 128 / hdm };
            let name = match (decode, dec2(hdm)) {
                (true, true) => format!("flash_decode2{h}_{hdm}"),
                (true, false) => format!("flash_decode{h}_{hdm}"),
                _ => format!("flash_attn{h}_{hdm}"),
            };
            (name, rows_per_block, hdm, decode)
        });
        if half && fa.as_ref().map_or(true, |f| self.op(&f.0).is_err()) {
            return Err(format!("the f16 key/value cache needs flash attention for head size {hd}"));
        }
        // prompts with the f16 cache: tensor cores
        if half && nb * group > 8 && hd % 8 == 0 {
            let want = Self::flash_hd(hd).unwrap_or(0);
            if let Some(&(m, f)) = self.flash_tc.iter().find(|(m, _)| *m == want) {
                // head size 256: 2 warps (32 rows) per block so the tiles fit in shared memory
                let (rows_per_block, threads) = if m == 256 { (32, 64) } else { (64, 128) };
                let a = Args::new()
                    .p(q)
                    .p(kc)
                    .p(vc)
                    .p(out)
                    .i(nb as i32)
                    .i(n_head as i32)
                    .i(group as i32)
                    .i(hd as i32)
                    .i(kv_dim as i32)
                    .i(pos0 as i32)
                    .p(self.pos_ptr(pos0))
                    .i(window as i32)
                    .f(scale);
                return self.launch(f, ((n_head / group) as u32, (nb * group).div_ceil(rows_per_block) as u32), threads, a);
            }
        }
        if let Some((name, rows_per_block, hdm, decode)) = fa.filter(|_| self.flash) {
            if let (Ok(f), Ok(comb)) = (self.op(&name), self.op("flash_combine")) {
                let blocks = (n_head / group) * (nb * group).div_ceil(rows_per_block);
                let target = 4 * self.sms;
                // generation: enough splits to fill the GPU at the longest context (each split's four warps take
                // 128 keys per step)
                let n_split = if decode {
                    // (no more splits than 128-key steps: each split's merge costs more than its keys)
                    target.div_ceil(blocks).max(n_ctx.div_ceil(512)).min(keys_max.div_ceil(128))
                } else if blocks >= target {
                    1
                } else {
                    target.div_ceil(blocks).max(n_ctx.div_ceil(2048))
                };
                // the partial results go to `scratch` (srow floats per row)
                let n_split = n_split.min(64).min(srow / (hdm + 2)).max(1);
                let a = Args::new()
                    .p(q)
                    .p(kc)
                    .p(vc)
                    .p(out)
                    .p(scratch)
                    .i(nb as i32)
                    .i(n_head as i32)
                    .i(group as i32)
                    .i(hd as i32)
                    .i(kv_dim as i32)
                    .i(pos0 as i32)
                    .p(self.pos_ptr(pos0))
                    .i(window as i32)
                    .f(scale)
                    .i(n_split as i32);
                let grid = (((n_head / group) * n_split) as u32, (nb * group).div_ceil(rows_per_block) as u32);
                if name.starts_with("flash_decode2") {
                    // merged in the kernel; for one token also the 8-bit copy of the output for the next product
                    let q8 = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
                    let n_out = nb * n_head * hd;
                    let q8_out = nb == 1 && hd % 32 == 0 && n_out <= q8.2 && self.quantize.is_some() && n_head / group <= 4096;
                    let a = a.p(self.cnt_dev).p(if q8_out { q8.0 } else { 0 }).p(if q8_out { q8.1 } else { 0 });
                    self.launch(f, grid, 128, a)?;
                    if q8_out {
                        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = Some((out, n_out));
                    }
                    return Ok(());
                }
                self.launch(f, grid, 128, a)?;
                if n_split > 1 {
                    let rows = nb * n_head;
                    let a = Args::new().p(scratch).p(out).i(rows as i32).i(hd as i32).i(n_split as i32).i(hdm as i32 + 2);
                    self.launch(comb, ((rows as u32).div_ceil(4), 1), 128, a)?;
                }
                return Ok(());
            }
        }
        let a = Args::new().p(q).p(kc).p(vc).p(out).p(scratch).i(n_head as i32).i(group as i32).i(hd as i32).i(kv_dim as i32).i(pos0 as i32);
        if hd > 256 {
            // wide heads (Gemma 4's full layers): the variant whose query copy holds 512 values
            if hd > 512 {
                return Err(format!("no attention kernel for head size {hd}"));
            }
            let f = self.op("attention2_x512")?;
            return self.launch(f, (n_head as u32, nb as u32), 128, a.p(self.pos_ptr(pos0)).i(window as i32).f(scale).i(n_ctx as i32));
        }
        let (f, a) = match self.op("attention2_x") {
            Ok(f) => (f, a.p(self.pos_ptr(pos0))),
            Err(_) => {
                self.fixed_pos();
                (self.op("attention2").or_else(|_| self.op("attention"))?, a)
            }
        };
        self.launch(f, (n_head as u32, nb as u32), 128, a.i(window as i32).f(scale).i(n_ctx as i32))
    }

    fn add(&self, x: DevF, y: DevF, n: usize) -> Result<(), String> {
        self.launch(self.op("add")?, ((n as u32).div_ceil(256), 1), 256, Args::new().p(x).p(y).i(n as i32))
    }

    fn attn_hd_ok(&self, hd: usize) -> bool {
        hd <= 256 || (hd <= 512 && self.op("attention2_x512").is_ok())
    }

    fn can_scale(&self) -> bool {
        self.op("scale").is_ok()
    }

    fn scale(&self, x: DevF, s: f32, n: usize) -> Result<(), String> {
        self.launch(self.op("scale")?, ((n as u32).div_ceil(256), 1), 256, Args::new().p(x).f(s).i(n as i32))
    }

    fn add_bias(&self, x: DevF, bias: DevF, n: usize, total: usize) -> Result<(), String> {
        self.launch(self.op("add_bias")?, ((total as u32).div_ceil(256), 1), 256, Args::new().p(x).p(bias).i(n as i32).i(total as i32))
    }

    fn glu(&self, g: DevF, u: DevF, n: usize, gelu: bool) -> Result<(), String> {
        self.launch(self.op("glu")?, ((n as u32).div_ceil(256), 1), 256, Args::new().p(g).p(u).i(n as i32).i(gelu as i32))
    }

    fn can_glu_rows(&self) -> bool {
        self.op("glu_rows").is_ok()
    }

    fn glu_rows(&self, g: DevF, u: DevF, n: usize, rows: usize, ustride: usize, gelu: bool) -> Result<(), String> {
        let a = Args::new().p(g).p(u).i(n as i32).i(rows as i32).i(ustride as i32).i(gelu as i32);
        self.launch(self.op("glu_rows")?, (((n * rows) as u32).div_ceil(256), 1), 256, a)
    }

    fn store_kv(&self, src: DevF, cache: DevF, n: usize, pos0: usize, total: usize) -> Result<(), String> {
        let a = Args::new().p(src).p(cache).i(n as i32).i(pos0 as i32);
        let (f, a) = match self.op("store_kv_x") {
            Ok(f) => (f, a.p(self.pos_ptr(pos0))),
            Err(_) => {
                self.fixed_pos();
                (self.op("store_kv")?, a)
            }
        };
        self.launch(f, ((total as u32).div_ceil(256), 1), 256, a.i(total as i32))
    }

    fn add_rms_norm(&self, x: DevF, y: DevF, w: DevF, out: DevF, n: usize, rows: usize, eps: f32) -> Result<(), String> {
        if rows == 1 && self.norm_q8(x, y, w, out, n, eps)? {
            return Ok(());
        }
        match self.op("add_rms_norm") {
            Ok(f) => self.launch(f, (rows as u32, 1), 256, Args::new().p(x).p(y).p(w).p(out).i(n as i32).f(eps)),
            Err(_) => {
                self.add(x, y, n * rows)?;
                self.rms_norm(x, w, out, n, rows, eps)
            }
        }
    }

    fn norm_chain(&self, p: &NormChain) -> Result<(), String> {
        // at most 8 values per thread
        let block = p.n.div_ceil(8).div_ceil(32).max(8) * 32;
        let f = match self.op("norm_chain") {
            Ok(f) if p.n % 32 == 0 && block <= 1024 && std::env::var_os("TESSERA_CUDA_NO_FUSE").is_none() => f,
            _ => return norm_chain_steps(self, p),
        };
        let (w, out) = p.norm.unwrap_or((0, 0));
        // one row: also the 8-bit copy of the output for the products that follow
        let sc = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
        let (xq, xd) = if p.rows == 1 && w != 0 && self.quantize.is_some() && p.n <= sc.2 { (sc.0, sc.1) } else { (0, 0) };
        let a = Args::new()
            .p(p.x)
            .p(p.y.unwrap_or(0))
            .p(p.y_norm.unwrap_or(0))
            .f(p.scale)
            .p(w)
            .p(out)
            .p(xq)
            .p(xd)
            .i(p.n as i32)
            .f(p.eps);
        self.launch(f, (p.rows as u32, 1), block as u32, a)?;
        if xq != 0 {
            *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = Some((out, p.n));
        }
        Ok(())
    }

    fn matmul_glu_row(&self, w: (DevMat, GgmlType), rows: usize, cols: usize, x: DevF, u: DevF, y: DevF, nb: usize, gelu: bool) -> Result<bool, String> {
        let name = match w.1 {
            GgmlType::F32 => "mv_glu_row_f32",
            GgmlType::F16 => "mv_glu_row_f16",
            _ => return Ok(false),
        };
        let Ok(f) = self.op(name) else { return Ok(false) };
        if nb != 1 || std::env::var_os("TESSERA_CUDA_NO_FUSE").is_some() {
            return Ok(false);
        }
        let a = Args::new().p(self.base(w.0)).p(x).p(u).p(y).i(rows as i32).i(cols as i32).i(gelu as i32);
        self.launch(f, ((rows as u32).div_ceil(4), 1), 128, a)?;
        Ok(true)
    }

    fn matmul3(&self, w: [(DevMat, GgmlType, usize); 3], cols: usize, x: DevF, y: [DevF; 3], nb: usize) -> Result<bool, String> {
        let id = |t: GgmlType| match t {
            GgmlType::Q8_0 => Some((8, 32)),
            GgmlType::Q4_0 => Some((2, 32)),
            GgmlType::Q4K => Some((12, 256)),
            GgmlType::Q5K => Some((13, 256)),
            GgmlType::Q6K => Some((14, 256)),
            _ => None,
        };
        let (Ok(f), Some(q)) = (self.op("mvq3"), self.quantize) else { return Ok(false) };
        if nb != 1 || std::env::var_os("TESSERA_CUDA_NO_FUSE").is_some() || std::env::var_os("TESSERA_CUDA_NO_DP4A").is_some() {
            return Ok(false);
        }
        let mut ts = [0i32; 3];
        for (k, (_, t, _)) in w.iter().enumerate() {
            match id(*t) {
                Some((tid, qk)) if cols % qk == 0 => ts[k] = tid,
                _ => return Ok(false),
            }
        }
        let sc = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
        if sc.2 < cols {
            return Ok(false);
        }
        self.quantize_once(q, x, cols, sc.0, sc.1)?;
        let rows: usize = w.iter().map(|e| e.2).sum();
        let a = Args::new()
            .p(self.base(w[0].0))
            .p(self.base(w[1].0))
            .p(self.base(w[2].0))
            .i(ts[0])
            .i(ts[1])
            .i(ts[2])
            .i(w[0].2 as i32)
            .i(w[1].2 as i32)
            .i(w[2].2 as i32)
            .p(sc.0)
            .p(sc.1)
            .p(y[0])
            .p(y[1])
            .p(y[2])
            .i(cols as i32);
        self.launch_keep(f, ((rows as u32).div_ceil(4), 1), 128, a)?;
        Ok(true)
    }

    fn kv_half(&self, hd: usize) -> bool {
        let v = |n: &str| self.op(&format!("{n}_{}", Self::flash_hd(hd).unwrap_or(0))).is_ok();
        self.flash
            && hd % 8 == 0
            && Self::flash_hd(hd).is_some()
            && self.op("qkv_post_h").is_ok()
            && v("flash_attn_h")
            && (v("flash_decode2_h") || v("flash_decode_h"))
            && std::env::var_os("TESSERA_CUDA_NO_FUSE").is_none()
            && std::env::var_os("TESSERA_KV_F32").is_none()
    }

    fn qkv_post(&self, p: &QkvPost) -> Result<bool, String> {
        let half = self.kv_half(p.hd);
        // the warp version (4 heads per block) unless TESSERA_CUDA_QKV_BLOCK is set
        let warp = if std::env::var_os("TESSERA_CUDA_QKV_BLOCK").is_none() { self.op(if half { "qkv_post_w_h" } else { "qkv_post_w" }).ok() } else { None };
        let Ok(f) = self.op(if half { "qkv_post_h" } else { "qkv_post" }) else { return Ok(false) };
        if p.hd > 256 || std::env::var_os("TESSERA_CUDA_NO_FUSE").is_some() || (warp.is_none() && (p.v_norm || p.n_kv == 0)) {
            return Ok(false);
        }
        let a = Args::new()
            .p(p.q)
            .p(p.k)
            .p(p.v)
            .p(p.kc)
            .p(p.vc)
            .p(p.bq.unwrap_or(0))
            .p(p.bk.unwrap_or(0))
            .p(p.bv.unwrap_or(0))
            .p(p.q_norm.unwrap_or(0))
            .p(p.k_norm.unwrap_or(0))
            .i(p.n_head as i32)
            .i(p.n_kv as i32)
            .i(p.hd as i32)
            .i(p.n_dims as i32)
            .i(p.pos0 as i32)
            .p(self.pos_ptr(p.pos0))
            .f(p.pscale)
            .f(p.base)
            .p(p.ff.unwrap_or(0))
            .i(p.neox as i32)
            .f(p.mscale)
            .f(p.eps);
        match warp {
            Some(fw) => {
                let items = (p.n_head + p.n_kv) * p.nb;
                self.launch(fw, (items.div_ceil(4) as u32, 1), 128, a.i(p.nb as i32).i(p.v_norm as i32))?;
            }
            None => self.launch(f, ((p.n_head + p.n_kv) as u32, p.nb as u32), 128, a)?,
        }
        Ok(true)
    }

    fn matmul_glu(&self, gate: (DevMat, GgmlType), up: (DevMat, GgmlType), rows: usize, cols: usize, x: DevF, y: DevF, nb: usize, gelu: bool) -> Result<bool, String> {
        if nb != 1 || gate.1 != up.1 || cols % 32 != 0 {
            return Ok(false);
        }
        let (Some(q), Some(f)) = (self.quantize, self.dp4a_glu.iter().find(|(t, _)| *t == gate.1).map(|(_, f)| *f)) else { return Ok(false) };
        let sc = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
        if sc.2 < cols {
            return Ok(false);
        }
        self.quantize_once(q, x, cols, sc.0, sc.1)?;
        // the variant that also leaves the 8-bit copy of y for the down product: 32 rows per block; it writes the
        // copy into the second half of the scratch (the first half still holds x's)
        let half = sc.2 / 2;
        let name = match gate.1 {
            GgmlType::Q8_0 => "mvq_glu_q8_q8_0",
            GgmlType::Q4_0 => "mvq_glu_q8_q4_0",
            GgmlType::Q4K => "mvq_glu_q8_q4_k",
            GgmlType::Q5K => "mvq_glu_q8_q5_k",
            _ => "mvq_glu_q8_q6_k",
        };
        if let Ok(f8) = self.op(name) {
            if rows % 32 == 0 && rows <= half && cols <= half {
                let (yq, yd) = (sc.0 + half as u64, sc.1 + (half / 32 * 8) as u64);
                let a = Args::new().p(self.base(gate.0)).p(self.base(up.0)).p(sc.0).p(sc.1).p(y).p(yq).p(yd).i(rows as i32).i(cols as i32).i(gelu as i32);
                self.launch(f8, ((rows / 32) as u32, 1), 256, a)?;
                *self.q8_y.lock().unwrap_or_else(|e| e.into_inner()) = Some((y, rows, yq, yd));
                return Ok(true);
            }
        }
        const WARPS: u32 = 4;
        let a = Args::new().p(self.base(gate.0)).p(self.base(up.0)).p(sc.0).p(sc.1).p(y).i(rows as i32).i(cols as i32).i(gelu as i32);
        self.launch(f, ((rows as u32).div_ceil(WARPS), 1), 32 * WARPS, a)?;
        Ok(true)
    }

    fn gdn_ok(&self, d: usize) -> bool {
        matches!(d, 64 | 128 | 256)
            && ["gdn_conv", "gdn_norm", "split_gate", "mul_sigmoid"].iter().all(|k| self.op(k).is_ok())
            && self.op(&format!("gdn_rec_{d}")).is_ok()
    }

    fn gdn(&self, p: &GdnPass) -> Result<(), String> {
        let channels = 2 * p.nk * p.d + p.nv * p.d;
        if p.kc < 2 || p.kc > 9 {
            return Err(format!("conv with {} taps", p.kc));
        }
        // prompts (8+ tokens): conv over all tokens at once into a scratch, q/k normalised in one pass, then the
        // recurrence with rows held by thread pairs; TESSERA_CUDA_GDN1=1 keeps the one-kernel path
        let par = (self.op("gdn_conv_par"), self.op("gdn_hist"), self.op("gdn_qknorm"), self.op(&format!("gdn_rec2_{}", p.d)));
        if let (true, Ok(conv), Ok(hist), Ok(qkn), Ok(rec)) = (p.nb >= 8 && std::env::var_os("TESSERA_CUDA_GDN1").is_none(), par.0, par.1, par.2, par.3) {
            let n = p.nb * channels;
            let tmp = {
                let mut t = self.gdn_tmp.lock().unwrap_or_else(|e| e.into_inner());
                if t.1 < n {
                    // grow without freeing (queued or recorded work may still use the old one)
                    let cap = n.next_power_of_two();
                    *t = (self.alloc(cap * 4)?, cap);
                    self.moved.fetch_add(1, Ordering::Relaxed);
                }
                t.0
            };
            // conv + q/k norm in one kernel (a 256-channel block holds whole heads), then the history
            let a = Args::new().p(p.x).p(p.conv_hist).p(p.conv_w).p(tmp).i(p.nb as i32).i(channels as i32).i(p.kc as i32).i((2 * p.nk * p.d) as i32).i(p.d as i32).f(p.eps);
            self.launch(conv, ((channels as u32).div_ceil(256), p.nb as u32), 256, a)?;
            let a = Args::new().p(p.x).p(p.conv_hist).i(p.nb as i32).i(channels as i32).i(p.kc as i32);
            self.launch(hist, ((channels as u32).div_ceil(256), 1), 256, a)?;
            let _ = qkn;
            let (pp, rr) = match p.d {
                64 => (2, 64),
                128 => (2, 128),
                _ => (4, 128),
            };
            let a = Args::new().p(tmp).p(p.beta).p(p.alpha).p(p.dt).p(p.a).p(p.state).p(p.y).i(p.nb as i32).i(p.nk as i32).i(p.nv as i32);
            self.launch(rec, (p.nv as u32, (p.d / rr) as u32), (pp * rr) as u32, a)?;
        } else {
            let a = Args::new().p(p.x).p(p.conv_hist).p(p.conv_w).i(p.nb as i32).i(channels as i32).i(p.kc as i32);
            self.launch(self.op("gdn_conv")?, ((channels as u32).div_ceil(256), 1), 256, a)?;
            let a = Args::new().p(p.x).p(p.beta).p(p.alpha).p(p.dt).p(p.a).p(p.state).p(p.y).i(p.nb as i32).i(p.nk as i32).i(p.nv as i32).f(p.eps);
            self.launch(self.op(&format!("gdn_rec_{}", p.d))?, (p.nv as u32, (p.d / 32) as u32), 128, a)?;
        }
        let rows = p.nb * p.nv;
        let a = Args::new().p(p.y).p(p.z).p(p.norm).i(rows as i32).i(p.d as i32).f(p.eps);
        self.launch(self.op("gdn_norm")?, ((rows as u32).div_ceil(4), 1), 128, a)
    }

    fn split_gate(&self, qg: DevF, q: DevF, gate: DevF, rows: usize, hd: usize) -> Result<(), String> {
        let n = rows * hd;
        self.launch(self.op("split_gate")?, ((n as u32).div_ceil(256), 1), 256, Args::new().p(qg).p(q).p(gate).i(rows as i32).i(hd as i32))
    }

    fn mul_sigmoid(&self, x: DevF, g: DevF, n: usize) -> Result<(), String> {
        self.launch(self.op("mul_sigmoid")?, ((n as u32).div_ceil(256), 1), 256, Args::new().p(x).p(g).i(n as i32))
    }

    fn moe_ok(&self, router: GgmlType, gate: GgmlType, up: GgmlType, down: GgmlType) -> bool {
        self.op("moe_route").is_ok()
            && self.op("moe_combine").is_ok()
            && self.op("glu").is_ok()
            && self.supports(router)
            && [gate, up, down].iter().all(|t| self.mv_id.iter().any(|(u, _)| u == t))
    }

    fn moe(&self, p: &MoePass) -> Result<(), String> {
        const WARPS: u32 = 4;
        let (nb, k) = (p.nb, p.k);
        let slots = nb * k;
        if slots > 65535 {
            return Err("too many tokens for one expert pass".into());
        }
        // which experts, with which weights
        self.launch_matmul(p.router.0, p.router.1, p.n_exp, p.ne, p.x, p.logits, nb)?;
        let a = Args::new().p(p.logits).p(p.ids).p(p.wts).i(nb as i32).i(p.n_exp as i32).i(k as i32).i(p.mode as i32);
        self.launch(self.op("moe_route")?, ((nb as u32).div_ceil(WARPS), 1), 32 * WARPS, a)?;
        let eb = |t: GgmlType, rows: usize, cols: usize| -> i64 { t.bytes_for((rows * cols) as u64).unwrap_or(0) as i64 };
        let find = |list: &Vec<(GgmlType, CuFunction)>, t: GgmlType| list.iter().find(|(u, _)| *u == t).map(|(_, f)| *f);
        let q8 = *self.q8.lock().unwrap_or_else(|e| e.into_inner());
        let quant = self.quantize.filter(|_| std::env::var_os("TESSERA_CUDA_NO_DP4A").is_none());
        // y = expert(x) for every slot: dp4a when the 8-bit copy fits, else on floats
        let product = |w: (DevMat, GgmlType), x: DevF, y: DevF, rows: usize, cols: usize, x_div: usize| -> Result<(), String> {
            let e = eb(w.1, rows, cols);
            let n_in = slots / x_div * cols;
            if let (Some(q), Some(f)) = (quant, find(&self.dp4a_id, w.1)) {
                if n_in <= q8.2 && cols % 32 == 0 {
                    self.quantize_once(q, x, n_in, q8.0, q8.1)?;
                    let a = Args::new().p(self.base(w.0)).p(e as u64).p(p.ids).p(q8.0).p(q8.1).p(y).i(rows as i32).i(cols as i32).i(x_div as i32);
                    return self.launch_keep(f, ((rows as u32).div_ceil(WARPS), slots as u32), 32 * WARPS, a);
                }
            }
            let f = find(&self.mv_id, w.1).ok_or_else(|| format!("no CUDA expert kernel for {}", w.1))?;
            let a = Args::new().p(self.base(w.0)).p(e as u64).p(p.ids).p(x).p(y).i(rows as i32).i(cols as i32).i(x_div as i32);
            self.launch(f, ((rows as u32).div_ceil(WARPS), slots as u32), 32 * WARPS, a)
        };
        // gate and up (each slot reads its token's input), then the GLU
        let n_in = nb * p.ne;
        let fused = (p.gate.1 == p.up.1).then(|| find(&self.dp4a_id_glu, p.gate.1)).flatten();
        match (quant, fused) {
            (Some(q), Some(f)) if n_in <= q8.2 && p.ne % 32 == 0 && std::env::var_os("TESSERA_CUDA_NO_FUSE").is_none() => {
                self.quantize_once(q, p.x, n_in, q8.0, q8.1)?;
                let e = eb(p.gate.1, p.n_ff, p.ne);
                let a = Args::new()
                    .p(self.base(p.gate.0))
                    .p(self.base(p.up.0))
                    .p(e as u64)
                    .p(p.ids)
                    .p(q8.0)
                    .p(q8.1)
                    .p(p.g)
                    .i(p.n_ff as i32)
                    .i(p.ne as i32)
                    .i(k as i32)
                    .i(p.gelu as i32);
                self.launch_keep(f, ((p.n_ff as u32).div_ceil(WARPS), slots as u32), 32 * WARPS, a)?;
            }
            _ => {
                product(p.gate, p.x, p.g, p.n_ff, p.ne, k)?;
                product(p.up, p.x, p.u, p.n_ff, p.ne, k)?;
                self.glu(p.g, p.u, slots * p.n_ff, p.gelu)?;
            }
        }
        // down (each slot its own input), then the weighted sum per token
        product(p.down, p.g, p.y, p.ne, p.n_ff, 1)?;
        let a = Args::new().p(p.y).p(p.wts).p(p.out).i(nb as i32).i(k as i32).i(p.ne as i32);
        self.launch(self.op("moe_combine")?, (((nb * p.ne) as u32).div_ceil(256), 1), 256, a)
    }

    fn set_pos(&self, pos: usize) -> Result<(), String> {
        let v = pos as i32;
        // the stream is idle here (the last pass ended with a read)
        self.h2d(self.pos_dev, &v as *const i32 as *const c_void, 4)?;
        self.pos_now.store(pos as i64, Ordering::Relaxed);
        Ok(())
    }

    fn replay(&self, key: u64) -> Result<bool, String> {
        if !self.graphs {
            return Ok(false);
        }
        let map = self.replay.lock().unwrap_or_else(|e| e.into_inner());
        let Some(r) = map.get(&(key >> 16)) else { return Ok(false) };
        if r.exec.is_null() || r.key != Some(key) || r.moved != self.moved.load(Ordering::Relaxed) {
            return Ok(false);
        }
        self.current()?;
        self.check(unsafe { (self.api.cuGraphLaunch)(r.exec, self.stream) }, "cuGraphLaunch")?;
        // what the host remembers about 8-bit copies in the scratch is not what the replay left there
        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.q8_y.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.mmq_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.f16_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        Ok(true)
    }

    fn begin(&self) -> Result<(), String> {
        self.replayable.store(true, Ordering::Relaxed);
        self.begin_capture()
    }

    fn end(&self, key: u64) -> Result<(), String> {
        self.end_capture(key)
    }
}

impl Cuda {
    fn begin_capture(&self) -> Result<(), String> {
        if !self.graphs {
            return Ok(());
        }
        self.current()?;
        // relaxed: other threads may still use the driver while we record
        self.check(unsafe { (self.api.cuStreamBeginCapture_v2)(self.stream, 2) }, "cuStreamBeginCapture")
    }

    fn end_capture(&self, key: u64) -> Result<(), String> {
        if !self.graphs {
            return Ok(());
        }
        let mut graph = std::ptr::null_mut();
        self.check(unsafe { (self.api.cuStreamEndCapture)(self.stream, &mut graph) }, "cuStreamEndCapture")?;
        let mut map = self.replay.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 512 && !map.contains_key(&(key >> 16)) {
            // many shapes seen: start over rather than grow without bound
            for (_, r) in map.drain() {
                if !r.exec.is_null() {
                    unsafe { (self.api.cuGraphExecDestroy)(r.exec) };
                }
            }
        }
        let r = map.entry(key >> 16).or_insert(Replay { exec: std::ptr::null_mut(), key: None, moved: 0 });
        unsafe {
            // same shape as last time (the usual case while generating): just update the parameters
            let mut info = [0u64; 3];
            let updated = !r.exec.is_null() && (self.api.cuGraphExecUpdate_v2)(r.exec, graph, &mut info) == 0;
            if !updated {
                if !r.exec.is_null() {
                    (self.api.cuGraphExecDestroy)(r.exec);
                    r.exec = std::ptr::null_mut();
                }
                let mut exec = std::ptr::null_mut();
                let res = (self.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0);
                if res != 0 {
                    (self.api.cuGraphDestroy)(graph);
                    return self.check(res, "cuGraphInstantiate");
                }
                r.exec = exec;
            }
            r.key = self.replayable.load(Ordering::Relaxed).then_some(key);
            r.moved = self.moved.load(Ordering::Relaxed);
            (self.api.cuGraphDestroy)(graph);
            self.check((self.api.cuGraphLaunch)(r.exec, self.stream), "cuGraphLaunch")
        }
    }
}

impl Backend for Cuda {
    fn graph(&self) -> Option<&dyn Graph> {
        let need = ["rms_norm", "rope", "attention", "add", "add_bias", "glu", "store_kv"];
        need.iter().all(|n| self.ops.iter().any(|(k, _)| k == n)).then_some(self as &dyn Graph)
    }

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

    fn report(&self) -> String {
        let Some(p) = &self.prof else { return String::new() };
        let mut t = std::mem::take(&mut p.lock().unwrap_or_else(|e| e.into_inner()).table);
        if t.is_empty() {
            return String::new();
        }
        t.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = t.iter().map(|e| e.1).sum();
        let launches: u64 = t.iter().map(|e| e.2).sum();
        let mut out = format!("GPU kernels: {total:.2} ms in {launches} launches\n");
        for (label, ms, n) in t.iter().take(40) {
            out += &format!("  {:5.1}%  {:9.3} ms  {:6} x {:8.1} us  {label}\n", 100.0 * ms / total, ms, n, 1000.0 * ms / *n as f64);
        }
        out
    }

    fn upload(&self, bytes: &[u8]) -> Result<usize, String> {
        self.current()?;
        // (the wide loads of the block formats may read a few bytes past the last block)
        let p = self.alloc(bytes.len() + 16)?;
        self.h2d(p, bytes.as_ptr() as *const c_void, bytes.len())?;
        self.sync()?;
        let mut bufs = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        bufs.push((p, bytes.len()));
        Ok(bufs.len() - 1)
    }

    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: &[f32], nb: usize, out: &mut [f32]) -> Result<(), String> {
        if !self.supports(ty) {
            return Err(format!("no CUDA kernel for {ty}"));
        }
        assert_eq!(x.len(), nb * cols);
        assert_eq!(out.len(), nb * rows);
        self.current()?;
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
        *self.q8_src.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.h2d(s.x, x.as_ptr() as *const c_void, xb)?;
        self.launch_matmul(w, ty, rows, cols, s.x, s.y, nb)?;
        self.sync()?;
        self.check(unsafe { (self.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, s.y, yb) }, "copying results back")?;
        Ok(())
    }
}
