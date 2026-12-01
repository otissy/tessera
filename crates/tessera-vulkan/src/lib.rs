//! Vulkan backend: any Vulkan 1.1 GPU (NVIDIA, AMD, Intel, phones) through the system loader, no SDK needed to run.
//! Kernels are SPIR-V built from kernels/matvec.comp (glslc in CI, checked in under kernels/spv/).

mod vk;

use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;
use tessera_cpu::gpu::{Backend, DevF, DevMat, Graph};
use tessera_gguf::GgmlType;
use vk::*;

include!(concat!(env!("OUT_DIR"), "/spv.rs"));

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
    fn open() -> Option<Lib> {
        #[cfg(windows)]
        let h = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr()) };
        #[cfg(all(unix, not(target_os = "macos")))]
        let h = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), 2) };
        #[cfg(target_os = "macos")]
        let h = unsafe { dlopen(c"libvulkan.1.dylib".as_ptr(), 2) };
        #[cfg(not(any(windows, unix)))]
        let h: *mut c_void = std::ptr::null_mut();
        (!h.is_null()).then_some(Lib(h))
    }
    fn sym(&self, name: &CStr) -> *mut c_void {
        #[cfg(windows)]
        return unsafe { GetProcAddress(self.0, name.as_ptr()) };
        #[cfg(unix)]
        return unsafe { dlsym(self.0, name.as_ptr()) };
        #[cfg(not(any(windows, unix)))]
        std::ptr::null_mut()
    }
}

fn ok(r: VkResult, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("Vulkan {what} failed ({r})"))
    }
}

struct Buf {
    buf: Handle,
    mem: Handle,
    size: u64,
    ptr: *mut u8,
}

struct Inner {
    weights: Vec<(Buf, Handle, u64)>, // buffer, its descriptor set, its GPU address (0 without device addresses)
    x: Buf,
    y: Buf,
    staging: Buf,
    readback: Buf,
}

pub struct Vulkan {
    f: Fns,
    device: Device,
    queue: Queue,
    name: String,
    heap: u64,
    used: std::sync::atomic::AtomicU64,
    mem: MemoryProperties,
    set_layout: Handle,
    pipe_layout: Handle,
    pipelines: Vec<(GgmlType, Handle)>,
    pool: Handle,
    cmd: CommandBuffer,
    fence: Handle,
    inner: Mutex<Inner>,
    /// Vulkan 1.2 buffer device address: shaders take raw GPU addresses (the whole-layer path)
    bda: bool,
    gbda: Option<GetBufferDeviceAddress>,
    bda_layout: Handle,
    mvb: Vec<(GgmlType, Handle)>,
    ops: Vec<(u32, Handle)>,
    /// a command buffer is being recorded (operations queue up until a read or write)
    rec: Mutex<bool>,
    /// graph buffers: (address, buffer, size)
    gbufs: Mutex<Vec<(u64, Handle, u64)>>,
}

unsafe impl Send for Vulkan {}
unsafe impl Sync for Vulkan {}

/// Scratch size for activations and results (bigger products are split).
const SCRATCH: u64 = 32 << 20;
const STAGING: u64 = 64 << 20;

#[repr(C)]
struct Push {
    rows: u32,
    cols: u32,
    w_off: u32,
    nb: u32,
    row0: u32,
}

impl Vulkan {
    /// Open the best Vulkan GPU (discrete first; TESSERA_VULKAN_DEVICE=<n> picks one; software devices only when
    /// nothing else exists).
    pub fn open() -> Result<Vulkan, String> {
        if SPV.is_empty() {
            return Err("this build has no Vulkan kernels".into());
        }
        let lib = Lib::open().ok_or("no Vulkan loader found (vulkan-1.dll / libvulkan.so.1)")?;
        let gipa = lib.sym(c"vkGetInstanceProcAddr");
        if gipa.is_null() {
            return Err("the Vulkan loader has no vkGetInstanceProcAddr".into());
        }
        let gipa: GetInstanceProcAddr = unsafe { std::mem::transmute(gipa) };
        std::mem::forget(lib);
        unsafe {
            let create: CreateInstance = std::mem::transmute(gipa(std::ptr::null_mut(), c"vkCreateInstance".as_ptr()).ok_or("no vkCreateInstance")?);
            let app = ApplicationInfo {
                sType: ST_APPLICATION_INFO,
                pNext: std::ptr::null(),
                pApplicationName: c"tessera".as_ptr(),
                applicationVersion: 1,
                pEngineName: c"tessera".as_ptr(),
                engineVersion: 1,
                apiVersion: API_1_2,
            };
            let ici = InstanceCreateInfo {
                sType: ST_INSTANCE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                pApplicationInfo: &app,
                enabledLayerCount: 0,
                ppEnabledLayerNames: std::ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: std::ptr::null(),
            };
            let mut inst = std::ptr::null_mut();
            ok(create(&ici, std::ptr::null(), &mut inst), "vkCreateInstance")?;
            let get = |n: &str| {
                let c = std::ffi::CString::new(n).unwrap();
                gipa(inst, c.as_ptr())
            };
            let f = Fns::load(&get)?;

            let mut n = 0u32;
            ok((f.vkEnumeratePhysicalDevices)(inst, &mut n, std::ptr::null_mut()), "listing GPUs")?;
            let mut devs = vec![std::ptr::null_mut(); n as usize];
            ok((f.vkEnumeratePhysicalDevices)(inst, &mut n, devs.as_mut_ptr()), "listing GPUs")?;
            if devs.is_empty() {
                return Err("no Vulkan GPU".into());
            }
            let info = |d: PhysicalDevice| {
                let mut props = [0u64; 128];
                (f.vkGetPhysicalDeviceProperties)(d, props.as_mut_ptr() as *mut u8);
                let bytes = std::slice::from_raw_parts(props.as_ptr() as *const u8, 1024);
                let ty = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
                let name = CStr::from_ptr(bytes[20..].as_ptr() as *const c_char).to_string_lossy().into_owned();
                (ty, name)
            };
            let rank = |ty: u32| match ty {
                PHYSICAL_DEVICE_TYPE_DISCRETE => 0,
                PHYSICAL_DEVICE_TYPE_INTEGRATED => 1,
                PHYSICAL_DEVICE_TYPE_CPU => 3,
                _ => 2,
            };
            let pick = match std::env::var("TESSERA_VULKAN_DEVICE").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(i) if i < devs.len() => devs[i],
                _ => *devs.iter().min_by_key(|d| rank(info(**d).0)).unwrap(),
            };
            let (ty, name) = info(pick);
            if ty == PHYSICAL_DEVICE_TYPE_CPU && std::env::var_os("TESSERA_VULKAN_ALLOW_CPU").is_none() {
                return Err(format!("only a software Vulkan device ({name}); set TESSERA_VULKAN_ALLOW_CPU=1 to use it"));
            }
            let mut mem: MemoryProperties = std::mem::zeroed();
            (f.vkGetPhysicalDeviceMemoryProperties)(pick, &mut mem);
            let heap = (0..mem.memoryHeapCount as usize)
                .filter(|&i| mem.memoryHeaps[i].flags & HEAP_DEVICE_LOCAL != 0)
                .map(|i| mem.memoryHeaps[i].size)
                .max()
                .unwrap_or(0);
            let mut qn = 0u32;
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(pick, &mut qn, std::ptr::null_mut());
            let mut qf = vec![QueueFamilyProperties::default(); qn as usize];
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(pick, &mut qn, qf.as_mut_ptr());
            let family = qf.iter().position(|q| q.queueFlags & QUEUE_COMPUTE != 0).ok_or("the GPU has no compute queue")? as u32;
            let prio = 1.0f32;
            let qci = DeviceQueueCreateInfo { sType: ST_DEVICE_QUEUE_CREATE_INFO, pNext: std::ptr::null(), flags: 0, queueFamilyIndex: family, queueCount: 1, pQueuePriorities: &prio };
            let api_ver = {
                let mut props = [0u64; 128];
                (f.vkGetPhysicalDeviceProperties)(pick, props.as_mut_ptr() as *mut u8);
                props[0] as u32
            };
            let gbda: Option<GetBufferDeviceAddress> = gipa(inst, c"vkGetBufferDeviceAddress".as_ptr()).map(|f| std::mem::transmute(f));
            let want_bda = api_ver >= API_1_2 && gbda.is_some() && std::env::var_os("TESSERA_VULKAN_NO_BDA").is_none();
            let mut feat = BdaFeatures {
                sType: ST_BDA_FEATURES,
                pNext: std::ptr::null_mut(),
                bufferDeviceAddress: 1,
                bufferDeviceAddressCaptureReplay: 0,
                bufferDeviceAddressMultiDevice: 0,
            };
            let mut dci = DeviceCreateInfo {
                sType: ST_DEVICE_CREATE_INFO,
                pNext: if want_bda { &mut feat as *mut BdaFeatures as *const c_void } else { std::ptr::null() },
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &qci,
                enabledLayerCount: 0,
                ppEnabledLayerNames: std::ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: std::ptr::null(),
                pEnabledFeatures: std::ptr::null(),
            };
            let mut device = std::ptr::null_mut();
            let mut bda = want_bda;
            let r = (f.vkCreateDevice)(pick, &dci, std::ptr::null(), &mut device);
            if r != 0 && want_bda {
                // no device addresses here: matrix products only
                dci.pNext = std::ptr::null();
                bda = false;
                ok((f.vkCreateDevice)(pick, &dci, std::ptr::null(), &mut device), "vkCreateDevice")?;
            } else {
                ok(r, "vkCreateDevice")?;
            }
            let mut queue = std::ptr::null_mut();
            (f.vkGetDeviceQueue)(device, family, 0, &mut queue);

            // pipeline: 3 storage buffers + push constants
            let bindings: Vec<DescriptorSetLayoutBinding> = (0..3)
                .map(|b| DescriptorSetLayoutBinding { binding: b, descriptorType: DESC_STORAGE_BUFFER, descriptorCount: 1, stageFlags: STAGE_COMPUTE, pImmutableSamplers: std::ptr::null() })
                .collect();
            let dsl = DescriptorSetLayoutCreateInfo { sType: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext: std::ptr::null(), flags: 0, bindingCount: 3, pBindings: bindings.as_ptr() };
            let mut set_layout = 0;
            ok((f.vkCreateDescriptorSetLayout)(device, &dsl, std::ptr::null(), &mut set_layout), "descriptor set layout")?;
            let pcr = PushConstantRange { stageFlags: STAGE_COMPUTE, offset: 0, size: std::mem::size_of::<Push>() as u32 };
            let plci = PipelineLayoutCreateInfo {
                sType: ST_PIPELINE_LAYOUT_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                setLayoutCount: 1,
                pSetLayouts: &set_layout,
                pushConstantRangeCount: 1,
                pPushConstantRanges: &pcr,
            };
            let mut pipe_layout = 0;
            ok((f.vkCreatePipelineLayout)(device, &plci, std::ptr::null(), &mut pipe_layout), "pipeline layout")?;
            let mut pipelines = Vec::new();
            for (id, code) in SPV {
                let Some(ty) = GgmlType::from_id(*id) else { continue };
                let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let smci = ShaderModuleCreateInfo { sType: ST_SHADER_MODULE_CREATE_INFO, pNext: std::ptr::null(), flags: 0, codeSize: words.len() * 4, pCode: words.as_ptr() };
                let mut module = 0;
                ok((f.vkCreateShaderModule)(device, &smci, std::ptr::null(), &mut module), "shader module")?;
                let cpci = ComputePipelineCreateInfo {
                    sType: ST_COMPUTE_PIPELINE_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    stage: PipelineShaderStageCreateInfo {
                        sType: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        pNext: std::ptr::null(),
                        flags: 0,
                        stage: STAGE_COMPUTE,
                        module,
                        pName: c"main".as_ptr(),
                        pSpecializationInfo: std::ptr::null(),
                    },
                    layout: pipe_layout,
                    basePipelineHandle: 0,
                    basePipelineIndex: -1,
                };
                let mut pipe = 0;
                ok((f.vkCreateComputePipelines)(device, 0, 1, &cpci, std::ptr::null(), &mut pipe), "compute pipeline")?;
                pipelines.push((ty, pipe));
            }
            // whole-layer path: pipelines without descriptor sets, everything in 128 bytes of push constants
            let (mut bda_layout, mut mvb, mut ops) = (0, Vec::new(), Vec::new());
            if bda {
                let pcr = PushConstantRange { stageFlags: STAGE_COMPUTE, offset: 0, size: 128 };
                let plci = PipelineLayoutCreateInfo {
                    sType: ST_PIPELINE_LAYOUT_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    setLayoutCount: 0,
                    pSetLayouts: std::ptr::null(),
                    pushConstantRangeCount: 1,
                    pPushConstantRanges: &pcr,
                };
                ok((f.vkCreatePipelineLayout)(device, &plci, std::ptr::null(), &mut bda_layout), "pipeline layout")?;
                for (id, code) in SPV_BDA {
                    if let Some(ty) = GgmlType::from_id(*id) {
                        mvb.push((ty, pipeline(&f, device, code, bda_layout)?));
                    }
                }
                for (id, code) in SPV_OPS {
                    ops.push((*id, pipeline(&f, device, code, bda_layout)?));
                }
            }
            let sizes = DescriptorPoolSize { ty: DESC_STORAGE_BUFFER, descriptorCount: 3 * 8192 };
            let dpci = DescriptorPoolCreateInfo { sType: ST_DESCRIPTOR_POOL_CREATE_INFO, pNext: std::ptr::null(), flags: 0, maxSets: 8192, poolSizeCount: 1, pPoolSizes: &sizes };
            let mut pool = 0;
            ok((f.vkCreateDescriptorPool)(device, &dpci, std::ptr::null(), &mut pool), "descriptor pool")?;
            let cpci = CommandPoolCreateInfo { sType: ST_COMMAND_POOL_CREATE_INFO, pNext: std::ptr::null(), flags: CMD_POOL_RESET_BUFFER, queueFamilyIndex: family };
            let mut cpool = 0;
            ok((f.vkCreateCommandPool)(device, &cpci, std::ptr::null(), &mut cpool), "command pool")?;
            let cbai = CommandBufferAllocateInfo { sType: ST_COMMAND_BUFFER_ALLOCATE_INFO, pNext: std::ptr::null(), commandPool: cpool, level: 0, commandBufferCount: 1 };
            let mut cmd = std::ptr::null_mut();
            ok((f.vkAllocateCommandBuffers)(device, &cbai, &mut cmd), "command buffer")?;
            let fci = FenceCreateInfo { sType: ST_FENCE_CREATE_INFO, pNext: std::ptr::null(), flags: 0 };
            let mut fence = 0;
            ok((f.vkCreateFence)(device, &fci, std::ptr::null(), &mut fence), "fence")?;

            let mut v = Vulkan {
                f,
                device,
                queue,
                name,
                heap,
                used: std::sync::atomic::AtomicU64::new(0),
                mem,
                set_layout,
                pipe_layout,
                pipelines,
                pool,
                cmd,
                fence,
                inner: Mutex::new(Inner {
                    weights: Vec::new(),
                    x: Buf { buf: 0, mem: 0, size: 0, ptr: std::ptr::null_mut() },
                    y: Buf { buf: 0, mem: 0, size: 0, ptr: std::ptr::null_mut() },
                    staging: Buf { buf: 0, mem: 0, size: 0, ptr: std::ptr::null_mut() },
                    readback: Buf { buf: 0, mem: 0, size: 0, ptr: std::ptr::null_mut() },
                }),
                bda,
                gbda,
                bda_layout,
                mvb,
                ops,
                rec: Mutex::new(false),
                gbufs: Mutex::new(Vec::new()),
            };
            let host = MEM_HOST_VISIBLE | MEM_HOST_COHERENT;
            let x = v.buffer(SCRATCH, BUF_STORAGE, host)?;
            let y = v.buffer(SCRATCH, BUF_STORAGE, host)?;
            let staging = v.buffer(STAGING, BUF_TRANSFER_SRC, host)?;
            let readback = v.buffer(SCRATCH, BUF_TRANSFER_DST, host)?;
            {
                let inner = v.inner.get_mut().unwrap();
                inner.x = x;
                inner.y = y;
                inner.staging = staging;
                inner.readback = readback;
            }
            Ok(v)
        }
    }

    fn mem_type(&self, bits: u32, want: u32) -> Option<u32> {
        (0..self.mem.memoryTypeCount).find(|&i| bits & (1 << i) != 0 && self.mem.memoryTypes[i as usize].propertyFlags & want == want)
    }

    unsafe fn buffer(&self, size: u64, usage: u32, props: u32) -> Result<Buf, String> {
        let f = &self.f;
        let usage = if self.bda { usage | BUF_DEVICE_ADDRESS } else { usage };
        let bci = BufferCreateInfo { sType: ST_BUFFER_CREATE_INFO, pNext: std::ptr::null(), flags: 0, size, usage, sharingMode: 0, queueFamilyIndexCount: 0, pQueueFamilyIndices: std::ptr::null() };
        let mut buf = 0;
        ok((f.vkCreateBuffer)(self.device, &bci, std::ptr::null(), &mut buf), "vkCreateBuffer")?;
        let mut req = MemoryRequirements::default();
        (f.vkGetBufferMemoryRequirements)(self.device, buf, &mut req);
        let ty = self
            .mem_type(req.memoryTypeBits, props)
            .or_else(|| self.mem_type(req.memoryTypeBits, props & !MEM_DEVICE_LOCAL | if props & MEM_DEVICE_LOCAL != 0 { MEM_HOST_VISIBLE } else { 0 }))
            .ok_or("no suitable GPU memory type")?;
        let flags = MemoryAllocateFlagsInfo { sType: ST_MEMORY_ALLOCATE_FLAGS_INFO, pNext: std::ptr::null(), flags: MEM_ALLOC_DEVICE_ADDRESS, deviceMask: 0 };
        let mai = MemoryAllocateInfo {
            sType: ST_MEMORY_ALLOCATE_INFO,
            pNext: if self.bda { &flags as *const MemoryAllocateFlagsInfo as *const c_void } else { std::ptr::null() },
            allocationSize: req.size,
            memoryTypeIndex: ty,
        };
        let mut mem = 0;
        ok((f.vkAllocateMemory)(self.device, &mai, std::ptr::null(), &mut mem), "allocating GPU memory")?;
        ok((f.vkBindBufferMemory)(self.device, buf, mem, 0), "vkBindBufferMemory")?;
        let mut ptr = std::ptr::null_mut();
        if self.mem.memoryTypes[ty as usize].propertyFlags & MEM_HOST_VISIBLE != 0 {
            ok((f.vkMapMemory)(self.device, mem, 0, !0u64, 0, &mut ptr), "vkMapMemory")?;
        }
        Ok(Buf { buf, mem, size, ptr: ptr as *mut u8 })
    }

    /// Record with `rec`, submit, wait.
    unsafe fn run(&self, rec: impl FnOnce(CommandBuffer)) -> Result<(), String> {
        self.flush()?;
        let f = &self.f;
        ok((f.vkResetCommandBuffer)(self.cmd, 0), "vkResetCommandBuffer")?;
        let bi = CommandBufferBeginInfo { sType: ST_COMMAND_BUFFER_BEGIN_INFO, pNext: std::ptr::null(), flags: CMD_BUFFER_ONE_TIME, pInheritanceInfo: std::ptr::null() };
        ok((f.vkBeginCommandBuffer)(self.cmd, &bi), "vkBeginCommandBuffer")?;
        rec(self.cmd);
        ok((f.vkEndCommandBuffer)(self.cmd), "vkEndCommandBuffer")?;
        let si = SubmitInfo {
            sType: ST_SUBMIT_INFO,
            pNext: std::ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: std::ptr::null(),
            pWaitDstStageMask: std::ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &self.cmd,
            signalSemaphoreCount: 0,
            pSignalSemaphores: std::ptr::null(),
        };
        ok((f.vkQueueSubmit)(self.queue, 1, &si, self.fence), "vkQueueSubmit")?;
        ok((f.vkWaitForFences)(self.device, 1, &self.fence, 1, u64::MAX), "vkWaitForFences")?;
        ok((f.vkResetFences)(self.device, 1, &self.fence), "vkResetFences")
    }
}

impl Backend for Vulkan {
    fn graph(&self) -> Option<&dyn Graph> {
        (self.bda && self.ops.len() == 7 && !self.mvb.is_empty()).then_some(self as &dyn Graph)
    }

    fn name(&self) -> String {
        format!("Vulkan: {} ({:.1} GB)", self.name, self.heap as f64 / 1e9)
    }

    fn free_memory(&self) -> u64 {
        // without VK_EXT_memory_budget: 80% of the device-local heap minus what Tessera uploaded
        (self.heap / 10 * 8).saturating_sub(self.used.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn supports(&self, ty: GgmlType) -> bool {
        self.pipelines.iter().any(|(t, _)| *t == ty)
    }

    fn upload(&self, bytes: &[u8]) -> Result<usize, String> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let size = (bytes.len() as u64).div_ceil(4) * 4;
            let dst = self.buffer(size, BUF_STORAGE | BUF_TRANSFER_DST, MEM_DEVICE_LOCAL)?;
            if !dst.ptr.is_null() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.ptr, bytes.len());
            } else {
                let st = (inner.staging.buf, inner.staging.ptr, inner.staging.size);
                for (k, chunk) in bytes.chunks(st.2 as usize).enumerate() {
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), st.1, chunk.len());
                    let n = (chunk.len() as u64).div_ceil(4) * 4;
                    let copy = BufferCopy { srcOffset: 0, dstOffset: k as u64 * st.2, size: n.min(size - k as u64 * st.2) };
                    self.run(|c| (self.f.vkCmdCopyBuffer)(c, st.0, dst.buf, 1, &copy))?;
                }
            }
            let mut set = 0;
            let dsai = DescriptorSetAllocateInfo { sType: ST_DESCRIPTOR_SET_ALLOCATE_INFO, pNext: std::ptr::null(), descriptorPool: self.pool, descriptorSetCount: 1, pSetLayouts: &self.set_layout };
            ok((self.f.vkAllocateDescriptorSets)(self.device, &dsai, &mut set), "allocating a descriptor set")?;
            let infos = [
                DescriptorBufferInfo { buffer: dst.buf, offset: 0, range: !0u64 },
                DescriptorBufferInfo { buffer: inner.x.buf, offset: 0, range: !0u64 },
                DescriptorBufferInfo { buffer: inner.y.buf, offset: 0, range: !0u64 },
            ];
            let writes: Vec<WriteDescriptorSet> = (0..3)
                .map(|i| WriteDescriptorSet {
                    sType: ST_WRITE_DESCRIPTOR_SET,
                    pNext: std::ptr::null(),
                    dstSet: set,
                    dstBinding: i as u32,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: DESC_STORAGE_BUFFER,
                    pImageInfo: std::ptr::null(),
                    pBufferInfo: &infos[i],
                    pTexelBufferView: std::ptr::null(),
                })
                .collect();
            (self.f.vkUpdateDescriptorSets)(self.device, 3, writes.as_ptr(), 0, std::ptr::null());
            self.used.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            let addr = self.addr(dst.buf);
            inner.weights.push((dst, set, addr));
            Ok(inner.weights.len() - 1)
        }
    }

    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: &[f32], nb: usize, out: &mut [f32]) -> Result<(), String> {
        let pipe = self.pipelines.iter().find(|(t, _)| *t == ty).map(|(_, p)| *p).ok_or_else(|| format!("no Vulkan kernel for {ty}"))?;
        assert_eq!(x.len(), nb * cols);
        assert_eq!(out.len(), nb * rows);
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let set = inner.weights[w.buf].1;
        // as many activation vectors per pass as the scratch buffers hold
        let per = ((SCRATCH as usize / 4) / cols.max(rows)).max(1);
        for (c, (xs, ys)) in x.chunks(per * cols).zip(out.chunks_mut(per * rows)).enumerate() {
            let n = xs.len() / cols;
            let _ = c;
            unsafe {
                std::ptr::copy_nonoverlapping(xs.as_ptr() as *const u8, inner.x.ptr, xs.len() * 4);
                self.run(|cb| {
                    let f = &self.f;
                    (f.vkCmdBindPipeline)(cb, PIPELINE_BIND_COMPUTE, pipe);
                    (f.vkCmdBindDescriptorSets)(cb, PIPELINE_BIND_COMPUTE, self.pipe_layout, 0, 1, &set, 0, std::ptr::null());
                    // at most 65535 workgroups per dimension: split long matrices
                    const MAXG: usize = 65535;
                    let mut row0 = 0usize;
                    while row0 < rows {
                        let groups = (rows - row0).div_ceil(4).min(MAXG);
                        let push = Push { rows: rows as u32, cols: cols as u32, w_off: w.offset as u32, nb: n as u32, row0: row0 as u32 };
                        (f.vkCmdPushConstants)(cb, self.pipe_layout, STAGE_COMPUTE, 0, std::mem::size_of::<Push>() as u32, &push as *const Push as *const c_void);
                        (f.vkCmdDispatch)(cb, groups as u32, n as u32, 1);
                        row0 += groups * 4;
                    }
                    let mb = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: std::ptr::null(), srcAccessMask: ACCESS_SHADER_WRITE, dstAccessMask: ACCESS_HOST_READ };
                    (f.vkCmdPipelineBarrier)(cb, PIPE_STAGE_COMPUTE, PIPE_STAGE_HOST, 0, 1, &mb, 0, std::ptr::null(), 0, std::ptr::null());
                })?;
                std::ptr::copy_nonoverlapping(inner.y.ptr as *const f32, ys.as_mut_ptr(), ys.len());
            }
        }
        Ok(())
    }
}

/// A compute pipeline from SPIR-V.
unsafe fn pipeline(f: &Fns, device: Device, code: &[u8], layout: Handle) -> Result<Handle, String> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let smci = ShaderModuleCreateInfo { sType: ST_SHADER_MODULE_CREATE_INFO, pNext: std::ptr::null(), flags: 0, codeSize: words.len() * 4, pCode: words.as_ptr() };
    let mut module = 0;
    ok((f.vkCreateShaderModule)(device, &smci, std::ptr::null(), &mut module), "shader module")?;
    let cpci = ComputePipelineCreateInfo {
        sType: ST_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        stage: PipelineShaderStageCreateInfo {
            sType: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            stage: STAGE_COMPUTE,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: std::ptr::null(),
        },
        layout,
        basePipelineHandle: 0,
        basePipelineIndex: -1,
    };
    let mut pipe = 0;
    ok((f.vkCreateComputePipelines)(device, 0, 1, &cpci, std::ptr::null(), &mut pipe), "compute pipeline")?;
    Ok(pipe)
}

/// Push constants: 64-bit addresses first, then 32-bit values (the order the shaders declare them in).
struct Pc(Vec<u8>);
impl Pc {
    fn new() -> Pc {
        Pc(Vec::with_capacity(128))
    }
    fn a(mut self, v: u64) -> Pc {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn i(mut self, v: i32) -> Pc {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u(mut self, v: u32) -> Pc {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn f(mut self, v: f32) -> Pc {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

impl Vulkan {
    fn addr(&self, buf: Handle) -> u64 {
        match (self.bda, self.gbda) {
            (true, Some(g)) => unsafe { g(self.device, &BufferDeviceAddressInfo { sType: ST_BUFFER_DEVICE_ADDRESS_INFO, pNext: std::ptr::null(), buffer: buf }) },
            _ => 0,
        }
    }

    /// Submit what was recorded and wait for it.
    fn flush(&self) -> Result<(), String> {
        let mut r = self.rec.lock().unwrap_or_else(|e| e.into_inner());
        if !*r {
            return Ok(());
        }
        *r = false;
        unsafe {
            let f = &self.f;
            ok((f.vkEndCommandBuffer)(self.cmd), "vkEndCommandBuffer")?;
            let si = SubmitInfo {
                sType: ST_SUBMIT_INFO,
                pNext: std::ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: std::ptr::null(),
                pWaitDstStageMask: std::ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &self.cmd,
                signalSemaphoreCount: 0,
                pSignalSemaphores: std::ptr::null(),
            };
            ok((f.vkQueueSubmit)(self.queue, 1, &si, self.fence), "vkQueueSubmit")?;
            ok((f.vkWaitForFences)(self.device, 1, &self.fence, 1, u64::MAX), "vkWaitForFences")?;
            ok((f.vkResetFences)(self.device, 1, &self.fence), "vkResetFences")
        }
    }

    /// Queue one dispatch into the recording (started if needed), followed by a barrier.
    fn dispatch(&self, pipe: Handle, pc: &Pc, groups: (u32, u32, u32)) -> Result<(), String> {
        let mut r = self.rec.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let f = &self.f;
            if !*r {
                ok((f.vkResetCommandBuffer)(self.cmd, 0), "vkResetCommandBuffer")?;
                let bi = CommandBufferBeginInfo { sType: ST_COMMAND_BUFFER_BEGIN_INFO, pNext: std::ptr::null(), flags: CMD_BUFFER_ONE_TIME, pInheritanceInfo: std::ptr::null() };
                ok((f.vkBeginCommandBuffer)(self.cmd, &bi), "vkBeginCommandBuffer")?;
                *r = true;
            }
            (f.vkCmdBindPipeline)(self.cmd, PIPELINE_BIND_COMPUTE, pipe);
            (f.vkCmdPushConstants)(self.cmd, self.bda_layout, STAGE_COMPUTE, 0, pc.0.len() as u32, pc.0.as_ptr() as *const c_void);
            (f.vkCmdDispatch)(self.cmd, groups.0.max(1), groups.1.max(1), groups.2.max(1));
            let mb = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: std::ptr::null(), srcAccessMask: ACCESS_SHADER_WRITE, dstAccessMask: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE };
            (f.vkCmdPipelineBarrier)(self.cmd, PIPE_STAGE_COMPUTE, PIPE_STAGE_COMPUTE, 0, 1, &mb, 0, std::ptr::null(), 0, std::ptr::null());
        }
        Ok(())
    }

    fn op(&self, id: u32) -> Result<Handle, String> {
        self.ops.iter().find(|(i, _)| *i == id).map(|(_, p)| *p).ok_or_else(|| format!("no Vulkan op {id}"))
    }

    /// The graph buffer holding address `d`: (buffer, offset inside it, bytes left from there).
    fn find(&self, d: u64) -> Result<(Handle, u64, u64), String> {
        let g = self.gbufs.lock().unwrap_or_else(|e| e.into_inner());
        g.iter()
            .find(|(a, _, sz)| d >= *a && d < a + sz)
            .map(|(a, b, sz)| (*b, d - a, a + sz - d))
            .ok_or_else(|| "not a Tessera GPU buffer".to_string())
    }
}

impl Graph for Vulkan {
    fn alloc(&self, n: usize) -> Result<DevF, String> {
        let b = unsafe { self.buffer((n as u64 * 4).max(4), BUF_STORAGE | BUF_TRANSFER_SRC | BUF_TRANSFER_DST, MEM_DEVICE_LOCAL)? };
        let a = self.addr(b.buf);
        self.gbufs.lock().unwrap_or_else(|e| e.into_inner()).push((a, b.buf, b.size));
        Ok(a)
    }

    fn write(&self, d: DevF, x: &[f32]) -> Result<(), String> {
        self.flush()?;
        let (buf, off, _) = self.find(d)?;
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        for (k, chunk) in bytes.chunks(STAGING as usize).enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), inner.staging.ptr, chunk.len());
                let copy = BufferCopy { srcOffset: 0, dstOffset: off + (k as u64) * STAGING, size: chunk.len() as u64 };
                self.run(|c| (self.f.vkCmdCopyBuffer)(c, inner.staging.buf, buf, 1, &copy))?;
            }
        }
        Ok(())
    }

    fn read(&self, d: DevF, out: &mut [f32]) -> Result<(), String> {
        self.flush()?;
        let (buf, off, _) = self.find(d)?;
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let total = out.len() * 4;
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, total) };
        for (k, chunk) in dst.chunks_mut(SCRATCH as usize).enumerate() {
            unsafe {
                let copy = BufferCopy { srcOffset: off + (k as u64) * SCRATCH, dstOffset: 0, size: chunk.len() as u64 };
                self.run(|c| {
                    (self.f.vkCmdCopyBuffer)(c, buf, inner.readback.buf, 1, &copy);
                    let mb = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: std::ptr::null(), srcAccessMask: ACCESS_TRANSFER_WRITE, dstAccessMask: ACCESS_HOST_READ };
                    (self.f.vkCmdPipelineBarrier)(c, PIPE_STAGE_TRANSFER, PIPE_STAGE_HOST, 0, 1, &mb, 0, std::ptr::null(), 0, std::ptr::null());
                })?;
                std::ptr::copy_nonoverlapping(inner.readback.ptr, chunk.as_mut_ptr(), chunk.len());
            }
        }
        Ok(())
    }

    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: DevF, y: DevF, nb: usize) -> Result<(), String> {
        let pipe = self.mvb.iter().find(|(t, _)| *t == ty).map(|(_, p)| *p).ok_or_else(|| format!("no Vulkan kernel for {ty}"))?;
        let base = self.inner.lock().unwrap_or_else(|e| e.into_inner()).weights[w.buf].2;
        const MAXG: usize = 65535;
        let mut row0 = 0usize;
        while row0 < rows {
            let groups = (rows - row0).div_ceil(4).min(MAXG);
            let pc = Pc::new().a(base).a(x).a(y).u(rows as u32).u(cols as u32).u(w.offset as u32).u(nb as u32).u(row0 as u32);
            self.dispatch(pipe, &pc, (groups as u32, nb as u32, 1))?;
            row0 += groups * 4;
        }
        Ok(())
    }

    fn rms_norm(&self, x: DevF, w: DevF, out: DevF, n: usize, rows: usize, eps: f32) -> Result<(), String> {
        self.dispatch(self.op(1)?, &Pc::new().a(x).a(w).a(out).i(n as i32).f(eps), (rows as u32, 1, 1))
    }

    fn rope(&self, x: DevF, nb: usize, heads: usize, hd: usize, n_dims: usize, pos0: usize, pscale: f32, base: f32, ff: Option<DevF>, neox: bool, mscale: f32) -> Result<(), String> {
        let pc = Pc::new().a(x).a(ff.unwrap_or(0)).i(heads as i32).i(hd as i32).i(n_dims as i32).i(pos0 as i32).f(pscale).f(base).i(neox as i32).f(mscale);
        self.dispatch(self.op(2)?, &pc, ((n_dims as u32 / 2).div_ceil(64), heads as u32, nb as u32))
    }

    fn attention(&self, q: DevF, kc: DevF, vc: DevF, out: DevF, scratch: DevF, nb: usize, n_head: usize, group: usize, hd: usize, kv_dim: usize, pos0: usize, window: usize, scale: f32, n_ctx: usize) -> Result<(), String> {
        let pc = Pc::new()
            .a(q)
            .a(kc)
            .a(vc)
            .a(out)
            .a(scratch)
            .i(n_head as i32)
            .i(group as i32)
            .i(hd as i32)
            .i(kv_dim as i32)
            .i(pos0 as i32)
            .i(window as i32)
            .f(scale)
            .i(n_ctx as i32);
        self.dispatch(self.op(3)?, &pc, (n_head as u32, nb as u32, 1))
    }

    fn add(&self, x: DevF, y: DevF, n: usize) -> Result<(), String> {
        self.dispatch(self.op(4)?, &Pc::new().a(x).a(y).i(n as i32), ((n as u32).div_ceil(256), 1, 1))
    }

    fn add_bias(&self, x: DevF, bias: DevF, n: usize, total: usize) -> Result<(), String> {
        self.dispatch(self.op(5)?, &Pc::new().a(x).a(bias).i(n as i32).i(total as i32), ((total as u32).div_ceil(256), 1, 1))
    }

    fn glu(&self, g: DevF, u: DevF, n: usize, gelu: bool) -> Result<(), String> {
        self.dispatch(self.op(6)?, &Pc::new().a(g).a(u).i(n as i32).i(gelu as i32), ((n as u32).div_ceil(256), 1, 1))
    }

    fn store_kv(&self, src: DevF, cache: DevF, n: usize, pos0: usize, total: usize) -> Result<(), String> {
        self.dispatch(self.op(7)?, &Pc::new().a(src).a(cache).i(n as i32).i(pos0 as i32).i(total as i32), ((total as u32).div_ceil(256), 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel against the CPU (dequantise and dot) on random rows; skipped without a Vulkan device.
    #[test]
    fn kernels_match_cpu() {
        let v = match Vulkan::open() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("no Vulkan here, skipped: {e}");
                return;
            }
        };
        eprintln!("testing on {}", v.name());
        let mut seed = 99u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (rows, cols, nb) = (37, 512, 3);
        let x: Vec<f32> = (0..nb * cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        for &(id, _) in SPV {
            let ty = GgmlType::from_id(id).unwrap();
            let rb = ty.bytes_for(cols as u64).unwrap() as usize;
            let ts = ty.type_size() as usize;
            let mut w: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
            let f16_at: &[usize] = match ty {
                GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Iq4Xs => &[0],
                GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
                GgmlType::Q2K => &[80, 82],
                GgmlType::Q3K => &[108],
                GgmlType::Q6K => &[208],
                _ => &[],
            };
            if ts > 4 {
                for blk in w.chunks_exact_mut(ts) {
                    for &o in f16_at {
                        blk[o] = 0;
                        blk[o + 1] = 0x20;
                    }
                }
            } else if ty == GgmlType::F32 {
                for c in w.chunks_exact_mut(4) {
                    c.copy_from_slice(&((rnd() % 1000) as f32 / 1000.0).to_le_bytes());
                }
            } else {
                for c in w.chunks_exact_mut(2) {
                    c[1] &= 0x3f;
                }
            }
            // put the matrix at an odd offset inside a bigger buffer, like an expert view
            let pad = 6;
            let mut buf = vec![0u8; pad];
            buf.extend_from_slice(&w);
            let id_buf = v.upload(&buf).unwrap();
            let mut got = vec![0f32; nb * rows];
            Backend::matmul(&v, DevMat { buf: id_buf, offset: pad }, ty, rows, cols, &x, nb, &mut got).unwrap();
            let f = tessera_cpu::quant::block_fn(ty).unwrap();
            for b in 0..nb {
                for r in 0..rows {
                    let want = tessera_cpu::quant::row_dot(ty, f, &w[r * rb..(r + 1) * rb], &x[b * cols..(b + 1) * cols]);
                    let g = got[b * rows + r];
                    assert!((g - want).abs() <= 1e-3 * want.abs().max(1.0), "{ty} row {r} batch {b}: vulkan {g}, cpu {want}");
                }
            }
            eprintln!("{ty}: ok");
        }
    }
}
