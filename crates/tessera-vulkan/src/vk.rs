//! The small part of the Vulkan API Tessera uses, declared by hand (no bindings crate) and loaded at runtime from
//! the system loader (vulkan-1.dll / libvulkan.so.1).
#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void};

pub type Instance = *mut c_void;
pub type PhysicalDevice = *mut c_void;
pub type Device = *mut c_void;
pub type Queue = *mut c_void;
pub type CommandBuffer = *mut c_void;
pub type Handle = u64; // non-dispatchable handles
pub type VkResult = i32;

pub const API_1_1: u32 = (1 << 22) | (1 << 12);

// structure types
pub const ST_APPLICATION_INFO: u32 = 0;
pub const ST_INSTANCE_CREATE_INFO: u32 = 1;
pub const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const ST_DEVICE_CREATE_INFO: u32 = 3;
pub const ST_SUBMIT_INFO: u32 = 4;
pub const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const ST_FENCE_CREATE_INFO: u32 = 8;
pub const ST_BUFFER_CREATE_INFO: u32 = 12;
pub const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const ST_MEMORY_BARRIER: u32 = 46;

pub const QUEUE_COMPUTE: u32 = 0x2;
pub const MEM_DEVICE_LOCAL: u32 = 0x1;
pub const MEM_HOST_VISIBLE: u32 = 0x2;
pub const MEM_HOST_COHERENT: u32 = 0x4;
pub const HEAP_DEVICE_LOCAL: u32 = 0x1;
pub const BUF_TRANSFER_SRC: u32 = 0x1;
pub const BUF_TRANSFER_DST: u32 = 0x2;
pub const BUF_STORAGE: u32 = 0x20;
pub const DESC_STORAGE_BUFFER: u32 = 7;
pub const STAGE_COMPUTE: u32 = 0x20;
pub const PIPELINE_BIND_COMPUTE: u32 = 1;
pub const PIPE_STAGE_TRANSFER: u32 = 0x1000;
pub const PIPE_STAGE_COMPUTE: u32 = 0x800;
pub const PIPE_STAGE_HOST: u32 = 0x4000;
pub const ACCESS_SHADER_WRITE: u32 = 0x40;
pub const ACCESS_HOST_READ: u32 = 0x2000;
pub const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
pub const ACCESS_SHADER_READ: u32 = 0x20;
pub const CMD_POOL_RESET_BUFFER: u32 = 0x2;
pub const CMD_BUFFER_ONE_TIME: u32 = 0x1;
pub const PHYSICAL_DEVICE_TYPE_DISCRETE: u32 = 2;
pub const PHYSICAL_DEVICE_TYPE_INTEGRATED: u32 = 1;
pub const PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

#[repr(C)]
pub struct ApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}
#[repr(C)]
pub struct InstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pApplicationInfo: *const ApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryType {
    pub propertyFlags: u32,
    pub heapIndex: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryHeap {
    pub size: u64,
    pub flags: u32,
}
#[repr(C)]
pub struct MemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [MemoryType; 32],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [MemoryHeap; 16],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QueueFamilyProperties {
    pub queueFlags: u32,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: [u32; 3],
}
#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}
#[repr(C)]
pub struct DeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const DeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const c_void,
}
#[repr(C)]
pub struct BufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}
#[repr(C)]
#[derive(Default)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memoryTypeBits: u32,
}
#[repr(C)]
pub struct MemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: u64,
    pub memoryTypeIndex: u32,
}
#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub codeSize: usize,
    pub pCode: *const u32,
}
#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: u32,
    pub pImmutableSamplers: *const c_void,
}
#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub bindingCount: u32,
    pub pBindings: *const DescriptorSetLayoutBinding,
}
#[repr(C)]
pub struct PushConstantRange {
    pub stageFlags: u32,
    pub offset: u32,
    pub size: u32,
}
#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const Handle,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const PushConstantRange,
}
#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: Handle,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}
#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: Handle,
    pub basePipelineHandle: Handle,
    pub basePipelineIndex: i32,
}
#[repr(C)]
pub struct DescriptorPoolSize {
    pub ty: u32,
    pub descriptorCount: u32,
}
#[repr(C)]
pub struct DescriptorPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub maxSets: u32,
    pub poolSizeCount: u32,
    pub pPoolSizes: *const DescriptorPoolSize,
}
#[repr(C)]
pub struct DescriptorSetAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub descriptorPool: Handle,
    pub descriptorSetCount: u32,
    pub pSetLayouts: *const Handle,
}
#[repr(C)]
pub struct DescriptorBufferInfo {
    pub buffer: Handle,
    pub offset: u64,
    pub range: u64,
}
#[repr(C)]
pub struct WriteDescriptorSet {
    pub sType: u32,
    pub pNext: *const c_void,
    pub dstSet: Handle,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
    pub descriptorType: u32,
    pub pImageInfo: *const c_void,
    pub pBufferInfo: *const DescriptorBufferInfo,
    pub pTexelBufferView: *const c_void,
}
#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
}
#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: Handle,
    pub level: u32,
    pub commandBufferCount: u32,
}
#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pInheritanceInfo: *const c_void,
}
#[repr(C)]
pub struct SubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const Handle,
    pub pWaitDstStageMask: *const u32,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const CommandBuffer,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const Handle,
}
#[repr(C)]
pub struct FenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
}
#[repr(C)]
pub struct BufferCopy {
    pub srcOffset: u64,
    pub dstOffset: u64,
    pub size: u64,
}
#[repr(C)]
pub struct MemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: u32,
    pub dstAccessMask: u32,
}

type PFN = unsafe extern "system" fn();

macro_rules! fns {
    ($($name:ident : fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        pub struct Fns { $(pub $name: unsafe extern "system" fn($($arg),*) $(-> $ret)?,)* }
        impl Fns {
            /// SAFETY: `get` returns the address of the named Vulkan function (or null).
            pub unsafe fn load(get: &dyn Fn(&str) -> Option<PFN>) -> Result<Fns, String> {
                Ok(Fns { $($name: {
                    let f = get(stringify!($name)).ok_or(concat!("Vulkan function ", stringify!($name), " missing"))?;
                    std::mem::transmute::<PFN, unsafe extern "system" fn($($arg),*) $(-> $ret)?>(f)
                },)* })
            }
        }
    };
}

fns! {
    vkEnumeratePhysicalDevices: fn(Instance, *mut u32, *mut PhysicalDevice) -> VkResult;
    vkGetPhysicalDeviceProperties: fn(PhysicalDevice, *mut u8);
    vkGetPhysicalDeviceMemoryProperties: fn(PhysicalDevice, *mut MemoryProperties);
    vkGetPhysicalDeviceQueueFamilyProperties: fn(PhysicalDevice, *mut u32, *mut QueueFamilyProperties);
    vkCreateDevice: fn(PhysicalDevice, *const DeviceCreateInfo, *const c_void, *mut Device) -> VkResult;
    vkGetDeviceQueue: fn(Device, u32, u32, *mut Queue);
    vkCreateBuffer: fn(Device, *const BufferCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkGetBufferMemoryRequirements: fn(Device, Handle, *mut MemoryRequirements);
    vkAllocateMemory: fn(Device, *const MemoryAllocateInfo, *const c_void, *mut Handle) -> VkResult;
    vkBindBufferMemory: fn(Device, Handle, Handle, u64) -> VkResult;
    vkMapMemory: fn(Device, Handle, u64, u64, u32, *mut *mut c_void) -> VkResult;
    vkCreateShaderModule: fn(Device, *const ShaderModuleCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkCreateDescriptorSetLayout: fn(Device, *const DescriptorSetLayoutCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkCreatePipelineLayout: fn(Device, *const PipelineLayoutCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkCreateComputePipelines: fn(Device, Handle, u32, *const ComputePipelineCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkCreateDescriptorPool: fn(Device, *const DescriptorPoolCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkAllocateDescriptorSets: fn(Device, *const DescriptorSetAllocateInfo, *mut Handle) -> VkResult;
    vkUpdateDescriptorSets: fn(Device, u32, *const WriteDescriptorSet, u32, *const c_void);
    vkCreateCommandPool: fn(Device, *const CommandPoolCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkAllocateCommandBuffers: fn(Device, *const CommandBufferAllocateInfo, *mut CommandBuffer) -> VkResult;
    vkBeginCommandBuffer: fn(CommandBuffer, *const CommandBufferBeginInfo) -> VkResult;
    vkEndCommandBuffer: fn(CommandBuffer) -> VkResult;
    vkResetCommandBuffer: fn(CommandBuffer, u32) -> VkResult;
    vkCmdBindPipeline: fn(CommandBuffer, u32, Handle);
    vkCmdBindDescriptorSets: fn(CommandBuffer, u32, Handle, u32, u32, *const Handle, u32, *const u32);
    vkCmdPushConstants: fn(CommandBuffer, Handle, u32, u32, u32, *const c_void);
    vkCmdDispatch: fn(CommandBuffer, u32, u32, u32);
    vkCmdCopyBuffer: fn(CommandBuffer, Handle, Handle, u32, *const BufferCopy);
    vkCmdPipelineBarrier: fn(CommandBuffer, u32, u32, u32, u32, *const MemoryBarrier, u32, *const c_void, u32, *const c_void);
    vkCreateFence: fn(Device, *const FenceCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkResetFences: fn(Device, u32, *const Handle) -> VkResult;
    vkWaitForFences: fn(Device, u32, *const Handle, u32, u64) -> VkResult;
    vkQueueSubmit: fn(Queue, u32, *const SubmitInfo, Handle) -> VkResult;
}

pub type GetInstanceProcAddr = unsafe extern "system" fn(Instance, *const c_char) -> Option<PFN>;
pub type CreateInstance = unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut Instance) -> VkResult;

// ---- Vulkan 1.2 buffer device address (raw GPU pointers in shaders) ----
pub const API_1_2: u32 = (1 << 22) | (2 << 12);
pub const ST_BDA_FEATURES: u32 = 1000257000;
pub const ST_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1000060000;
pub const ST_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1000244001;
pub const BUF_DEVICE_ADDRESS: u32 = 0x20000;
pub const MEM_ALLOC_DEVICE_ADDRESS: u32 = 0x2;
pub const ACCESS_TRANSFER_READ: u32 = 0x800;

#[repr(C)]
pub struct BdaFeatures {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub bufferDeviceAddress: u32,
    pub bufferDeviceAddressCaptureReplay: u32,
    pub bufferDeviceAddressMultiDevice: u32,
}
#[repr(C)]
pub struct MemoryAllocateFlagsInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub deviceMask: u32,
}
#[repr(C)]
pub struct BufferDeviceAddressInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub buffer: Handle,
}
pub type GetBufferDeviceAddress = unsafe extern "system" fn(Device, *const BufferDeviceAddressInfo) -> u64;
