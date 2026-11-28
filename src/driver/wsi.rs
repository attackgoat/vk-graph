//! Generated WSI bindings newer than those provided by Ash.

pub(crate) use vulkanalia_sys as raw;

use {
    ash::vk::{self, Handle as _},
    raw::Handle as _,
    std::mem::transmute,
};

// Both bindings use the same Vulkan pNext ABI. Keep the node in scope until the call finishes.
macro_rules! push_next {
    ($head:ident, $node:ident) => {{
        $node.next = $head.p_next;
        $head.p_next = std::ptr::addr_of_mut!($node).cast();
    }};
}

pub(crate) use push_next;

pub(crate) const TIMING_QUEUE_FULL: vk::Result =
    vk::Result::from_raw(raw::Result::ERROR_PRESENT_TIMING_QUEUE_FULL_EXT.as_raw());

pub(crate) fn device_handle(device: &ash::Device) -> raw::Device {
    raw::Device::from_raw(device.handle().as_raw() as usize)
}

pub(crate) fn swapchain_handle(swapchain: vk::SwapchainKHR) -> raw::SwapchainKHR {
    raw::SwapchainKHR::from_raw(swapchain.as_raw())
}

pub(crate) fn result(result: raw::Result) -> vk::Result {
    vk::Result::from_raw(result.as_raw())
}

// The Vulkan loader returns an erased function pointer. Each call below names its registry
// signature, and only loads procedures from an enabled device extension.
macro_rules! load {
    ($instance:expr, $device:expr, $name:literal, $function:ty) => {
        unsafe {
            $instance
                .get_device_proc_addr($device.handle(), $name.as_ptr())
                .map(|function| transmute::<unsafe extern "system" fn(), $function>(function))
        }
    };
}

pub(crate) fn load_present_wait2(
    instance: &ash::Instance,
    device: &ash::Device,
) -> Option<raw::PFN_vkWaitForPresent2KHR> {
    load!(
        instance,
        device,
        c"vkWaitForPresent2KHR",
        raw::PFN_vkWaitForPresent2KHR
    )
}

#[derive(Debug)]
pub(crate) struct TimingFunctions {
    pub calibrate: raw::PFN_vkGetCalibratedTimestampsKHR,
    pub domains: raw::PFN_vkGetSwapchainTimeDomainPropertiesEXT,
    pub past: raw::PFN_vkGetPastPresentationTimingEXT,
    pub refresh: raw::PFN_vkGetSwapchainTimingPropertiesEXT,
    pub set_queue_size: raw::PFN_vkSetSwapchainPresentTimingQueueSizeEXT,
}

impl TimingFunctions {
    pub fn load(instance: &ash::Instance, device: &ash::Device) -> Option<Self> {
        Some(Self {
            calibrate: load!(
                instance,
                device,
                c"vkGetCalibratedTimestampsKHR",
                raw::PFN_vkGetCalibratedTimestampsKHR
            )?,
            domains: load!(
                instance,
                device,
                c"vkGetSwapchainTimeDomainPropertiesEXT",
                raw::PFN_vkGetSwapchainTimeDomainPropertiesEXT
            )?,
            past: load!(
                instance,
                device,
                c"vkGetPastPresentationTimingEXT",
                raw::PFN_vkGetPastPresentationTimingEXT
            )?,
            refresh: load!(
                instance,
                device,
                c"vkGetSwapchainTimingPropertiesEXT",
                raw::PFN_vkGetSwapchainTimingPropertiesEXT
            )?,
            set_queue_size: load!(
                instance,
                device,
                c"vkSetSwapchainPresentTimingQueueSizeEXT",
                raw::PFN_vkSetSwapchainPresentTimingQueueSizeEXT
            )?,
        })
    }
}
