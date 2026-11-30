//! Checked dispatch for optional presentation commands.

use {
    super::instance::Instance,
    ash::{ext, khr, vk},
    std::{
        ffi::{CStr, c_void},
        ptr,
    },
};

fn load_optional<T>(
    mut resolve: impl FnMut(&CStr) -> vk::PFN_vkVoidFunction,
    load: impl FnOnce(&mut dyn FnMut(&CStr) -> *const c_void) -> T,
) -> Option<T> {
    let mut missing = false;
    let table = load(&mut |name| {
        let proc = resolve(name);
        missing |= proc.is_none();
        proc.map_or(ptr::null(), |proc| proc as *const c_void)
    });

    // Ash substitutes panic stubs for missing symbols. Never retain a table containing one.
    (!missing).then_some(table)
}

pub(crate) fn load_present_wait2(
    instance: &ash::Instance,
    device: &ash::Device,
) -> Option<vk::PFN_vkWaitForPresent2KHR> {
    load_optional(
        |name| unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) },
        |resolve| khr::present_wait2::DeviceFn::load(resolve),
    )
    .map(|table| table.wait_for_present2_khr)
}

pub(crate) struct TimingFunctions {
    pub calibrate: vk::PFN_vkGetCalibratedTimestampsKHR,
    pub calibrated_timestamps: khr::calibrated_timestamps::Instance,
    pub timing: ext::present_timing::DeviceFn,
}

impl TimingFunctions {
    pub fn load(instance: &Instance, device: &ash::Device) -> Option<Self> {
        let entry = Instance::entry(instance);
        unsafe {
            entry.get_instance_proc_addr(
                instance.handle(),
                c"vkGetPhysicalDeviceCalibrateableTimeDomainsKHR".as_ptr(),
            )?;
        }

        let resolve =
            |name: &CStr| unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) };
        Some(Self {
            calibrate: load_optional(resolve, |resolve| {
                khr::calibrated_timestamps::DeviceFn::load(resolve)
            })?
            .get_calibrated_timestamps_khr,
            calibrated_timestamps: khr::calibrated_timestamps::Instance::load(entry, instance),
            timing: load_optional(resolve, |resolve| {
                ext::present_timing::DeviceFn::load(resolve)
            })?,
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn optional_dispatch_requires_every_symbol() {
        unsafe extern "system" fn resolved() {}

        let load = |missing| {
            load_optional(
                |name| (name != missing).then_some(resolved),
                |resolve| ext::present_timing::DeviceFn::load(resolve),
            )
        };
        assert!(load(c"vkGetPastPresentationTimingEXT").is_none());
        assert!(load(c"no missing symbols").is_some());
    }
}
