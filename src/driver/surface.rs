//! Native platform window surface types.

use {
    super::{
        DriverError,
        device::Device,
        instance::Instance,
        swapchain::FIFO_LATEST_READY,
        wsi::{self, raw},
    },
    ash::{khr, vk},
    ash_window::create_surface,
    log::warn,
    raw_window_handle::{HasDisplayHandle, HasWindowHandle},
    std::{
        fmt::{Debug, Formatter},
        thread::panicking,
    },
};

/// Presentation features usable on a particular surface by this device.
#[derive(Clone, Copy, Debug, Default)]
pub struct PresentationCapabilities {
    /// Whether present IDs can be waited on, using wait2 where supported by the surface.
    pub present_wait: bool,

    /// Whether the surface advertises absolute targets and first-pixel timing feedback.
    ///
    /// Check the live swapchain separately for a usable clock domain and present mode.
    pub present_timing: bool,

    /// Whether the device enables `VK_NV_present_metering`. It has no surface query.
    pub present_metering: bool,

    /// Whether the surface advertises a present mode optimized for `VK_NV_low_latency2`.
    pub low_latency: bool,
}

#[derive(Default)]
pub(crate) struct SurfacePresentation {
    pub id2: bool,
    pub wait2: bool,
    pub timing_stages: raw::PresentStageFlagsEXT,
    pub latency_modes: Vec<vk::PresentModeKHR>,
}

impl SurfacePresentation {
    pub fn supports_timing(&self) -> bool {
        self.timing_stages.intersects(
            raw::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_VISIBLE
                | raw::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT,
        )
    }
}

/// Smart pointer handle to a [`vk::SurfaceKHR`] object.
///
/// See [`VkSurfaceKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkSurfaceKHR.html).
#[read_only::cast]
pub struct Surface {
    /// The device which owns this surface resource.
    ///
    /// _Note:_ This field is read-only.
    pub device: Device,

    /// The native Vulkan resource handle of this surface.
    ///
    /// _Note:_ This field is read-only.
    pub handle: vk::SurfaceKHR,
}

impl Surface {
    /// Queries surface capabilities.
    ///
    /// See [`vkGetPhysicalDeviceSurfaceCapabilitiesKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkGetPhysicalDeviceSurfaceCapabilitiesKHR.html).
    pub fn capabilities(&self) -> Result<vk::SurfaceCapabilitiesKHR, DriverError> {
        let khr_surface = Device::expect_vk_khr_surface(&self.device);

        unsafe {
            khr_surface
                .get_physical_device_surface_capabilities(self.device.physical.handle, self.handle)
        }
        .map_err(|err| {
            warn!("unable to get surface capabilities: {err}");

            DriverError::Unsupported
        })
    }

    /// Creates a surface from a raw window display handle.
    ///
    /// `device` must have been created with platform specific surface extensions enabled.
    ///
    /// See [`VkSurfaceKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkSurfaceKHR.html).
    #[profiling::function]
    pub fn create(
        device: &Device,
        display: impl HasDisplayHandle,
        window: impl HasWindowHandle,
    ) -> Result<Self, DriverError> {
        let device = device.clone();

        let display_handle = display.display_handle().map_err(|err| {
            warn!("unable to get display handle: {err}");

            DriverError::Unsupported
        })?;
        let window_handle = window.window_handle().map_err(|err| {
            warn!("unable to get window handle: {err}");

            DriverError::Unsupported
        })?;

        let handle = unsafe {
            create_surface(
                Instance::entry(&device.physical.instance),
                &device.physical.instance,
                display_handle.as_raw(),
                window_handle.as_raw(),
                None,
            )
        }
        .map_err(|err| {
            warn!("unable to create surface: {err}");

            DriverError::Unsupported
        })?;

        Ok(Self { device, handle })
    }

    /// Lists the supported surface formats.
    ///
    /// See [`vkGetPhysicalDeviceSurfaceFormatsKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkGetPhysicalDeviceSurfaceFormatsKHR.html).
    #[profiling::function]
    pub fn formats(&self) -> Result<Vec<vk::SurfaceFormatKHR>, DriverError> {
        let khr_surface = Device::expect_vk_khr_surface(&self.device);

        unsafe {
            khr_surface
                .get_physical_device_surface_formats(self.device.physical.handle, self.handle)
        }
        .map_err(|err| {
            warn!("unable to get surface formats: {err}");

            DriverError::Unsupported
        })
    }

    /// Helper function to automatically select the best UNORM format, if one is available.
    #[profiling::function]
    pub fn linear(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
        formats
            .iter()
            .find(|&&vk::SurfaceFormatKHR { format, .. }| {
                matches!(
                    format,
                    vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM
                )
            })
            .copied()
    }

    /// Helper function to automatically select the best UNORM format.
    ///
    /// **_NOTE:_** The default surface format is undefined, and although legal the results _may_
    /// not support presentation. You should prefer to use [`Surface::linear`] and fall back to
    /// supported values manually.
    pub fn linear_or_default(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
        Self::linear(formats).unwrap_or_else(|| formats.first().copied().unwrap_or_default())
    }

    /// Selects a supported composite alpha mode, preferring `requested` and then `OPAQUE`.
    pub fn composite_alpha_or_default(
        supported: vk::CompositeAlphaFlagsKHR,
        requested: vk::CompositeAlphaFlagsKHR,
    ) -> vk::CompositeAlphaFlagsKHR {
        if supported.contains(requested) {
            return requested;
        }

        if supported.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
            return vk::CompositeAlphaFlagsKHR::OPAQUE;
        }

        [
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::INHERIT,
        ]
        .into_iter()
        .find(|mode| supported.contains(*mode))
        .unwrap_or(requested)
    }

    /// Returns `true` if the given queue family supports presentation on this surface.
    ///
    /// See [`vkGetPhysicalDeviceSurfaceSupportKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkGetPhysicalDeviceSurfaceSupportKHR.html).
    pub fn physical_device_support(&self, queue_family_index: u32) -> Result<bool, DriverError> {
        let khr_surface = Device::expect_vk_khr_surface(&self.device);

        unsafe {
            khr_surface
                .get_physical_device_surface_support(
                    self.device.physical.handle,
                    queue_family_index,
                    self.handle,
                )
                .map_err(|err| {
                    warn!("unable to get physical device support: {err}");

                    match err {
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                        | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                        vk::Result::ERROR_SURFACE_LOST_KHR => DriverError::InvalidData,
                        _ => DriverError::Unsupported,
                    }
                })
        }
    }

    /// Queries supported presentation modes.
    ///
    /// See [`vkGetPhysicalDeviceSurfacePresentModesKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkGetPhysicalDeviceSurfacePresentModesKHR.html).
    pub fn present_modes(&self) -> Result<Vec<vk::PresentModeKHR>, DriverError> {
        self.present_modes_vk().map_err(|err| {
            warn!("unable to get present modes: {err}");

            DriverError::Unsupported
        })
    }

    pub(crate) fn present_modes_vk(&self) -> Result<Vec<vk::PresentModeKHR>, vk::Result> {
        let khr_surface = Device::expect_vk_khr_surface(&self.device);
        let physical = &self.device.physical;
        let mut modes = unsafe {
            khr_surface.get_physical_device_surface_present_modes(physical.handle, self.handle)?
        };

        if !physical.vk_khr_present_mode_fifo_latest_ready {
            modes.retain(|&mode| mode != FIFO_LATEST_READY);
        }

        Ok(modes)
    }

    /// Queries this surface for support of optional presentation features.
    pub fn presentation_capabilities(&self) -> Result<PresentationCapabilities, DriverError> {
        let support = self.presentation_support(true, true).map_err(|err| {
            warn!("unable to get surface presentation capabilities: {err}");

            match err {
                vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                    DriverError::OutOfMemory
                }
                vk::Result::ERROR_SURFACE_LOST_KHR => DriverError::InvalidData,
                _ => DriverError::Unsupported,
            }
        })?;
        let physical = &self.device.physical;

        Ok(PresentationCapabilities {
            present_wait: support.wait2 || physical.vk_khr_present_wait.is_some(),
            present_timing: support.supports_timing(),
            present_metering: physical.vk_nv_present_metering,
            low_latency: !support.latency_modes.is_empty(),
        })
    }

    pub(crate) fn presentation_support(
        &self,
        timing: bool,
        low_latency: bool,
    ) -> Result<SurfacePresentation, vk::Result> {
        let physical = &self.device.physical;
        let query_timing = timing && Device::presentation_timing(&self.device).is_some();
        let query_latency = low_latency && physical.vk_nv_low_latency2;
        let query_wait2 = Device::present_wait2(&self.device).is_some();
        if !query_wait2 && !query_timing && !query_latency {
            return Ok(SurfacePresentation::default());
        }

        let loader = khr::get_surface_capabilities2::Instance::new(
            Instance::entry(&physical.instance),
            &physical.instance,
        );
        let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(self.handle);
        let mut id2 = raw::SurfaceCapabilitiesPresentId2KHR::default();
        let mut wait2 = raw::SurfaceCapabilitiesPresentWait2KHR::default();
        let mut timing = raw::PresentTimingSurfaceCapabilitiesEXT::default();
        let mut latency = vk::LatencySurfaceCapabilitiesNV::default();
        let mut capabilities = vk::SurfaceCapabilities2KHR::default();

        if physical.vk_khr_present_id2 {
            wsi::push_next!(capabilities, id2);
        }

        if query_wait2 {
            wsi::push_next!(capabilities, wait2);
        }

        if query_timing {
            wsi::push_next!(capabilities, timing);
        }

        if query_latency {
            capabilities = capabilities.push_next(&mut latency);
        }

        unsafe {
            loader.get_physical_device_surface_capabilities2(
                physical.handle,
                &info,
                &mut capabilities,
            )?;
        }

        let id2 = id2.present_id2_supported == vk::TRUE;
        let wait2 = id2 && wait2.present_wait2_supported == vk::TRUE;
        let timing_stages = if id2
            && timing.present_timing_supported == vk::TRUE
            && timing.present_at_absolute_time_supported == vk::TRUE
        {
            timing.present_stage_queries
        } else {
            raw::PresentStageFlagsEXT::empty()
        };
        let mut latency_modes = vec![vk::PresentModeKHR::FIFO; latency.present_mode_count as usize];
        if !latency_modes.is_empty() {
            let mut latency = vk::LatencySurfaceCapabilitiesNV {
                present_mode_count: latency_modes.len() as u32,
                p_present_modes: latency_modes.as_mut_ptr(),
                ..Default::default()
            };
            let mut capabilities = vk::SurfaceCapabilities2KHR::default().push_next(&mut latency);
            unsafe {
                loader.get_physical_device_surface_capabilities2(
                    physical.handle,
                    &info,
                    &mut capabilities,
                )?;
            }
            latency_modes.truncate(latency.present_mode_count as usize);
            if !physical.vk_khr_present_mode_fifo_latest_ready {
                latency_modes.retain(|&mode| mode != FIFO_LATEST_READY);
            }
        }

        Ok(SurfacePresentation {
            id2,
            wait2,
            timing_stages,
            latency_modes,
        })
    }

    /// Helper function to automatically select the best sRGB format, if one is available.
    #[profiling::function]
    pub fn srgb(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
        formats
            .iter()
            .find(
                |&&vk::SurfaceFormatKHR {
                     color_space,
                     format,
                 }| {
                    matches!(color_space, vk::ColorSpaceKHR::SRGB_NONLINEAR)
                        && matches!(
                            format,
                            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
                        )
                },
            )
            .copied()
    }

    /// Helper function to automatically select the best sRGB format.
    ///
    /// **_NOTE:_** The default surface format is undefined, and although legal the results _may_
    /// not support presentation. You should prefer to use [`Surface::srgb`] and fall back to
    /// supported values manually.
    pub fn srgb_or_default(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
        Self::srgb(formats).unwrap_or_else(|| formats.first().copied().unwrap_or_default())
    }
}

impl Debug for Surface {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(stringify!(Surface))
            .field("handle", &self.handle)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl Drop for Surface {
    #[profiling::function]
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        let khr_surface = Device::expect_vk_khr_surface(&self.device);

        unsafe {
            khr_surface.destroy_surface(self.handle, None);
        }
    }
}

impl Eq for Surface {}

impl PartialEq for Surface {
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

#[cfg(test)]
mod test {
    use super::Surface;
    use ash::vk;

    #[test]
    fn linear_prefers_known_unorm_formats() {
        let formats = [
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_SRGB,
                ..Default::default()
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_UNORM,
                ..Default::default()
            },
        ];

        assert_eq!(
            Surface::linear(&formats).unwrap().format,
            vk::Format::R8G8B8A8_UNORM
        );
    }

    #[test]
    fn linear_or_default_falls_back_to_first_format() {
        let formats = [vk::SurfaceFormatKHR {
            format: vk::Format::R16G16B16A16_SFLOAT,
            ..Default::default()
        }];

        assert_eq!(
            Surface::linear_or_default(&formats).format,
            vk::Format::R16G16B16A16_SFLOAT
        );
    }

    #[test]
    fn srgb_prefers_known_srgb_formats() {
        let formats = [
            vk::SurfaceFormatKHR {
                color_space: vk::ColorSpaceKHR::DISPLAY_P3_NONLINEAR_EXT,
                format: vk::Format::B8G8R8A8_SRGB,
            },
            vk::SurfaceFormatKHR {
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                format: vk::Format::R8G8B8A8_SRGB,
            },
        ];

        assert_eq!(
            Surface::srgb(&formats).unwrap().format,
            vk::Format::R8G8B8A8_SRGB
        );
    }

    #[test]
    fn srgb_or_default_falls_back_to_first_format() {
        let formats = [vk::SurfaceFormatKHR {
            color_space: vk::ColorSpaceKHR::DISPLAY_P3_NONLINEAR_EXT,
            format: vk::Format::R16G16B16A16_SFLOAT,
        }];

        assert_eq!(
            Surface::srgb_or_default(&formats).format,
            vk::Format::R16G16B16A16_SFLOAT
        );
    }

    #[test]
    fn composite_alpha_prefers_requested_supported_mode() {
        let supported =
            vk::CompositeAlphaFlagsKHR::OPAQUE | vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED;

        assert_eq!(
            Surface::composite_alpha_or_default(
                supported,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            ),
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
        );
    }

    #[test]
    fn composite_alpha_falls_back_to_opaque() {
        let supported =
            vk::CompositeAlphaFlagsKHR::OPAQUE | vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED;

        assert_eq!(
            Surface::composite_alpha_or_default(
                supported,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            ),
            vk::CompositeAlphaFlagsKHR::OPAQUE
        );
    }
}
