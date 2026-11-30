use {
    log::{debug, error},
    openxr as xr,
    std::{
        fmt::{Debug, Formatter},
        mem::transmute,
        ops::Deref,
        ptr,
    },
    vk_graph::driver::{
        ash::{
            self,
            vk::{self, Handle as _},
        },
        device::Device,
        instance::{ApiVersion, Instance},
        physical_device::PhysicalDevice,
    },
};

pub struct XrInstance {
    device: Device,
    event_buf: xr::EventDataBuffer,
    instance: xr::Instance,
    system: xr::SystemId,
}

impl XrInstance {
    pub fn new() -> Result<Self, InstanceCreateError> {
        #[cfg(feature = "linked")]
        let xr_entry = xr::Entry::linked();

        #[cfg(not(feature = "linked"))]
        let xr_entry = unsafe { xr::Entry::load() }.map_err(|err| {
            debug!("OpenXR loader unavailable: {err}");

            InstanceCreateError::OpenXRUnsupported
        })?;
        let available_extensions = xr_entry.enumerate_extensions().unwrap_or_default();
        let mut required_extensions = xr::ExtensionSet::default();
        required_extensions.khr_vulkan_enable2 = available_extensions.khr_vulkan_enable2;

        if !required_extensions.khr_vulkan_enable2 {
            return Err(InstanceCreateError::VulkanUnsupported);
        }

        let app_info = xr::ApplicationInfo {
            api_version: xr::Version::new(1, 0, 0),
            application_name: "vk-graph-example-vr",
            application_version: 0,
            engine_name: "vk-graph-example-vr",
            engine_version: 0,
        };
        let xr_instance = xr_entry
            .create_instance(&app_info, &required_extensions, &[])
            .map_err(|err| {
                error!("Unable to create OpenXR instance: {err}");

                InstanceCreateError::OpenXRUnsupported
            })?;
        let xr::InstanceProperties {
            runtime_name,
            runtime_version,
        } = xr_instance.properties().map_err(|err| {
            error!("OpenXR instance properties: {err}");

            InstanceCreateError::OpenXRUnsupported
        })?;

        debug!(
            "loaded OpenXR runtime: {} {}",
            runtime_name, runtime_version
        );

        let system = xr_instance
            .system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
            .map_err(|err| {
                error!("OpenXR system: {err}");

                InstanceCreateError::OpenXRUnsupported
            })?;
        if !xr_instance
            .enumerate_environment_blend_modes(system, xr::ViewConfigurationType::PRIMARY_STEREO)
            .unwrap_or_default()
            .contains(&xr::EnvironmentBlendMode::OPAQUE)
        {
            error!("OpenXR opaque blend mode not supported");

            return Err(InstanceCreateError::OpenXRUnsupported);
        }

        let xr::vulkan::Requirements {
            max_api_version_supported,
            min_api_version_supported,
        } = xr_instance
            .graphics_requirements::<xr::Vulkan>(system)
            .map_err(|err| {
                error!("OpenXR vulkan requirements: {err}");

                InstanceCreateError::OpenXRUnsupported
            })?;

        unsafe {
            let entry = ash::Entry::load().map_err(|err| {
                error!("Vulkan entry point: {err}");

                InstanceCreateError::VulkanUnsupported
            })?;
            let loader_version = entry
                .try_enumerate_instance_version()
                .map_err(|err| {
                    error!("Vulkan loader version: {err}");

                    InstanceCreateError::VulkanUnsupported
                })?
                .unwrap_or(vk::API_VERSION_1_0);
            let loader_version = ApiVersion::try_from(loader_version).map_err(|err| {
                error!("unsupported Vulkan loader version: {err}");

                InstanceCreateError::VulkanUnsupported
            })?;

            // OpenXR represents Vulkan's dispatchable instance handle as an opaque pointer.
            let get_instance_proc_addr = transmute::<
                vk::PFN_vkGetInstanceProcAddr,
                xr::sys::platform::VkGetInstanceProcAddr,
            >(entry.static_fn().get_instance_proc_addr);

            let runtime_versions = min_api_version_supported..=max_api_version_supported;
            let mut version_cap = loader_version.min(Instance::DEFAULT_API_VERSION);
            let (vk_instance, physical_device) = loop {
                let api_version = [ApiVersion::Vulkan14, ApiVersion::Vulkan13, ApiVersion::Vulkan12]
                    .into_iter()
                    .find(|&version| {
                        version <= version_cap
                            && runtime_versions.contains(&xr::Version::new(
                                version.major() as _,
                                version.minor() as _,
                                0,
                            ))
                    })
                    .ok_or_else(|| {
                        error!(
                            "OpenXR Vulkan range {min_api_version_supported}–{max_api_version_supported} is incompatible with the Vulkan 1.{} cap",
                            version_cap.minor(),
                        );

                        InstanceCreateError::VulkanUnsupported
                    })?;
                let app_info = vk::ApplicationInfo::default().api_version(api_version.into());
                let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
                let xr_vk_instance = xr_instance
                    .create_vulkan_instance(
                        system,
                        get_instance_proc_addr,
                        ptr::from_ref(&create_info).cast(),
                    )
                    .map_err(|err| {
                        error!("OpenXR unable to create Vulkan instance: {err}");

                        InstanceCreateError::OpenXRUnsupported
                    })?
                    .map_err(vk::Result::from_raw)
                    .map_err(|err| {
                        error!("Vulkan instance create: {err}");

                        InstanceCreateError::VulkanUnsupported
                    })?;
                // OpenXR created this handle for the application without custom allocation
                // callbacks. Give vk-graph ownership before any further fallible work.
                let vk_instance = Instance::try_from_owned_handle(
                    entry.clone(),
                    vk::Instance::from_raw(xr_vk_instance as _),
                    api_version,
                )
                .map_err(|err| {
                    error!("Vulkan instance load: {err}");

                    InstanceCreateError::VulkanUnsupported
                })?;
                let physical_device = xr_instance
                    .vulkan_graphics_device(system, xr_vk_instance)
                    .map(|handle| vk::PhysicalDevice::from_raw(handle as _))
                    .map_err(|err| {
                        error!("OpenXR unable to select Vulkan graphics device: {err}");

                        InstanceCreateError::OpenXRUnsupported
                    })?;
                if physical_device.is_null() {
                    error!("OpenXR returned a null physical device");

                    return Err(InstanceCreateError::VulkanUnsupported);
                }
                let properties = vk_instance.get_physical_device_properties(physical_device);
                let device_version =
                    ApiVersion::try_from(properties.api_version).map_err(|err| {
                        error!("unsupported OpenXR physical device Vulkan version: {err}");

                        InstanceCreateError::VulkanUnsupported
                    })?;
                if device_version >= api_version {
                    break (vk_instance, physical_device);
                }

                // OpenXR can only select the GPU after instance creation. Recreate the instance
                // for the selected GPU's version before asking the runtime to create the device.
                version_cap = device_version;
            };

            let physical_device = PhysicalDevice::try_from_ash(&vk_instance, physical_device)
                .map_err(|err| {
                    error!("Vulkan physical device: {err}");

                    InstanceCreateError::VulkanUnsupported
                })?;

            let ash_device = physical_device
                .create_ash_device(|create_info| {
                    let device = xr_instance
                        .create_vulkan_device(
                            system,
                            get_instance_proc_addr,
                            physical_device.handle.as_raw() as _,
                            ptr::from_ref(&create_info).cast(),
                        )
                        .map_err(|err| {
                            error!("OpenXR unable to create Vulkan device: {err}");

                            vk::Result::ERROR_INITIALIZATION_FAILED
                        })?
                        .map_err(vk::Result::from_raw)?;
                    let device = vk::Device::from_raw(device as _);

                    Ok(ash::Device::load(vk_instance.fp_v1_0(), device))
                })
                .map_err(|err| {
                    error!("Vulkan device: {err}");

                    InstanceCreateError::VulkanUnsupported
                })?;
            let device =
                Device::try_from_ash(ash_device.clone(), physical_device).map_err(|err| {
                    ash_device.destroy_device(None);

                    error!("Vulkan device: {err}");
                    InstanceCreateError::VulkanUnsupported
                })?;
            let event_buf = xr::EventDataBuffer::new();

            Ok(Self {
                device,
                event_buf,
                instance: xr_instance,
                system,
            })
        }
    }

    #[inline]
    pub fn create_session(
        this: &Self,
        queue_family_index: u32,
        queue_index: u32,
    ) -> xr::Result<(
        xr::Session<xr::Vulkan>,
        xr::FrameWaiter,
        xr::FrameStream<xr::Vulkan>,
    )> {
        unsafe {
            this.instance.create_session_with_guard::<xr::Vulkan>(
                this.system,
                &xr::vulkan::SessionCreateInfo {
                    instance: this.device.physical.instance.handle().as_raw() as _,
                    physical_device: this.device.physical.handle.as_raw() as _,
                    device: this.device.handle().as_raw() as _,
                    queue_family_index,
                    queue_index,
                },
                // The session and frame handles can outlive XrInstance.
                Box::new(this.device.clone()),
            )
        }
    }

    pub fn device(this: &Self) -> &Device {
        &this.device
    }

    #[inline]
    pub fn enumerate_view_configuration_views(
        this: &Self,
        ty: xr::ViewConfigurationType,
    ) -> xr::Result<Vec<xr::ViewConfigurationView>> {
        this.enumerate_view_configuration_views(this.system, ty)
    }

    /// Get the next event, if available
    ///
    /// Returns immediately regardless of whether an event was available.
    #[inline]
    pub fn poll_event(this: &mut Self) -> xr::Result<Option<xr::Event<'_>>> {
        this.instance.poll_event(&mut this.event_buf)
    }

    #[allow(dead_code)]
    pub fn system(this: &Self) -> xr::SystemId {
        this.system
    }
}

impl Debug for XrInstance {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("Instance")
    }
}

impl Deref for XrInstance {
    type Target = xr::Instance;

    fn deref(&self) -> &Self::Target {
        &self.instance
    }
}

#[derive(Debug)]
pub enum InstanceCreateError {
    OpenXRUnsupported,
    VulkanUnsupported,
}
