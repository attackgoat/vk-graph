//! Logical device types

use {
    super::{
        DriverError,
        fence::{FencePayloads, drop_fence_payloads},
        instance::{ApiVersion, Instance, InstanceInfoBuilder},
        physical_device::PhysicalDevice,
        wsi,
    },
    ash::{ext, khr, nv, vk},
    derive_builder::Builder,
    gpu_allocator::{
        AllocatorDebugSettings,
        vulkan::{Allocator, AllocatorCreateDesc},
    },
    log::{error, info, trace, warn},
    raw_window_handle::HasDisplayHandle,
    std::{
        collections::HashMap,
        ffi::CString,
        fmt::{Debug, Formatter},
        mem::{ManuallyDrop, forget},
        ops::Deref,
        panic::{AssertUnwindSafe, catch_unwind},
        slice,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, Ordering},
            mpsc::{self, Receiver, SyncSender, TrySendError},
        },
        thread::{self, JoinHandle, ThreadId, panicking},
    },
};

#[cfg(debug_assertions)]
use std::time::{Duration, Instant};

#[cfg(feature = "parking_lot")]
use parking_lot::Mutex;

#[cfg(test)]
use crate::test_support::disposal::{DisposalReport, DisposalTracker};

#[cfg(not(feature = "parking_lot"))]
use std::sync::Mutex;

const DROP_WORKER_QUEUE_CAPACITY: usize = 64;

#[cfg(debug_assertions)]
const DEFAULT_SLOW_FENCE_WARNING_NS: u64 = 100_000_000;

fn run_drop_worker<T>(queue_rx: Receiver<DropWorkerMessage<T>>, drop_value: fn(T) -> bool) {
    profiling::register_thread!();

    let mut had_failure = false;

    while let Ok(message) = queue_rx.recv() {
        match message {
            DropWorkerMessage::Drop(value) => {
                profiling::scope!("drop fence payloads");

                match catch_unwind(AssertUnwindSafe(|| drop_value(value))) {
                    Ok(true) => {}
                    Ok(false) => had_failure = true,
                    Err(_) => {
                        had_failure = true;

                        error!("fence payload batch panicked while being dropped");
                    }
                }
            }
            DropWorkerMessage::Barrier(reply_tx) => {
                profiling::scope!("wait for fence cleanup");

                let _ = reply_tx.send(!had_failure);
                had_failure = false;
            }
        }
    }
}

fn select_physical_device(
    instance: &Instance,
    mut index: usize,
) -> Result<PhysicalDevice, DriverError> {
    let mut physical_devices = Instance::physical_devices(instance)?
        .into_iter()
        .collect::<Vec<_>>();
    if physical_devices.is_empty() {
        warn!("unable to find physical devices");

        return Err(DriverError::Unsupported);
    }

    if index >= physical_devices.len() {
        index = 0;
    }

    let physical_device = physical_devices.remove(index);

    Ok(physical_device)
}

/// Keeps background cleanup of completed fence payloads enabled for a device.
///
/// Guards active at the same time share a device worker. Dropping the final guard signals that
/// worker to drain and detaches it, after which newly completed fence payloads are dropped
/// synchronously. Re-enabling cleanup may start another worker while the detached worker drains.
#[must_use = "dropping the final guard disables background fence cleanup"]
pub struct BackgroundFenceCleanupGuard {
    device: Device,
}

impl BackgroundFenceCleanupGuard {
    /// Waits until fence payloads previously queued to the current worker are dropped.
    ///
    /// This does not poll or wait for fences. A fence must first be observed as signaled before its
    /// payload is queued for background cleanup.
    ///
    /// Returns [`DriverError::InvalidData`] if the worker reports a payload-drop failure since its
    /// previous wait or cannot complete this wait. Failure reporting is shared and best-effort;
    /// concurrent waiters are not guaranteed to observe the same failure. Failures during
    /// synchronous queue-full fallback are logged but are not reported here.
    #[profiling::function]
    pub fn wait_for_pending_cleanup(&self) -> Result<(), DriverError> {
        Device::fence_cleanup_worker_handle(&self.device).map_or(Ok(()), |worker| {
            worker
                .wait_for_pending_drops()
                .map_err(|()| DriverError::InvalidData)
        })
    }
}

impl Drop for BackgroundFenceCleanupGuard {
    fn drop(&mut self) {
        Device::release_background_fence_cleanup(&self.device);
    }
}

#[derive(Default)]
struct BackgroundFenceCleanupState {
    guard_count: usize,
    worker: Option<DropWorker<FencePayloads>>,
}

/// Opaque handle to a device object.
#[read_only::embed]
#[derive(Clone)]
pub struct Device {
    #[readonly]
    pub(self) inner: Arc<DeviceInner>,

    /// The selected physical device.
    ///
    /// This contains the physical device's advertised features, properties, limits, memory
    /// properties, queue families, and Vulkan extension support. Extension support is exposed with
    /// fields named after the Vulkan extension, for example
    /// `device.physical.vk_khr_acceleration_structure.is_some()`.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub physical: Box<PhysicalDevice>,
}

impl Device {
    /// Sets the warning threshold for completed fence waits on this device.
    ///
    /// `None` disables slow-fence warnings. This does not change how long Vulkan waits for a fence.
    #[cfg(debug_assertions)]
    pub fn set_slow_fence_warning_threshold(this: &Self, threshold: Option<Duration>) {
        let nanoseconds = threshold.map_or(u64::MAX, |duration| {
            u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX - 1)
        });
        this.inner
            .slow_fence_warning_ns
            .store(nanoseconds, Ordering::Relaxed);
    }

    /// Observes completed device destruction without retaining the device or its instance.
    ///
    /// All device clones and resources must be released before destruction can complete.
    /// Observe [`Instance::disposal_report`] separately to check instance destruction as well.
    #[cfg(test)]
    pub(crate) fn disposal_report(this: &Self) -> DisposalReport {
        this.inner.disposal.report()
    }

    /// Constructs a new device using the given configuration.
    ///
    /// Intended for headless or manually managed setups. Does not infer or enable platform-specific
    /// surface extensions. Use [`Self::try_from_display`] if you need to create surfaces later.
    #[profiling::function]
    pub fn create(info: impl Into<DeviceInfo>) -> Result<Self, DriverError> {
        let DeviceInfo {
            debug,
            physical_device_index,
        } = info.into();
        let instance_info = InstanceInfoBuilder::default().debug(debug);
        let instance = Instance::create(instance_info)?;
        let physical_device = select_physical_device(&instance, physical_device_index)?;

        Self::try_from_physical_device(physical_device)
    }

    /// Creates a device with the given configuration, enabling the display's required surface
    /// extensions on its instance.
    #[profiling::function]
    pub fn try_from_display(
        display: impl HasDisplayHandle,
        info: impl Into<DeviceInfo>,
    ) -> Result<Self, DriverError> {
        let DeviceInfo {
            debug,
            physical_device_index,
        } = info.into();
        let instance_info = InstanceInfoBuilder::default().debug(debug);
        let instance = Instance::try_from_display(display, instance_info)?;
        let physical_device = select_physical_device(&instance, physical_device_index)?;

        Self::try_from_physical_device(physical_device)
    }

    /// Constructs a new device using the given physical device.
    #[profiling::function]
    pub fn try_from_physical_device(physical_device: PhysicalDevice) -> Result<Self, DriverError> {
        let device = unsafe {
            physical_device.create_ash_device(|device_create_info| {
                physical_device.instance.create_device(
                    physical_device.handle,
                    &device_create_info,
                    None,
                )
            })
        }
        .map_err(|err| {
            error!("unable to create device: {err}");

            DriverError::Unsupported
        })?;

        info!("created {}", physical_device.properties_v1_0.device_name);

        unsafe { Self::try_from_ash(device, physical_device) }
    }

    pub(crate) fn background_fence_cleanup_enabled(this: &Self) -> bool {
        this.inner.fence_cleanup_enabled.load(Ordering::Acquire)
    }

    /// Begins recording a command buffer on this device.
    ///
    /// This is a thin wrapper around [`ash::Device::begin_command_buffer`] that maps Vulkan errors
    /// to [`DriverError`] variants.
    pub fn begin_command_buffer(
        this: &Self,
        cmd: vk::CommandBuffer,
        begin_info: &vk::CommandBufferBeginInfo,
    ) -> Result<(), DriverError> {
        unsafe {
            this.begin_command_buffer(cmd, begin_info).map_err(|err| {
                warn!("unable to begin command buffer: {err}");

                match err {
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    /// Begins a Vulkan debug label region on `command_buffer` when debug labeling is enabled.
    ///
    /// Returns without doing any work if debug mode is `false`.
    pub fn begin_debug_utils_label(
        this: &Self,
        command_buffer: vk::CommandBuffer,
        label_name: impl AsRef<str>,
    ) -> Result<(), DriverError> {
        if !this.physical.instance.info.debug {
            return Ok(());
        }

        let Ok(label_name) = CString::new(label_name.as_ref()) else {
            warn!("invalid label name");

            return Err(DriverError::InvalidData);
        };

        let ext = Self::try_vk_ext_debug_utils(this)?;

        unsafe {
            ext.cmd_begin_debug_utils_label(
                command_buffer,
                &vk::DebugUtilsLabelEXT::default().label_name(label_name.as_c_str()),
            );
        }

        Ok(())
    }

    /// Clears Vulkan private-data metadata associated with `object_type` and `object_handle`.
    pub(crate) fn clear_private_data_object_name<T>(
        this: &Self,
        object_type: vk::ObjectType,
        object_handle: T,
    ) -> Result<(), DriverError>
    where
        T: vk::Handle + Copy,
    {
        if this.inner.private_data_slot.is_none() {
            return Ok(());
        }

        if object_handle.is_null() {
            warn!("invalid object handle");

            return Err(DriverError::InvalidData);
        }

        let object_key = (object_type, object_handle.as_raw());
        let previous_metadata_id = Self::with_object_metadata_ids(this, |object_to_metadata_id| {
            object_to_metadata_id.remove(&object_key)
        });

        if previous_metadata_id.is_none() {
            return Ok(());
        }

        let ext = Self::try_vk_ext_private_data(this)?;
        let private_data_slot = this
            .inner
            .private_data_slot
            .expect("missing private data slot");

        if let Err(err) = unsafe { ext.set_private_data(object_handle, private_data_slot, 0) } {
            Self::with_object_metadata_ids(this, |object_metadata_ids| {
                if let Some(metadata_id) = previous_metadata_id {
                    object_metadata_ids.insert(object_key, metadata_id);
                }
            });

            warn!("unable to clear private data object name: {err}");

            return Err(match err {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                    DriverError::OutOfMemory
                }
                _ => DriverError::Unsupported,
            });
        }

        Self::with_private_data_metadata(this, |metadata| {
            metadata
                .names
                .remove(&previous_metadata_id.expect("metadata id removed"));
        });

        Ok(())
    }

    /// Records a pipeline barrier using the `VK_KHR_synchronization2` extension or the Vulkan 1.3
    /// core `vkCmdPipelineBarrier2` path.
    ///
    /// See [`vkCmdPipelineBarrier2`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdPipelineBarrier2.html)
    /// and [`VK_KHR_synchronization2`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_synchronization2.html).
    pub fn cmd_pipeline_barrier2(
        this: &Self,
        command_buffer: vk::CommandBuffer,
        dependency_info: &vk::DependencyInfo,
    ) {
        #[cfg(feature = "checked")]
        assert!(
            this.physical.vk_khr_synchronization2,
            "missing synchronization2 feature"
        );

        unsafe {
            if this.physical.api_version >= ApiVersion::Vulkan13 {
                this.cmd_pipeline_barrier2(command_buffer, dependency_info);
            } else {
                let khr_synchronization2 = Device::expect_vk_khr_synchronization2(this);

                khr_synchronization2.cmd_pipeline_barrier2(command_buffer, dependency_info);
            }
        }
    }

    /// Creates a Vulkan fence on this device.
    ///
    /// Pass `true` for `signaled` when the fence should begin in the signaled state.
    ///
    /// See [`vkCreateFence`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCreateFence.html).
    pub fn create_fence(this: &Self, signaled: bool) -> Result<vk::Fence, DriverError> {
        let mut flags = vk::FenceCreateFlags::empty();

        if signaled {
            flags |= vk::FenceCreateFlags::SIGNALED;
        }

        let create_info = vk::FenceCreateInfo::default().flags(flags);
        let allocation_callbacks = None;

        unsafe {
            this.create_fence(&create_info, allocation_callbacks)
                .map_err(|err| {
                    warn!("unable to create fence: {err}");

                    DriverError::OutOfMemory
                })
        }
    }

    /// Creates a Vulkan binary semaphore on this device.
    ///
    /// See [`vkCreateSemaphore`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCreateSemaphore.html).
    pub fn create_semaphore(this: &Self) -> Result<vk::Semaphore, DriverError> {
        let create_info = vk::SemaphoreCreateInfo::default();
        let allocation_callbacks = None;

        unsafe {
            this.create_semaphore(&create_info, allocation_callbacks)
                .map_err(|err| {
                    warn!("unable to create semaphore: {err}");

                    DriverError::OutOfMemory
                })
        }
    }

    /// Enables background cleanup of completed fence payloads on this device.
    ///
    /// Once enabled, payloads whose fences have been observed signaled are queued for destruction on
    /// a device-owned worker thread. This includes returning command buffers to their pools. Fence
    /// status checks, waits, and completion hooks remain on the calling thread. Guards active at the
    /// same time share a worker; dropping the final guard signals it to drain and detaches it without
    /// blocking. Re-enabling cleanup may start another worker while the detached worker drains. If
    /// the bounded worker queue is full, payloads are dropped synchronously on the calling thread;
    /// any resulting payload-drop panic is caught and logged.
    #[profiling::function]
    pub fn enable_background_fence_cleanup(
        this: &Self,
    ) -> Result<BackgroundFenceCleanupGuard, DriverError> {
        let state = this.inner.fence_cleanup.lock();

        #[cfg(not(feature = "parking_lot"))]
        let mut state = state.unwrap_or_else(std::sync::PoisonError::into_inner);

        #[cfg(feature = "parking_lot")]
        let mut state = state;

        if state.worker.is_none() {
            state.worker = Some(
                DropWorker::spawn_with("vk-graph-fence-cleanup", drop_fence_payloads).map_err(
                    |err| {
                        error!("unable to start background fence cleanup: {err}");

                        DriverError::Unsupported
                    },
                )?,
            );
            this.inner
                .fence_cleanup_enabled
                .store(true, Ordering::Release);
        }

        state.guard_count += 1;

        Ok(BackgroundFenceCleanupGuard {
            device: this.clone(),
        })
    }

    /// Ends recording a command buffer on this device.
    ///
    /// This is a thin wrapper around [`ash::Device::end_command_buffer`] that maps Vulkan errors
    /// to [`DriverError`] variants.
    ///
    /// See [`vkEndCommandBuffer`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkEndCommandBuffer.html).
    pub fn end_command_buffer(this: &Self, cmd: vk::CommandBuffer) -> Result<(), DriverError> {
        unsafe {
            this.end_command_buffer(cmd).map_err(|err| {
                warn!("unable to end command buffer: {err}");

                match err {
                    vk::Result::ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR => DriverError::InvalidData,
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    /// Ends a Vulkan debug label region on `command_buffer` when debug labeling is enabled.
    ///
    /// Returns without doing any work if debug mode is `false`.
    pub fn end_debug_utils_label(
        this: &Self,
        command_buffer: vk::CommandBuffer,
    ) -> Result<(), DriverError> {
        if !this.physical.instance.info.debug {
            return Ok(());
        }

        let ext = Self::try_vk_ext_debug_utils(this)?;

        unsafe {
            ext.cmd_end_debug_utils_label(command_buffer);
        }

        Ok(())
    }

    /// Helper for times when you already know that opacity micromap support is enabled.
    ///
    /// # Panics
    ///
    /// Panics if `VK_EXT_opacity_micromap` support was not enabled for this device.
    #[allow(dead_code)]
    pub(crate) fn expect_vk_ext_opacity_micromap(this: &Self) -> &ext::opacity_micromap::Device {
        this.inner
            .vk_ext_opacity_micromap
            .as_ref()
            .expect("missing VK_EXT_opacity_micromap")
    }

    /// Helper for times when you already know that the device supports the acceleration
    /// structure extension.
    ///
    /// # Panics
    ///
    /// Panics if acceleration structure support was not enabled for this device.
    pub(crate) fn expect_vk_khr_acceleration_structure(
        this: &Self,
    ) -> &khr::acceleration_structure::Device {
        this.inner
            .vk_khr_acceleration_structure
            .as_ref()
            .expect("missing VK_KHR_acceleration_structure")
    }

    /// Helper for times when you already know that present wait support is enabled.
    ///
    /// # Panics
    ///
    /// Panics if `VK_KHR_present_wait` support was not enabled for this device.
    pub(crate) fn expect_vk_khr_present_wait(this: &Self) -> &khr::present_wait::Device {
        this.inner
            .vk_khr_present_wait
            .as_ref()
            .expect("missing VK_KHR_present_wait")
    }

    /// Helper for times when you already know that the device supports the ray tracing pipeline
    /// extension.
    ///
    /// # Panics
    ///
    /// Panics if ray tracing pipeline support was not enabled for this device.
    pub(crate) fn expect_vk_khr_ray_tracing_pipeline(
        this: &Self,
    ) -> &khr::ray_tracing_pipeline::Device {
        this.inner
            .vk_khr_ray_tracing_pipeline
            .as_ref()
            .expect("missing VK_KHR_ray_tracing_pipeline")
    }

    /// Helper for times when you already know that the instance supports the surface extension.
    ///
    /// # Panics
    ///
    /// Panics if the device was not created for display window access.
    pub(crate) fn expect_vk_khr_surface(this: &Self) -> &khr::surface::Instance {
        this.inner
            .vk_khr_surface
            .as_ref()
            .expect("missing VK_KHR_surface")
    }

    /// Helper for times when you already know that the device supports the synchronization2
    /// extension.
    ///
    /// # Panics
    ///
    /// Panics if `VK_KHR_synchronization2` is not available.
    pub(crate) fn expect_vk_khr_synchronization2(this: &Self) -> &khr::synchronization2::Device {
        this.inner
            .vk_khr_synchronization2
            .as_ref()
            .expect("missing VK_KHR_synchronization2")
    }

    /// Helper for times when you already know that the device supports the swapchain extension.
    ///
    /// # Panics
    ///
    /// Panics if the device was not created for display window access.
    pub(crate) fn expect_vk_khr_swapchain(this: &Self) -> &khr::swapchain::Device {
        this.inner
            .vk_khr_swapchain
            .as_ref()
            .expect("missing VK_KHR_swapchain")
    }

    fn fence_cleanup_worker_handle(this: &Self) -> Option<DropWorkerHandle<FencePayloads>> {
        let fence_cleanup = this.inner.fence_cleanup.lock();

        #[cfg(not(feature = "parking_lot"))]
        let fence_cleanup = fence_cleanup.expect("poisoned fence cleanup lock");

        fence_cleanup.worker.as_ref().and_then(DropWorker::handle)
    }

    /// Removes local Vulkan private-data metadata without touching the Vulkan object.
    pub(crate) fn forget_private_data_object_name<T>(
        this: &Self,
        object_type: vk::ObjectType,
        object_handle: T,
    ) where
        T: vk::Handle + Copy,
    {
        if this.inner.private_data_slot.is_none() || object_handle.is_null() {
            return;
        }

        let object_key = (object_type, object_handle.as_raw());
        let Some(metadata_id) = Self::with_object_metadata_ids(this, |object_metadata_ids| {
            object_metadata_ids.remove(&object_key)
        }) else {
            return;
        };

        Self::with_private_data_metadata(this, |metadata| {
            metadata.names.remove(&metadata_id);
        });
    }

    /// Returns `true` if both handles refer to the same logical device allocation.
    pub(crate) fn is_same(lhs: &Self, rhs: &Self) -> bool {
        Arc::ptr_eq(&lhs.inner, &rhs.inner)
    }

    pub(crate) fn identity(this: &Self) -> usize {
        Arc::as_ptr(&this.inner) as usize
    }

    /// Returns the device-owned pipeline cache handle.
    pub(crate) fn pipeline_cache(this: &Self) -> vk::PipelineCache {
        this.inner.pipeline_cache
    }

    /// Merges serialized Vulkan pipeline-cache data into the device-owned cache.
    pub fn merge_pipeline_cache_data(this: &Self, data: &[u8]) -> Result<(), DriverError> {
        let info = vk::PipelineCacheCreateInfo::default().initial_data(data);

        let source =
            unsafe { this.create_pipeline_cache(&info, None) }.map_err(|err| match err {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                    DriverError::OutOfMemory
                }
                _ => DriverError::Unsupported,
            })?;

        // Safety: DO NOT BREAK THE 1-2-3 CHAIN
        // 1. Observe result but do not break control flow
        let result = unsafe { this.merge_pipeline_caches(this.inner.pipeline_cache, &[source]) }
            .map_err(|err| match err {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                    DriverError::OutOfMemory
                }
                _ => DriverError::Unsupported,
            });

        // 2. Always destroy obj
        unsafe { this.destroy_pipeline_cache(source, None) };

        // 3. Return
        result
    }

    /// Returns serialized data from the device-owned Vulkan pipeline cache.
    pub fn pipeline_cache_data(this: &Self) -> Result<Box<[u8]>, DriverError> {
        unsafe { this.get_pipeline_cache_data(this.inner.pipeline_cache) }
            .map_err(|err| match err {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                    DriverError::OutOfMemory
                }
                _ => DriverError::Unsupported,
            })
            .map(Vec::into_boxed_slice)
    }

    /// Retrieves a Vulkan private-data name associated with `handle`.
    ///
    /// Returns `None` when metadata is not available or when the `VK_EXT_private_data` extension is
    /// not available.
    pub(crate) fn private_data_object_name<T>(
        this: &Self,
        object_type: vk::ObjectType,
        object_handle: T,
    ) -> Option<String>
    where
        T: vk::Handle + Copy,
    {
        this.inner.private_data_slot?;

        if object_handle.is_null() {
            return None;
        }

        let object_key = (object_type, object_handle.as_raw());
        Self::with_private_data_metadata(this, |metadata| {
            let metadata_id = metadata.object_metadata_ids.get(&object_key)?;

            metadata.names.get(metadata_id).cloned()
        })
    }

    /// Submits command buffers to a queue, optionally signaling a fence.
    ///
    /// See [`vkQueueSubmit`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkQueueSubmit.html).
    pub fn queue_submit(
        this: &Self,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo],
        fence: vk::Fence,
    ) -> Result<(), DriverError> {
        unsafe {
            this.queue_submit(queue, submits, fence).map_err(|err| {
                warn!("unable to queue submits: {err}");

                match err {
                    vk::Result::ERROR_DEVICE_LOST => DriverError::InvalidData,
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    /// Submits command buffers to a queue using the `VK_KHR_synchronization2` extension or the
    /// Vulkan 1.3 core `vkQueueSubmit2` path.
    ///
    /// See [`vkQueueSubmit2`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkQueueSubmit2.html)
    /// and [`VK_KHR_synchronization2`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_synchronization2.html).
    pub fn queue_submit2(
        this: &Self,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo2],
        fence: vk::Fence,
    ) -> Result<(), DriverError> {
        #[cfg(feature = "checked")]
        assert!(this.physical.vk_khr_synchronization2);

        unsafe {
            if this.physical.api_version >= ApiVersion::Vulkan13 {
                // Support derived from Vulkan v1.3 implementation
                this.queue_submit2(queue, submits, fence)
            } else {
                let khr_synchronization2 = Device::expect_vk_khr_synchronization2(this);

                // Support derived from Vulkan v1.2 implementation + extension
                khr_synchronization2.queue_submit2(queue, submits, fence)
            }
            .map_err(|err| {
                warn!("unable to queue submit2 submissions: {err}");

                match err {
                    vk::Result::ERROR_DEVICE_LOST => DriverError::InvalidData,
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    /// Waits for queue idle.
    pub fn queue_wait_idle(this: &Self, queue: vk::Queue) -> Result<(), DriverError> {
        unsafe {
            this.queue_wait_idle(queue).map_err(|err| {
                warn!("unable to wait for queue idle: {err}");

                match err {
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                    vk::Result::ERROR_DEVICE_LOST | vk::Result::ERROR_VALIDATION_FAILED_EXT => {
                        DriverError::InvalidData
                    }
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    #[profiling::function]
    fn release_background_fence_cleanup(this: &Self) {
        let state = this.inner.fence_cleanup.lock();

        #[cfg(not(feature = "parking_lot"))]
        let mut state = state.unwrap_or_else(std::sync::PoisonError::into_inner);

        #[cfg(feature = "parking_lot")]
        let mut state = state;

        debug_assert!(state.guard_count > 0);
        state.guard_count -= 1;

        if state.guard_count != 0 {
            return;
        }

        this.inner
            .fence_cleanup_enabled
            .store(false, Ordering::Release);

        let mut worker = state.worker.take();
        drop(state);

        if panicking() {
            if let Some(worker) = worker.as_mut() {
                worker.close_and_detach();
            }

            return;
        }

        drop(worker);
    }

    /// Resets one or more fences to the unsignaled state.
    ///
    /// See [`vkResetFences`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkResetFences.html).
    pub fn reset_fences(this: &Self, fences: &[vk::Fence]) -> Result<(), DriverError> {
        unsafe {
            this.reset_fences(fences).map_err(|err| {
                warn!("unable to reset fences: {err}");

                match err {
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => DriverError::OutOfMemory,
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    /// Assigns a Vulkan debug-utils name to `handle` when debug labeling is enabled.
    ///
    /// Returns without doing any work if debug mode is `false`.
    pub fn set_debug_utils_object_name<T>(
        this: &Self,
        object_handle: T,
        object_name: impl AsRef<str>,
    ) -> Result<(), DriverError>
    where
        T: vk::Handle + Copy,
    {
        if !this.physical.instance.info.debug {
            return Ok(());
        }

        if object_handle.is_null() {
            warn!("invalid object handle");

            return Err(DriverError::InvalidData);
        }

        let Ok(object_name) = CString::new(object_name.as_ref()) else {
            warn!("invalid object name");

            return Err(DriverError::InvalidData);
        };

        let ext = Self::try_vk_ext_debug_utils(this)?;

        unsafe {
            match ext.set_debug_utils_object_name(
                &vk::DebugUtilsObjectNameInfoEXT::default()
                    .object_handle(object_handle)
                    .object_name(object_name.as_c_str()),
            ) {
                Err(
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                ) => Err(DriverError::OutOfMemory),
                Err(vk::Result::ERROR_VALIDATION_FAILED_EXT) => Err(DriverError::InvalidData),
                Err(err) => {
                    warn!("unable to set debug utils object name: {err}");

                    Err(DriverError::Unsupported)
                }
                Ok(_) => Ok(()),
            }
        }
    }

    /// Stores a Vulkan name in private-data metadata.
    ///
    /// Returns without doing any work when `VK_EXT_private_data` is not available.
    pub(crate) fn set_private_data_object_name<T>(
        this: &Self,
        object_type: vk::ObjectType,
        object_handle: T,
        object_name: impl AsRef<str>,
    ) -> Result<(), DriverError>
    where
        T: vk::Handle + Copy,
    {
        if this.inner.private_data_slot.is_none() {
            return Ok(());
        }

        if object_handle.is_null() {
            warn!("invalid object handle");

            return Err(DriverError::InvalidData);
        }

        let object_key = (object_type, object_handle.as_raw());
        let metadata_id = this
            .inner
            .private_data_name_id
            .fetch_add(1, Ordering::Relaxed)
            + 1;

        let (previous_metadata_id, previous_name) =
            Self::with_private_data_metadata(this, |metadata| {
                let previous_metadata_id =
                    metadata.object_metadata_ids.insert(object_key, metadata_id);
                let previous_name = previous_metadata_id.and_then(|id| metadata.names.remove(&id));

                metadata
                    .names
                    .insert(metadata_id, object_name.as_ref().to_owned());

                (previous_metadata_id, previous_name)
            });

        let ext = Self::try_vk_ext_private_data(this)?;
        let private_data_slot = this
            .inner
            .private_data_slot
            .expect("missing private data slot");

        if let Err(err) =
            unsafe { ext.set_private_data(object_handle, private_data_slot, metadata_id) }
        {
            Self::with_private_data_metadata(this, |metadata| {
                let _ = metadata.names.remove(&metadata_id);
                match previous_metadata_id {
                    Some(id) => {
                        metadata.object_metadata_ids.insert(object_key, id);
                        if let Some(name) = previous_name {
                            metadata.names.insert(id, name);
                        }
                    }
                    None => {
                        metadata.object_metadata_ids.remove(&object_key);
                    }
                }
            });

            warn!("unable to set private data object name: {err}");

            return Err(match err {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                    DriverError::OutOfMemory
                }
                _ => DriverError::Unsupported,
            });
        }

        Ok(())
    }

    #[profiling::function]
    pub(crate) fn try_enqueue_fence_cleanup(
        this: &Self,
        payloads: FencePayloads,
    ) -> Result<(), FencePayloads> {
        if !Self::background_fence_cleanup_enabled(this) {
            return Err(payloads);
        }

        match Self::fence_cleanup_worker_handle(this) {
            Some(worker) => worker.try_enqueue(payloads),
            None => Err(payloads),
        }
    }

    /// Loads an existing `ash` Vulkan device that may have been created by other means.
    ///
    /// The wrapper takes ownership on success. On error, the caller still owns the device.
    ///
    /// # Safety
    ///
    /// `device` must have been created from `physical_device` and must have all queues,
    /// extensions, and features expected by `vk-graph`. The device must not be destroyed outside
    /// this wrapper while any cloned [`Device`] or resources created from it remain alive.
    #[profiling::function]
    pub unsafe fn try_from_ash(
        device: ash::Device,
        physical_device: PhysicalDevice,
    ) -> Result<Self, DriverError> {
        let debug = physical_device.instance.info.debug;

        if debug && !Instance::supports_debug_utils(&physical_device.instance) {
            error!("unsupported VK_EXT_debug_utils");

            return Err(DriverError::Unsupported);
        }

        if debug && !physical_device.vk_ext_private_data {
            error!("unsupported VK_EXT_private_data");

            return Err(DriverError::Unsupported);
        }

        let mut debug_settings = AllocatorDebugSettings::default();
        debug_settings.log_leaks_on_shutdown = debug;
        debug_settings.log_memory_information = debug;
        debug_settings.log_allocations = debug;

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: (*physical_device.instance).clone(),
            device: device.clone(),
            physical_device: physical_device.handle,
            debug_settings,
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        })
        .map_err(|err| {
            warn!("unable to create allocator: {err}");

            DriverError::Unsupported
        })?;

        let mut queues = Vec::with_capacity(physical_device.queue_families.len());

        for (queue_family_index, properties) in physical_device.queue_families.iter().enumerate() {
            let mut queue_family = Vec::with_capacity(properties.queue_count as _);

            for queue_index in 0..properties.queue_count {
                queue_family.push(Mutex::new(unsafe {
                    device.get_device_queue(queue_family_index as _, queue_index)
                }));
            }

            queues.push(queue_family.into_boxed_slice());
        }

        let vk_ext_debug_utils = Some(ext::debug_utils::Device::load(
            &physical_device.instance,
            &device,
        ));
        let vk_ext_private_data = physical_device
            .vk_ext_private_data
            .then(|| ext::private_data::Device::load(&physical_device.instance, &device));
        let vk_ext_private_data_slot = vk_ext_private_data
            .as_ref()
            .map(|vk_ext_private_data| unsafe {
                vk_ext_private_data
                    .create_private_data_slot(
                        &vk::PrivateDataSlotCreateInfoEXT::default()
                            .flags(vk::PrivateDataSlotCreateFlagsEXT::empty()),
                        None,
                    )
                    .map_err(|err| {
                        warn!("unable to create private data slot: {err}");

                        DriverError::Unsupported
                    })
            })
            .transpose()?;
        let vk_ext_opacity_micromap = physical_device
            .vk_ext_opacity_micromap
            .as_ref()
            .is_some_and(|ext| ext.features.micromap)
            .then(|| ext::opacity_micromap::Device::load(&physical_device.instance, &device));
        let vk_khr_present_wait = physical_device
            .vk_khr_present_wait
            .is_some()
            .then(|| khr::present_wait::Device::load(&physical_device.instance, &device));
        let vk_khr_present_wait2 = physical_device
            .vk_khr_present_wait2
            .then(|| wsi::load_present_wait2(&physical_device.instance, &device))
            .flatten();
        let vk_ext_present_timing = physical_device
            .vk_ext_present_timing
            .then(|| wsi::TimingFunctions::load(&physical_device.instance, &device))
            .flatten();
        let vk_nv_low_latency2 = physical_device
            .vk_nv_low_latency2
            .then(|| nv::low_latency2::Device::load(&physical_device.instance, &device));
        let vk_nv_cluster_acceleration_structure = physical_device
            .vk_nv_cluster_acceleration_structure
            .and_then(|_| {
                let instance = &physical_device.instance;
                let has_commands = unsafe {
                    instance
                        .get_device_proc_addr(
                            device.handle(),
                            c"vkGetClusterAccelerationStructureBuildSizesNV".as_ptr(),
                        )
                        .is_some()
                        && instance
                            .get_device_proc_addr(
                                device.handle(),
                                c"vkCmdBuildClusterAccelerationStructureIndirectNV".as_ptr(),
                            )
                            .is_some()
                };
                has_commands
                    .then(|| nv::cluster_acceleration_structure::Device::load(instance, &device))
            });
        let vk_khr_surface = physical_device.vk_khr_swapchain.then(|| {
            let entry = Instance::entry(&physical_device.instance);
            khr::surface::Instance::load(entry, &physical_device.instance)
        });
        let vk_khr_swapchain = physical_device
            .vk_khr_swapchain
            .then(|| khr::swapchain::Device::load(&physical_device.instance, &device));
        let vk_khr_acceleration_structure = physical_device
            .vk_khr_acceleration_structure
            .is_some()
            .then(|| khr::acceleration_structure::Device::load(&physical_device.instance, &device));
        let vk_khr_ray_tracing_pipeline = physical_device
            .vk_khr_ray_tracing_pipeline
            .as_ref()
            .is_some_and(|ext| ext.features.ray_tracing_pipeline)
            .then(|| khr::ray_tracing_pipeline::Device::load(&physical_device.instance, &device));
        let vk_khr_synchronization2 = (physical_device.vk_khr_synchronization2
            && physical_device.api_version < ApiVersion::Vulkan13)
            .then(|| khr::synchronization2::Device::load(&physical_device.instance, &device));

        let pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .map_err(|err| {
                    if let (Some(private_data), Some(slot)) =
                        (&vk_ext_private_data, vk_ext_private_data_slot)
                    {
                        unsafe { private_data.destroy_private_data_slot(slot, None) };
                    }

                    warn!("unable to create pipeline cache: {err}");

                    DriverError::Unsupported
                })?;

        Ok(Self {
            read_only: ReadOnlyDevice {
                inner: Arc::new(DeviceInner {
                    #[cfg(test)]
                    disposal: DisposalTracker::default(),
                    allocator: ManuallyDrop::new(Mutex::new(allocator)),
                    device,
                    pipeline_cache,
                    queues: queues.into_boxed_slice(),
                    fence_cleanup: Mutex::new(BackgroundFenceCleanupState::default()),
                    fence_cleanup_enabled: AtomicBool::new(false),
                    vk_ext_debug_utils,
                    vk_ext_opacity_micromap,
                    vk_ext_present_timing,
                    vk_ext_private_data,
                    vk_khr_acceleration_structure,
                    vk_khr_present_wait,
                    vk_khr_present_wait2,
                    vk_khr_ray_tracing_pipeline,
                    vk_khr_surface,
                    vk_khr_swapchain,
                    vk_khr_synchronization2,
                    vk_nv_cluster_acceleration_structure,
                    vk_nv_low_latency2,
                    private_data_slot: vk_ext_private_data_slot,
                    private_data_name_id: AtomicU64::new(0),
                    private_data_metadata: Mutex::new(Default::default()),
                    #[cfg(debug_assertions)]
                    slow_fence_warning_ns: AtomicU64::new(DEFAULT_SLOW_FENCE_WARNING_NS),
                }),
                physical: Box::new(physical_device),
            },
        })
    }

    pub(crate) fn presentation_timing(this: &Self) -> Option<&wsi::TimingFunctions> {
        this.inner.vk_ext_present_timing.as_ref()
    }

    pub(crate) fn present_wait2(this: &Self) -> Option<vk::PFN_vkWaitForPresent2KHR> {
        this.inner.vk_khr_present_wait2
    }

    pub(crate) fn cluster_acceleration_structure_extension(
        &self,
    ) -> Option<&nv::cluster_acceleration_structure::Device> {
        self.inner.vk_nv_cluster_acceleration_structure.as_ref()
    }

    pub(crate) fn low_latency(this: &Self) -> Option<&nv::low_latency2::Device> {
        this.inner.vk_nv_low_latency2.as_ref()
    }

    pub(crate) fn try_clear_private_data_object_name<T>(
        this: &Self,
        object_type: vk::ObjectType,
        object_handle: T,
    ) where
        T: vk::Handle + Copy,
    {
        let _ = Self::clear_private_data_object_name(this, object_type, object_handle);
    }

    /// Assigns a Vulkan debug-utils name to `handle` when debug labeling is enabled.
    ///
    /// Returns without doing any work if debug mode is `false`.
    pub fn try_set_debug_utils_object_name<T>(
        this: &Self,
        object_handle: T,
        object_name: impl AsRef<str>,
    ) where
        T: vk::Handle + Copy,
    {
        let _ = Self::set_debug_utils_object_name(this, object_handle, object_name);
    }

    /// Stores a Vulkan name in private-data metadata.
    ///
    /// Returns without doing any work when `VK_EXT_private_data` is not available.
    pub(crate) fn try_set_private_data_object_name<T>(
        this: &Self,
        object_type: vk::ObjectType,
        object_handle: T,
        object_name: impl AsRef<str>,
    ) where
        T: vk::Handle + Copy,
    {
        let _ = Self::set_private_data_object_name(this, object_type, object_handle, object_name);
    }

    fn try_vk_ext_debug_utils(this: &Self) -> Result<&ext::debug_utils::Device, DriverError> {
        this.inner
            .vk_ext_debug_utils
            .as_ref()
            .ok_or(DriverError::Unsupported)
    }

    fn try_vk_ext_private_data(this: &Self) -> Result<&ext::private_data::Device, DriverError> {
        this.inner
            .vk_ext_private_data
            .as_ref()
            .ok_or(DriverError::Unsupported)
    }

    /// Waits for a single fence to signal.
    #[profiling::function]
    pub(crate) fn wait_for_fence(this: &Self, fence: &vk::Fence) -> Result<(), DriverError> {
        Device::wait_for_fences(this, slice::from_ref(fence))
    }

    /// Waits for all fences in `fences` to signal.
    ///
    /// This first performs a short poll so uncontended waits return quickly, then falls back to an
    /// indefinite wait while logging unusually slow completions.
    #[profiling::function]
    pub(crate) fn wait_for_fences(this: &Self, fences: &[vk::Fence]) -> Result<(), DriverError> {
        unsafe {
            match this.wait_for_fences(fences, true, 100) {
                Ok(_) => return Ok(()),
                Err(err) if err == vk::Result::ERROR_DEVICE_LOST => {
                    error!("invalid device state: lost");

                    return Err(DriverError::InvalidData);
                }
                Err(err) if err == vk::Result::TIMEOUT => {
                    trace!("waiting...");
                }
                Err(err) => {
                    warn!("unable to wait for fences during polling phase: {err}");

                    return Err(DriverError::OutOfMemory);
                }
            }

            #[cfg(debug_assertions)]
            let started = Instant::now();

            match this.wait_for_fences(fences, true, u64::MAX) {
                Ok(_) => (),
                Err(err) if err == vk::Result::ERROR_DEVICE_LOST => {
                    error!("invalid device state: lost");

                    return Err(DriverError::InvalidData);
                }
                Err(err) => {
                    warn!("unable to wait for fences to completion: {err}");

                    return Err(DriverError::OutOfMemory);
                }
            }

            #[cfg(debug_assertions)]
            {
                let elapsed = started.elapsed();
                if elapsed.as_nanos()
                    > u128::from(this.inner.slow_fence_warning_ns.load(Ordering::Relaxed))
                {
                    warn!("slow fence wait: {} ms", elapsed.as_millis());
                }
            }
        }

        Ok(())
    }

    /// Waits for device idle.
    ///
    /// Serializes the wait with host access to every device queue. Do not call this from a
    /// [`Self::with_queue`] callback, which already holds one of these locks.
    pub fn wait_idle(this: &Self) -> Result<(), DriverError> {
        // vkDeviceWaitIdle requires external synchronization for every queue. Acquire the
        // same locks as submissions, in stable family/index order, for the whole Vulkan call.
        let _queue_guards = this
            .inner
            .queues
            .iter()
            .flatten()
            .map(|queue| {
                #[cfg(not(feature = "parking_lot"))]
                let guard = queue.lock().expect("poisoned queue lock");

                #[cfg(feature = "parking_lot")]
                let guard = queue.lock();

                guard
            })
            .collect::<Box<_>>();

        unsafe {
            this.device_wait_idle().map_err(|err| {
                warn!("unable to wait for device idle: {err}");

                match err {
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                    vk::Result::ERROR_DEVICE_LOST | vk::Result::ERROR_VALIDATION_FAILED_EXT => {
                        DriverError::InvalidData
                    }
                    _ => DriverError::Unsupported,
                }
            })
        }
    }

    /// Provides mutable access to the device allocator under its internal lock.
    pub(crate) fn with_allocator<R>(this: &Self, f: impl FnOnce(&mut Allocator) -> R) -> R {
        let allocator = this.inner.allocator.lock();

        #[cfg(not(feature = "parking_lot"))]
        let allocator = allocator.expect("poisoned allocator lock");

        let mut allocator = allocator;

        f(&mut allocator)
    }

    fn with_object_metadata_ids<R>(
        this: &Self,
        f: impl FnOnce(&mut HashMap<(vk::ObjectType, u64), u64>) -> R,
    ) -> R {
        Self::with_private_data_metadata(this, |metadata| f(&mut metadata.object_metadata_ids))
    }

    fn with_private_data_metadata<R>(
        this: &Self,
        f: impl FnOnce(&mut PrivateDataMetadata) -> R,
    ) -> R {
        let metadata = this.inner.private_data_metadata.lock();

        #[cfg(not(feature = "parking_lot"))]
        let metadata = metadata.expect("poisoned private data metadata");

        let mut metadata = metadata;

        f(&mut metadata)
    }

    /// Provides locked access to a device queue.
    ///
    /// Acquires the mutex for the queue at the given family and index, calls `f` with the
    /// [`vk::Queue`], and releases the mutex after `f` returns.
    ///
    /// # Panics
    ///
    /// Panics if `queue_family_index` or `queue_index` is out of range for this device.
    pub fn with_queue<R>(
        this: &Self,
        queue_family_index: u32,
        queue_index: u32,
        f: impl FnOnce(vk::Queue) -> R,
    ) -> R {
        let queue_family = this
            .inner
            .queues
            .get(queue_family_index as usize)
            .expect("invalid queue family index");
        let queue = queue_family
            .get(queue_index as usize)
            .expect("invalid queue index");
        #[cfg(not(feature = "parking_lot"))]
        let guard = queue.lock().expect("poisoned queue lock");

        #[cfg(feature = "parking_lot")]
        let guard = queue.lock();

        f(*guard)
    }
}

impl Debug for Device {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(stringify!(Device))
            .field("handle", &self.inner.device.handle())
            .field("physical", &self.physical)
            .finish_non_exhaustive()
    }
}

#[cfg(doc)]
impl Deref for Device {
    type Target = ash::Device;

    fn deref(&self) -> &Self::Target {
        unreachable!()
    }
}

impl Eq for Device {}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Information used to create a [`Device`] instance.
#[derive(Builder, Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
#[builder(
    build_fn(private, name = "fallible_build"),
    derive(Clone, Copy, Debug),
    pattern = "owned"
)]
pub struct DeviceInfo {
    /// Enables the Vulkan validation layers.
    ///
    /// This requires a Vulkan SDK installation. Errors are recorded in the instance's
    /// [`ValidationReport`](super::instance::ValidationReport), independently of logging. See
    /// the LunarG [Vulkan Validation Layers] documentation for setup and behavior details.
    ///
    /// When `stderr` is attached to an interactive terminal, validation errors will park the
    /// callback thread for debugger attach.
    ///
    /// _NOTE:_ Consider turning OFF debug if you discover an unknown issue. Often the validation
    /// layers will report an error before other layers can provide additional context such as the
    /// API dump info or other messages. You might find the "actual" issue is detailed in those
    /// subsequent details.
    ///
    /// ## Platform-specific
    ///
    /// **macOS:** Has no effect unless the `loaded` feature is enabled.
    ///
    /// [Vulkan Validation Layers]: https://vulkan.lunarg.com/doc/sdk/latest/windows/validation_layers.html
    #[builder(default)]
    pub debug: bool,

    /// Index of the [`PhysicalDevice`] from the available devices. See
    /// [`Instance::physical_devices`].
    #[builder(default)]
    pub physical_device_index: usize,
}

impl DeviceInfo {
    /// Creates a default `DeviceInfoBuilder`.
    pub fn builder() -> DeviceInfoBuilder {
        Default::default()
    }

    /// Converts a `DeviceInfo` into a `DeviceInfoBuilder`.
    pub fn into_builder(self) -> DeviceInfoBuilder {
        DeviceInfoBuilder {
            debug: Some(self.debug),
            physical_device_index: Some(self.physical_device_index),
        }
    }
}

impl From<DeviceInfoBuilder> for DeviceInfo {
    fn from(info: DeviceInfoBuilder) -> Self {
        info.build()
    }
}

impl DeviceInfoBuilder {
    /// Builds a new `DeviceInfo`.
    #[inline(always)]
    pub fn build(self) -> DeviceInfo {
        self.fallible_build().expect("invalid device info")
    }
}

struct DeviceInner {
    #[cfg(test)]
    disposal: DisposalTracker,
    allocator: ManuallyDrop<Mutex<Allocator>>,
    device: ash::Device,
    pipeline_cache: vk::PipelineCache,
    queues: Box<[Box<[Mutex<vk::Queue>]>]>,
    fence_cleanup: Mutex<BackgroundFenceCleanupState>,
    fence_cleanup_enabled: AtomicBool,
    vk_ext_debug_utils: Option<ext::debug_utils::Device>,
    vk_ext_opacity_micromap: Option<ext::opacity_micromap::Device>,
    vk_ext_present_timing: Option<wsi::TimingFunctions>,
    vk_ext_private_data: Option<ext::private_data::Device>,
    vk_khr_acceleration_structure: Option<khr::acceleration_structure::Device>,
    vk_khr_present_wait: Option<khr::present_wait::Device>,
    vk_khr_present_wait2: Option<vk::PFN_vkWaitForPresent2KHR>,
    vk_khr_ray_tracing_pipeline: Option<khr::ray_tracing_pipeline::Device>,
    vk_khr_surface: Option<khr::surface::Instance>,
    vk_khr_swapchain: Option<khr::swapchain::Device>,
    vk_khr_synchronization2: Option<khr::synchronization2::Device>,
    vk_nv_cluster_acceleration_structure: Option<nv::cluster_acceleration_structure::Device>,
    vk_nv_low_latency2: Option<nv::low_latency2::Device>,
    private_data_slot: Option<vk::PrivateDataSlot>,
    private_data_name_id: AtomicU64,
    private_data_metadata: Mutex<PrivateDataMetadata>,
    #[cfg(debug_assertions)]
    slow_fence_warning_ns: AtomicU64,
}

impl Drop for DeviceInner {
    #[profiling::function]
    fn drop(&mut self) {
        #[cfg(feature = "parking_lot")]
        let fence_cleanup = self.fence_cleanup.get_mut();

        #[cfg(not(feature = "parking_lot"))]
        let fence_cleanup = self
            .fence_cleanup
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        debug_assert_eq!(fence_cleanup.guard_count, 0);
        let mut cleanup_worker = fence_cleanup.worker.take();

        if panicking() {
            if let Some(cleanup_worker) = cleanup_worker.as_mut() {
                cleanup_worker.close_and_detach();
            }

            // When panicking we don't want the GPU allocator to complain about leaks
            unsafe {
                forget(ManuallyDrop::take(&mut self.allocator));
            }

            return;
        }

        if let Some(cleanup_worker) = cleanup_worker.as_mut() {
            cleanup_worker.close_and_join();
        }

        // trace!("drop");

        if let Err(err) = unsafe { self.device.device_wait_idle() } {
            warn!("device_wait_idle() failed: {err}");
        }

        unsafe {
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);

            if let (Some(vk_ext_private_data), Some(private_data_slot)) = (
                self.vk_ext_private_data.as_ref(),
                self.private_data_slot.take(),
            ) {
                vk_ext_private_data.destroy_private_data_slot(private_data_slot, None);
            }

            ManuallyDrop::drop(&mut self.allocator);
        }

        unsafe {
            self.device.destroy_device(None);
        }
        #[cfg(test)]
        self.disposal.complete();
    }
}

struct DropWorker<T: Send + 'static> {
    queue_tx: Option<SyncSender<DropWorkerMessage<T>>>,
    join_handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> DropWorker<T> {
    #[cfg(test)]
    #[profiling::function]
    fn spawn_dropping(name: &str) -> std::io::Result<Self> {
        Self::spawn_with(name, |value| {
            drop(value);

            true
        })
    }

    fn spawn_with(name: &str, drop_value: fn(T) -> bool) -> std::io::Result<Self> {
        let (queue_tx, queue_rx) = mpsc::sync_channel(DROP_WORKER_QUEUE_CAPACITY);
        let join_handle = thread::Builder::new()
            .name(name.into())
            .spawn(move || run_drop_worker(queue_rx, drop_value))?;

        Ok(Self {
            queue_tx: Some(queue_tx),
            join_handle: Some(join_handle),
        })
    }

    fn close_and_detach(&mut self) {
        self.queue_tx.take();
        self.join_handle.take();
    }

    #[profiling::function]
    fn close_and_join(&mut self) {
        self.queue_tx.take();

        let Some(join_handle) = self.join_handle.take() else {
            return;
        };

        if join_handle.thread().id() == thread::current().id() {
            return;
        }

        if join_handle.join().is_err() {
            error!("fence cleanup worker panicked");
        }
    }

    fn handle(&self) -> Option<DropWorkerHandle<T>> {
        Some(DropWorkerHandle {
            queue_tx: self.queue_tx.as_ref()?.clone(),
            worker_id: self.join_handle.as_ref()?.thread().id(),
        })
    }
}

impl<T: Send + 'static> Drop for DropWorker<T> {
    fn drop(&mut self) {
        self.close_and_detach();
    }
}

struct DropWorkerHandle<T> {
    queue_tx: SyncSender<DropWorkerMessage<T>>,
    worker_id: ThreadId,
}

impl<T: Send + 'static> DropWorkerHandle<T> {
    #[profiling::function]
    fn try_enqueue(&self, value: T) -> Result<(), T> {
        self.queue_tx
            .try_send(DropWorkerMessage::Drop(value))
            .map_err(|err| match err {
                TrySendError::Full(DropWorkerMessage::Drop(value))
                | TrySendError::Disconnected(DropWorkerMessage::Drop(value)) => value,
                TrySendError::Full(DropWorkerMessage::Barrier(_))
                | TrySendError::Disconnected(DropWorkerMessage::Barrier(_)) => unreachable!(),
            })
    }

    #[profiling::function]
    fn wait_for_pending_drops(&self) -> Result<(), ()> {
        if self.worker_id == thread::current().id() {
            warn!("unable to wait for pending drops from their worker");

            return Err(());
        }

        let (reply_tx, reply_rx) = mpsc::sync_channel(0);

        self.queue_tx
            .send(DropWorkerMessage::Barrier(reply_tx))
            .map_err(|_| ())?;

        reply_rx.recv().map_err(|_| ())?.then_some(()).ok_or(())
    }
}

impl<T> Clone for DropWorkerHandle<T> {
    fn clone(&self) -> Self {
        Self {
            queue_tx: self.queue_tx.clone(),
            worker_id: self.worker_id,
        }
    }
}

enum DropWorkerMessage<T> {
    Drop(T),
    Barrier(SyncSender<bool>),
}

#[derive(Default)]
struct PrivateDataMetadata {
    object_metadata_ids: HashMap<(vk::ObjectType, u64), u64>,
    names: HashMap<u64, String>,
}

#[doc(hidden)]
impl Clone for ReadOnlyDevice {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            physical: self.physical.clone(),
        }
    }
}

#[doc(hidden)]
impl Deref for ReadOnlyDevice {
    type Target = ash::Device;

    fn deref(&self) -> &Self::Target {
        &self.inner.device
    }
}

#[cfg(test)]
mod test {
    use {
        super::*,
        crate::{driver::fence::Fence, test_support::TestDevice},
    };

    type Info = DeviceInfo;
    type Builder = DeviceInfoBuilder;

    #[test]
    pub fn device_info() {
        Info::default().into_builder().build();
    }

    #[test]
    pub fn device_info_builder() {
        Builder::default().build();
    }

    #[test]
    #[ignore = "requires Vulkan device"]
    fn wait_idle_waits_for_queue_host_access() -> Result<(), DriverError> {
        use std::{sync::mpsc::channel, time::Duration};

        let device = TestDevice::new()?;
        for (family, queues) in device.inner.queues.iter().enumerate() {
            for index in 0..queues.len() {
                let (waiter, finished, early_result) =
                    Device::with_queue(&device, family as u32, index as u32, |_| {
                        let worker_device = device.clone();
                        let (started_tx, started_rx) = channel();
                        let (finished_tx, finished_rx) = channel();
                        let waiter = thread::spawn(move || {
                            started_tx.send(()).unwrap();
                            let result = Device::wait_idle(&worker_device);
                            finished_tx.send(result).unwrap();
                        });
                        started_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                        let early_result = finished_rx.recv_timeout(Duration::from_millis(100));
                        (waiter, finished_rx, early_result)
                    });
                let completed_early = early_result.is_ok();
                let result = early_result
                    .unwrap_or_else(|_| finished.recv_timeout(Duration::from_secs(10)).unwrap());
                waiter.join().unwrap();
                result?;
                assert!(
                    !completed_early,
                    "device idle overlapped queue host access for queue {family}:{index}"
                );
            }
        }
        Ok(())
    }

    #[derive(Debug)]
    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    #[ignore = "requires Vulkan device"]
    fn background_cleanup_waits_for_signaled_fence_payloads() -> Result<(), DriverError> {
        let device = TestDevice::new()?;
        let first_cleanup_guard = Device::enable_background_fence_cleanup(&device)?;
        let cleanup_guard = Device::enable_background_fence_cleanup(&device)?;
        drop(first_cleanup_guard);
        let dropped = Arc::new(AtomicBool::new(false));
        let fence = Fence::create(&device, true)?;
        fence.drop_when_signaled(DropFlag(Arc::clone(&dropped)));

        assert!(fence.status()?);
        cleanup_guard.wait_for_pending_cleanup()?;
        assert!(dropped.load(Ordering::Acquire));

        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan device"]
    fn vulkan_disposal_checks_require_background_cleanup_completion() -> Result<(), DriverError> {
        use {
            crate::test_support::DeviceChecks,
            std::{
                sync::mpsc::{Receiver, Sender, channel},
                time::Duration,
            },
        };

        #[derive(Debug)]
        struct DelayedOwner {
            device: Option<Device>,
            started: Sender<()>,
            release: Receiver<()>,
            done: Sender<()>,
        }
        impl Drop for DelayedOwner {
            fn drop(&mut self) {
                self.started.send(()).unwrap();
                self.release.recv().unwrap();
                drop(self.device.take());
                self.done.send(()).unwrap();
            }
        }

        for drain_first in [false, true] {
            let device = TestDevice::with_checks(DeviceChecks {
                validation: false,
                disposal: true,
            })?;
            let device_report = Device::disposal_report(&device);
            let instance_report = Instance::disposal_report(&device.physical.instance).unwrap();
            let cleanup = Device::enable_background_fence_cleanup(&device)?;
            let fence = Fence::create(&device, true)?;
            let (started_tx, started_rx) = channel();
            let (release_tx, release_rx) = channel();
            let (done_tx, done_rx) = channel();
            fence.drop_when_signaled(DelayedOwner {
                device: Some(device.clone()),
                started: started_tx,
                release: release_rx,
                done: done_tx,
            });
            assert!(fence.status()?);
            started_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            drop(fence);
            if drain_first {
                release_tx.send(()).unwrap();
                cleanup.wait_for_pending_cleanup()?;
            }
            drop(cleanup);
            let result = catch_unwind(AssertUnwindSafe(|| device.finish()));
            if !drain_first {
                // Always unblock the detached worker before asserting the result.
                release_tx.send(()).unwrap();
            }
            done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(result.is_err(), !drain_first);
            assert!(device_report.is_disposed());
            assert!(instance_report.is_disposed());
        }
        Ok(())
    }

    mod drop_worker {
        use {
            super::super::{
                DROP_WORKER_QUEUE_CAPACITY, DropWorker, DropWorkerHandle, DropWorkerMessage,
            },
            std::{
                sync::mpsc::{self, Receiver, Sender, channel},
                thread::{self, ThreadId},
                time::Duration,
            },
        };

        enum BlockingDropProbe {
            Block {
                started: Sender<()>,
                release: Receiver<()>,
            },
            Immediate,
        }

        impl Drop for BlockingDropProbe {
            fn drop(&mut self) {
                if let Self::Block { started, release } = self {
                    started.send(()).unwrap();
                    release.recv().unwrap();
                }
            }
        }

        struct DropProbe {
            notification_tx: Option<Sender<ThreadId>>,
            should_panic: bool,
        }

        impl Drop for DropProbe {
            fn drop(&mut self) {
                if self.should_panic {
                    panic!("expected test panic");
                }

                self.notification_tx
                    .as_ref()
                    .unwrap()
                    .send(thread::current().id())
                    .unwrap();
            }
        }

        struct DropThreadNotifier(Sender<ThreadId>);

        impl Drop for DropThreadNotifier {
            fn drop(&mut self) {
                self.0.send(thread::current().id()).unwrap();
            }
        }

        struct WaitDuringDrop {
            handle: DropWorkerHandle<Self>,
            result_tx: Sender<bool>,
        }

        impl Drop for WaitDuringDrop {
            fn drop(&mut self) {
                self.result_tx
                    .send(self.handle.wait_for_pending_drops().is_err())
                    .unwrap();
            }
        }

        #[test]
        fn wait_for_pending_drops_waits_for_worker() {
            let caller_thread = thread::current().id();
            let (notification_tx, notification_rx) = channel();
            let worker = DropWorker::spawn_dropping("vk-graph-drop-test").unwrap();
            let handle = worker.handle().unwrap();

            assert!(
                handle
                    .try_enqueue(DropThreadNotifier(notification_tx))
                    .is_ok()
            );
            assert!(handle.wait_for_pending_drops().is_ok());
            assert_ne!(notification_rx.recv().unwrap(), caller_thread);
        }

        #[test]
        fn joining_worker_drains_cleanup_queue() {
            let (notification_tx, notification_rx) = channel();
            let mut worker = DropWorker::spawn_dropping("vk-graph-drop-drain-test").unwrap();
            let handle = worker.handle().unwrap();

            assert!(
                handle
                    .try_enqueue(DropThreadNotifier(notification_tx))
                    .is_ok()
            );
            drop(handle);
            worker.close_and_join();

            notification_rx.recv().unwrap();
        }

        #[test]
        fn dropping_worker_does_not_wait_for_blocked_payload() {
            let (started_tx, started_rx) = channel();
            let (release_tx, release_rx) = channel();
            let worker: DropWorker<BlockingDropProbe> =
                DropWorker::spawn_dropping("vk-graph-drop-detach-test").unwrap();
            let handle = worker.handle().unwrap();

            assert!(
                handle
                    .try_enqueue(BlockingDropProbe::Block {
                        started: started_tx,
                        release: release_rx,
                    })
                    .is_ok()
            );
            started_rx.recv().unwrap();
            drop(handle);

            let (dropped_tx, dropped_rx) = channel();
            let drop_thread = thread::spawn(move || {
                drop(worker);
                dropped_tx.send(()).unwrap();
            });
            let dropped_without_waiting = dropped_rx.recv_timeout(Duration::from_secs(1)).is_ok();

            release_tx.send(()).unwrap();
            drop_thread.join().unwrap();

            assert!(dropped_without_waiting);
        }

        #[test]
        fn worker_continues_after_payload_drop_panics() {
            let (notification_tx, notification_rx) = channel();
            let worker = DropWorker::spawn_dropping("vk-graph-drop-panic-test").unwrap();
            let handle = worker.handle().unwrap();

            assert!(
                handle
                    .try_enqueue(DropProbe {
                        notification_tx: None,
                        should_panic: true,
                    })
                    .is_ok()
            );
            assert!(
                handle
                    .try_enqueue(DropProbe {
                        notification_tx: Some(notification_tx),
                        should_panic: false,
                    })
                    .is_ok()
            );
            assert!(handle.wait_for_pending_drops().is_err());
            assert!(handle.wait_for_pending_drops().is_ok());

            notification_rx.recv().unwrap();
        }

        #[test]
        fn wait_from_worker_returns_error() {
            let (queue_tx, _queue_rx) = mpsc::sync_channel::<DropWorkerMessage<()>>(1);
            let handle = DropWorkerHandle {
                queue_tx,
                worker_id: thread::current().id(),
            };

            assert!(handle.wait_for_pending_drops().is_err());
        }

        #[test]
        fn reentrant_wait_during_drop_returns_error() {
            let (result_tx, result_rx) = channel();
            let worker: DropWorker<WaitDuringDrop> =
                DropWorker::spawn_dropping("vk-graph-drop-reentrant-test").unwrap();
            let handle = worker.handle().unwrap();

            assert!(
                handle
                    .try_enqueue(WaitDuringDrop {
                        handle: handle.clone(),
                        result_tx,
                    })
                    .is_ok()
            );
            assert!(result_rx.recv_timeout(Duration::from_secs(1)).unwrap());
        }

        #[test]
        fn try_enqueue_returns_payload_when_queue_is_full() {
            let (started_tx, started_rx) = channel();
            let (release_tx, release_rx) = channel();
            let worker: DropWorker<BlockingDropProbe> =
                DropWorker::spawn_dropping("vk-graph-drop-capacity-test").unwrap();
            let handle = worker.handle().unwrap();

            assert!(
                handle
                    .try_enqueue(BlockingDropProbe::Block {
                        started: started_tx,
                        release: release_rx,
                    })
                    .is_ok()
            );
            started_rx.recv().unwrap();

            for _ in 0..DROP_WORKER_QUEUE_CAPACITY {
                assert!(handle.try_enqueue(BlockingDropProbe::Immediate).is_ok());
            }

            assert!(handle.try_enqueue(BlockingDropProbe::Immediate).is_err());

            release_tx.send(()).unwrap();
            assert!(handle.wait_for_pending_drops().is_ok());
        }
    }
}
