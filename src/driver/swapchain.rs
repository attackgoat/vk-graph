//! Native window presentation types.

mod presentation;

use {
    self::presentation::{LowLatency, PresentationTiming},
    super::{
        DriverError, Surface,
        device::Device,
        fence::Fence,
        image::{Image, ImageInfo},
        wsi::{self, raw},
    },
    ash::vk::{self, Handle as _},
    derive_builder::Builder,
    log::{Level, debug, info, log, trace, warn},
    smallvec::SmallVec,
    std::{
        cell::RefCell,
        error::Error,
        fmt::{Display, Formatter},
        iter::FusedIterator,
        ops::{Deref, Index},
        slice,
        sync::atomic::{AtomicU64, Ordering},
        thread::panicking,
        time::{Duration, Instant},
    },
};

/// `VK_PRESENT_MODE_FIFO_LATEST_READY_KHR`.
pub const FIFO_LATEST_READY: vk::PresentModeKHR =
    vk::PresentModeKHR::from_raw(raw::PresentModeKHR::FIFO_LATEST_READY.as_raw());

const SHUTDOWN_PRESENT_TIMEOUT_NS: u64 = 250_000_000;

#[derive(Clone, Copy, Debug)]
enum AcquireImageError {
    OutOfDate,
    Swapchain(SwapchainError),
}

fn map_swapchain_driver_error(err: vk::Result) -> SwapchainError {
    match err {
        vk::Result::ERROR_DEVICE_LOST => SwapchainError::DeviceLost,
        vk::Result::ERROR_SURFACE_LOST_KHR => SwapchainError::SurfaceLost,
        vk::Result::ERROR_OUT_OF_DATE_KHR => SwapchainError::NotReady,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
            DriverError::OutOfMemory.into()
        }
        _ => DriverError::Unsupported.into(),
    }
}

impl From<SwapchainError> for AcquireImageError {
    fn from(err: SwapchainError) -> Self {
        Self::Swapchain(err)
    }
}

/// Effective runtime information for a live [`Swapchain`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct EffectiveSwapchainInfo {
    /// Timeout in nanoseconds used when acquiring the next image.
    pub acquire_timeout: u64,

    /// Active alpha compositing mode used by the presentation engine.
    pub composite_alpha: vk::CompositeAlphaFlagsKHR,

    /// Whether pixels obscured by other windows on the native surface are clipped.
    pub clipped: bool,

    /// The live height of the surface.
    pub height: u32,

    /// The active number of array layers for each swapchain image.
    pub image_array_layers: u32,

    /// The number of images currently owned by the live swapchain.
    pub image_count: u32,

    /// The active sharing mode used for swapchain images.
    pub image_sharing_mode: vk::SharingMode,

    /// Whether NVIDIA low-latency mode was enabled for the live swapchain.
    pub low_latency: bool,

    min_image_count: u32,

    /// The active transform applied to presented images.
    pub pre_transform: vk::SurfaceTransformFlagsKHR,

    /// The active presentation mode.
    pub present_mode: vk::PresentModeKHR,

    /// Timeout in nanoseconds used when presenting an image.
    pub present_timeout: u64,

    /// Whether presentation timing was requested when creating the live swapchain.
    pub present_timing: bool,

    /// The active format and color space of the surface.
    pub surface: vk::SurfaceFormatKHR,

    /// The live width of the surface.
    pub width: u32,
}

impl EffectiveSwapchainInfo {
    /// Creates a default `SwapchainInfoBuilder`.
    pub fn builder() -> SwapchainInfoBuilder {
        Default::default()
    }

    /// Converts the effective information into a `SwapchainInfoBuilder`.
    pub fn into_builder(self) -> SwapchainInfoBuilder {
        self.into_requested_info().into_builder()
    }

    /// Converts this effective runtime info back into requested swapchain info.
    pub fn into_requested_info(self) -> SwapchainInfo {
        SwapchainInfo::from(self)
    }
}

/// Describes one swapchain image to present.
#[derive(Debug)]
pub struct PresentInfo<'a> {
    /// The acquired image to present.
    pub image: SwapchainImage,

    /// The swapchain that acquired `image`.
    pub swapchain: &'a mut Swapchain,

    /// Semaphores to wait on before presentation.
    ///
    /// Vulkan applies the flattened semaphore list to the whole present batch, not just this image.
    pub wait_semaphores: &'a [vk::Semaphore],
}

/// Optional pacing and feedback settings for a single present.
#[derive(Clone, Copy, Debug, Default)]
pub struct PresentOptions {
    /// Desired display time in an absolute, calibrated clock domain.
    pub target_time: Option<Instant>,

    /// Permit the nearest refresh cycle even if it starts before `target_time`.
    pub nearest_refresh_cycle: bool,

    /// Requests asynchronous timing feedback, even when `target_time` is `None`.
    pub collect_timing: bool,

    /// Starts an NVIDIA metering batch of 1 to 8 presents, if supported.
    pub meter_frames: Option<u32>,

    /// Emits low-latency markers for an application-rendered frame.
    pub real_frame: bool,

    /// Emits out-of-band low-latency markers for a generated frame followed by its real frame.
    pub generated_frame: bool,
}

/// Result of one image in a queue presentation batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PresentResult {
    /// The image was queued and the swapchain remained optimal.
    QueuedOptimal,

    /// The image was queued, but the swapchain should be recreated soon.
    QueuedSuboptimal,

    /// The image was not queued for presentation.
    NotQueued(PresentError),
}

impl PresentResult {
    /// Returns `true` if this image was queued for presentation.
    pub fn queued(self) -> bool {
        matches!(self, Self::QueuedOptimal | Self::QueuedSuboptimal)
    }

    /// Returns `true` if this present reported suboptimal state.
    pub fn suboptimal(self) -> bool {
        matches!(self, Self::QueuedSuboptimal)
    }
}

/// Ordered results for a queue presentation batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PresentBatch {
    results: Box<[PresentResult]>,
}

impl PresentBatch {
    fn new(results: Box<[PresentResult]>) -> Self {
        Self { results }
    }

    /// Returns the per-input results in submission order.
    pub fn as_slice(&self) -> &[PresentResult] {
        &self.results
    }

    /// Returns `true` if there are no results.
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Iterates over per-input results in submission order.
    pub fn iter(&self) -> slice::Iter<'_, PresentResult> {
        self.results.iter()
    }

    /// Returns the number of results.
    pub fn len(&self) -> usize {
        self.results.len()
    }
}

impl AsRef<[PresentResult]> for PresentBatch {
    fn as_ref(&self) -> &[PresentResult] {
        self.as_slice()
    }
}

impl Deref for PresentBatch {
    type Target = [PresentResult];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl Index<usize> for PresentBatch {
    type Output = PresentResult;

    fn index(&self, index: usize) -> &Self::Output {
        &self.results[index]
    }
}

impl IntoIterator for PresentBatch {
    type IntoIter = PresentBatchIntoIter;
    type Item = PresentResult;

    fn into_iter(self) -> Self::IntoIter {
        PresentBatchIntoIter {
            inner: self.results.into_vec().into_iter(),
        }
    }
}

impl<'a> IntoIterator for &'a PresentBatch {
    type IntoIter = slice::Iter<'a, PresentResult>;
    type Item = &'a PresentResult;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Error returned by a presentation batch.
#[derive(Clone, Debug)]
pub struct PresentBatchError {
    /// Per-input results in the same order as the submitted [`PresentInfo`] values.
    ///
    /// Entries are `None` when presentation did not run far enough to determine that input's
    /// result.
    pub results: Box<[Option<PresentResult>]>,

    /// The batch-level failure.
    pub source: PresentFailure,
}

impl PresentBatchError {
    fn new(source: PresentFailure, result_count: usize) -> Self {
        Self {
            results: vec![None; result_count].into_boxed_slice(),
            source,
        }
    }
}

impl Display for PresentBatchError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "unable to present batch: {}", self.source)
    }
}

impl Error for PresentBatchError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.source {
            PresentFailure::Driver(err) => Some(err),
            PresentFailure::DeviceLost
            | PresentFailure::FullScreenExclusiveModeLost
            | PresentFailure::OutOfDate
            | PresentFailure::SurfaceLost => None,
        }
    }
}

/// Owning iterator over [`PresentBatch`] results.
#[derive(Clone, Debug)]
pub struct PresentBatchIntoIter {
    inner: std::vec::IntoIter<PresentResult>,
}

impl DoubleEndedIterator for PresentBatchIntoIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back()
    }
}

impl ExactSizeIterator for PresentBatchIntoIter {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl FusedIterator for PresentBatchIntoIter {}

impl Iterator for PresentBatchIntoIter {
    type Item = PresentResult;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

/// Outcome of waiting on the NVIDIA low-latency timeline semaphore.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LatencySleepStatus {
    /// The semaphore signaled before the timeout.
    Signaled,

    /// No wait was needed or the swapchain did not support it.
    Skipped,

    /// The signal is still pending after the bounded wait.
    TimedOut,
}

/// Reason an image was not queued for presentation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PresentError {
    /// The device was lost.
    DeviceLost,

    /// Exclusive full-screen ownership was lost.
    FullScreenExclusiveModeLost,

    /// The swapchain is out of date and should be recreated.
    OutOfDate,

    /// The surface was lost and must be recreated.
    SurfaceLost,
}

/// Batch-level presentation failure.
#[derive(Clone, Copy, Debug)]
pub enum PresentFailure {
    /// The device was lost.
    DeviceLost,

    /// The driver rejected the request before item-level present results were available.
    Driver(DriverError),

    /// Exclusive full-screen ownership was lost.
    FullScreenExclusiveModeLost,

    /// The swapchain is out of date and should be recreated.
    OutOfDate,

    /// The surface was lost and must be recreated.
    SurfaceLost,
}

/// An ID assigned to an accepted presentation on a particular swapchain generation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PresentId {
    generation: SwapchainGeneration,
    id: u64,
    wait: Option<PresentWaitBackend>,
}

impl PresentId {
    /// The generation on which this presentation was queued.
    pub fn generation(self) -> SwapchainGeneration {
        self.generation
    }

    /// The nonzero Vulkan present ID, which increases within a generation.
    pub fn get(self) -> u64 {
        self.id
    }
}

/// Timing feedback for a previously accepted presentation.
#[derive(Clone, Copy, Debug)]
pub struct PresentTimingSample {
    /// The presentation that requested feedback.
    pub id: PresentId,

    /// Approximate display time, or `None` when the display stage did not complete or cannot be
    /// converted to the host clock.
    pub scanout: Option<Instant>,

    /// The display stage used for `scanout`.
    pub stage: Option<PresentTimingStage>,
}

/// The Vulkan display event used to estimate a presentation's scanout time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PresentTimingStage {
    /// The first pixel left the presentation engine, before the display made it visible.
    FirstPixelOut,

    /// The display reported the first visible pixel.
    FirstPixelVisible,
}

impl PresentTimingStage {
    fn nearest(stages: raw::PresentStageFlagsEXT) -> Option<Self> {
        [Self::FirstPixelVisible, Self::FirstPixelOut]
            .into_iter()
            .find(|stage| stages.contains(stage.flags()))
    }

    fn flags(self) -> raw::PresentStageFlagsEXT {
        match self {
            Self::FirstPixelOut => raw::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT,
            Self::FirstPixelVisible => raw::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_VISIBLE,
        }
    }
}

/// Refresh timing observed by the live swapchain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PresentationRefresh {
    /// Minimum display refresh period.
    pub minimum: Duration,

    /// Whether the presentation engine reports that it is operating in variable refresh mode.
    pub variable: bool,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum PresentWaitBackend {
    Legacy,
    Wait2,
}

/// The result of waiting for a specific presentation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PresentWaitStatus {
    /// The presentation completed according to the active present-wait extension.
    Complete,

    /// The deadline expired before the presentation completed.
    Timeout,

    /// The ID belongs to a different generation, or WSI invalidated the presentation.
    OutOfDate,
}

impl Display for PresentFailure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeviceLost => f.write_str("device lost"),
            Self::Driver(err) => write!(f, "driver error: {err}"),
            Self::FullScreenExclusiveModeLost => f.write_str("full-screen exclusive mode lost"),
            Self::OutOfDate => f.write_str("out of date"),
            Self::SurfaceLost => f.write_str("surface lost"),
        }
    }
}

impl Error for PresentFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Driver(err) => Some(err),
            Self::DeviceLost
            | Self::FullScreenExclusiveModeLost
            | Self::OutOfDate
            | Self::SurfaceLost => None,
        }
    }
}

#[derive(Debug)]
struct PresentRetirement {
    completed_present_ids: [u64; 2],
    // None means never queued; a queued present can have no ID or no wait extension.
    image_presents: Box<[Option<QueuedPresent>]>,
    next_present_id: u64,
    present_id2: bool,
    wait_legacy: bool,
    wait2: bool,
}

impl PresentRetirement {
    fn new(image_count: usize, present_id2: bool, wait2: bool, wait_legacy: bool) -> Self {
        Self {
            completed_present_ids: [0; 2],
            image_presents: vec![None; image_count].into_boxed_slice(),
            // Present ID `0` means "no associated present ID".
            next_present_id: 1,
            present_id2,
            wait_legacy,
            wait2,
        }
    }

    fn queued_present(&self, image_idx: u32) -> Option<QueuedPresent> {
        self.image_presents
            .get(image_idx as usize)
            .copied()
            .flatten()
    }

    fn wait_backend(&self, id2: bool) -> Option<PresentWaitBackend> {
        if id2 && self.wait2 {
            Some(PresentWaitBackend::Wait2)
        } else if self.wait_legacy {
            // ID2 shares its ID namespace with legacy consumers.
            Some(PresentWaitBackend::Legacy)
        } else {
            None
        }
    }

    fn next_present(&mut self, id2: bool, collect_timing: bool) -> QueuedPresent {
        let wait = self.wait_backend(id2);
        if wait.is_none() && !collect_timing {
            return QueuedPresent::default();
        }

        let id = self.next_present_id;
        self.next_present_id = id.checked_add(1).expect("present id exhausted");

        QueuedPresent { id, wait }
    }

    fn has_queued_image(&self) -> bool {
        self.image_presents.iter().any(Option::is_some)
    }

    fn proves_replacement(&self, image_idx: u32, suboptimal: bool) -> bool {
        !suboptimal && self.queued_present(image_idx).is_some()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct QueuedPresent {
    id: u64,
    wait: Option<PresentWaitBackend>,
}

#[derive(Debug)]
struct ReplacementAcquire {
    fence: Fence,
    generation: Option<SwapchainGeneration>,
}

#[derive(Debug, Default)]
struct RetiredSwapchains {
    handles: Vec<(SwapchainGeneration, SwapchainHandle)>,
    replacement_acquires: Vec<ReplacementAcquire>,
}

impl RetiredSwapchains {
    fn poll(&mut self, live: Option<SwapchainGeneration>) -> Result<bool, DriverError> {
        let mut confirmed = false;
        for idx in (0..self.replacement_acquires.len()).rev() {
            if self.replacement_acquires[idx].fence.status()? {
                let acquire = self.replacement_acquires.swap_remove(idx);
                if acquire.generation.is_some() && acquire.generation == live {
                    confirmed = true;
                }
            }
        }

        Ok(confirmed)
    }
}

fn release_replaced_generations<T>(
    retired: &mut Vec<(SwapchainGeneration, T)>,
    replacement: SwapchainGeneration,
) {
    // A fence may signal after its replacement has itself been retired.
    retired.retain(|(generation, _)| generation.0 >= replacement.0);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct QueueAddress {
    family_index: u32,
    queue_index: u32,
}

#[derive(Debug, Default)]
struct QueueFamily {
    cmd_pool: vk::CommandPool,
    queue_signals: Box<[QueueSignal]>,
}

#[derive(Debug)]
struct QueueSignals {
    device: Device,
    families: Box<[QueueFamily]>,
}

impl QueueSignals {
    fn create(surface: &Surface) -> Result<Self, DriverError> {
        struct PartialQueueSignals<'a> {
            device: &'a Device,
            families: Vec<QueueFamily>,
        }

        impl Drop for PartialQueueSignals<'_> {
            fn drop(&mut self) {
                let mut queue_signals = QueueSignals {
                    device: self.device.clone(),
                    families: std::mem::take(&mut self.families).into_boxed_slice(),
                };

                queue_signals.destroy();
            }
        }

        struct PartialQueueFamily<'a> {
            device: &'a Device,
            cmd_pool: vk::CommandPool,
            queue_signals: Vec<QueueSignal>,
        }

        impl PartialQueueFamily<'_> {
            fn finish(mut self) -> QueueFamily {
                let family = QueueFamily {
                    cmd_pool: self.cmd_pool,
                    queue_signals: std::mem::take(&mut self.queue_signals).into_boxed_slice(),
                };
                self.cmd_pool = vk::CommandPool::null();

                family
            }
        }

        impl Drop for PartialQueueFamily<'_> {
            fn drop(&mut self) {
                if self.cmd_pool.is_null() {
                    return;
                }

                thread_local! {
                    static CMD_BUFS: RefCell<Vec<vk::CommandBuffer>> = Default::default();
                }

                CMD_BUFS.with_borrow_mut(|tls| {
                    tls.clear();
                    tls.extend(self.queue_signals.iter().map(|queue| queue.cmd_buf));

                    unsafe {
                        self.device.free_command_buffers(self.cmd_pool, tls);
                        self.device.destroy_command_pool(self.cmd_pool, None);
                    }
                });
            }
        }

        let device = &surface.device;
        let all_queue_families = &device.physical.queue_families;
        let mut partial = PartialQueueSignals {
            device,
            families: Vec::with_capacity(all_queue_families.len()),
        };

        for (idx, queue_family) in all_queue_families.iter().enumerate() {
            let cmd_pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(idx as _);
            if !surface.physical_device_support(cmd_pool_info.queue_family_index)? {
                partial.families.push(Default::default());

                continue;
            }

            let cmd_pool = unsafe {
                device
                    .create_command_pool(&cmd_pool_info, None)
                    .map_err(|err| {
                        warn!("unable to create command pool: {err}");

                        match err {
                            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                            | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                            _ => DriverError::Unsupported,
                        }
                    })?
            };
            let cmd_bufs = unsafe {
                device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_buffer_count(queue_family.queue_count)
                            .command_pool(cmd_pool)
                            .level(vk::CommandBufferLevel::PRIMARY),
                    )
                    .map_err(|err| {
                        warn!("unable to allocate command buffer: {err}");

                        match err {
                            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                            | vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
                            _ => DriverError::Unsupported,
                        }
                    })?
            };
            let mut partial_family = PartialQueueFamily {
                device,
                cmd_pool,
                queue_signals: Vec::with_capacity(queue_family.queue_count as _),
            };

            for cmd_buf in cmd_bufs {
                Device::begin_command_buffer(
                    device,
                    cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
                )?;
                Device::end_command_buffer(device, cmd_buf)?;

                let fence = Fence::create(device, false)?;
                partial_family.queue_signals.push(QueueSignal {
                    cmd_buf,
                    fence,
                    needs_idle: false,
                    needs_submit: false,
                    present_pending: false,
                });
            }

            partial.families.push(partial_family.finish());
        }

        let families = std::mem::take(&mut partial.families);
        std::mem::forget(partial);

        Ok(Self {
            device: device.clone(),
            families: families.into_boxed_slice(),
        })
    }

    fn destroy(&mut self) {
        // Intentionally idempotent: callers may destroy early, then `Drop` will call this again.
        let families = std::mem::take(&mut self.families);

        for queue_family in &families {
            if queue_family.cmd_pool.is_null() {
                continue;
            }

            thread_local! {
                static CMD_BUFS: RefCell<Vec<vk::CommandBuffer>> = Default::default();
            }

            CMD_BUFS.with_borrow_mut(|tls| {
                tls.clear();
                tls.extend(queue_family.queue_signals.iter().map(|queue| queue.cmd_buf));
                unsafe {
                    self.device.free_command_buffers(queue_family.cmd_pool, tls);
                }
            });

            unsafe {
                self.device
                    .destroy_command_pool(queue_family.cmd_pool, None);
            }
        }
    }

    fn reset_all(&mut self) -> Result<(), DriverError> {
        for queue_family in &mut self.families {
            for queue in &mut queue_family.queue_signals {
                queue.fence.reset()?;
            }
        }

        Ok(())
    }

    fn get_mut(&mut self, queue: QueueAddress) -> &mut QueueSignal {
        &mut self.families[queue.family_index as usize].queue_signals[queue.queue_index as usize]
    }

    fn retire_presents(&mut self, device: &Device, wait_all: bool) -> Result<(), DriverError> {
        for (family_idx, family) in self.families.iter_mut().enumerate() {
            for (queue_idx, signal) in family.queue_signals.iter_mut().enumerate() {
                if signal.needs_idle || (wait_all && signal.present_pending) {
                    Device::with_queue(device, family_idx as u32, queue_idx as u32, |queue| {
                        Device::queue_wait_idle(device, queue)
                    })?;
                }

                signal.needs_idle = false;
                signal.present_pending = false;
            }
        }

        Ok(())
    }

    fn wait_for_and_reset_all(
        &mut self,
        device: &Device,
        remaining_timeout: impl Fn() -> u64,
    ) -> Result<(), SwapchainError> {
        for (family_idx, family) in self.families.iter_mut().enumerate() {
            for (queue_idx, signal) in family.queue_signals.iter_mut().enumerate() {
                if signal.needs_submit {
                    if signal.fence.is_queued() {
                        Self::wait_for_markers(
                            device,
                            slice::from_ref(&signal.fence.handle),
                            remaining_timeout(),
                        )?;
                        signal.fence.reset()?;
                    }
                    Device::with_queue(device, family_idx as u32, queue_idx as u32, |queue| {
                        signal.submit(device, queue)
                    })?;
                }
            }
        }

        let mut fences = self.families.iter().flat_map(|queue_family| {
            queue_family
                .queue_signals
                .iter()
                .filter_map(|queue| queue.fence.is_queued().then_some(queue.fence.handle))
        });

        let Some(first) = fences.next() else {
            return Ok(());
        };

        let Some(second) = fences.next() else {
            Self::wait_for_markers(device, slice::from_ref(&first), remaining_timeout())?;
            self.reset_all()?;

            return Ok(());
        };

        thread_local! {
            static FENCES: RefCell<Vec<vk::Fence>> = Default::default();
        }

        FENCES.with_borrow_mut(|tls| {
            tls.clear();
            tls.extend([first, second]);
            tls.extend(fences);

            Self::wait_for_markers(device, tls, remaining_timeout())
        })?;

        self.reset_all()?;

        Ok(())
    }

    fn wait_for_markers(
        device: &Device,
        fences: &[vk::Fence],
        timeout: u64,
    ) -> Result<(), SwapchainError> {
        if timeout == u64::MAX {
            return Ok(Device::wait_for_fences(device, fences)?);
        }

        // SAFETY: this owner keeps the submitted marker fences alive and externally synchronized.
        unsafe { device.wait_for_fences(fences, true, timeout) }.map_err(|err| match err {
            vk::Result::TIMEOUT => SwapchainError::Timeout,
            err => map_swapchain_driver_error(err),
        })
    }
}

impl Drop for QueueSignals {
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        self.destroy();
    }
}

#[derive(Debug)]
struct QueueSignal {
    cmd_buf: vk::CommandBuffer,
    fence: Fence,
    needs_idle: bool,
    needs_submit: bool,
    present_pending: bool,
}

impl QueueSignal {
    fn submit(&mut self, device: &Device, queue: vk::Queue) -> Result<(), DriverError> {
        if self.fence.is_queued() {
            self.fence.wait()?.reset()?;
        }

        Device::queue_submit(
            device,
            queue,
            slice::from_ref(
                &vk::SubmitInfo::default().command_buffers(slice::from_ref(&self.cmd_buf)),
            ),
            self.fence.handle,
        )?;

        self.fence.mark_queued();
        self.needs_submit = false;

        Ok(())
    }
}

/// Provides the ability to present rendering results to a [`Surface`].
///
/// See [`VkSwapchainKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkSwapchainKHR.html).
#[derive(Debug)]
#[read_only::cast]
pub struct Swapchain {
    /// The native Vulkan resource handle of this swapchain.
    ///
    /// _Note:_ This field is read-only.
    pub handle: vk::SwapchainKHR,

    /// Effective runtime information for the live swapchain.
    ///
    /// Calls to [`set_info`](Self::set_info) update the requested configuration. This field is
    /// updated lazily after the next successful acquire recreates the swapchain. The timeout fields
    /// are updated immediately.
    ///
    /// _Note:_ This field is read-only.
    pub info: EffectiveSwapchainInfo,

    live: SwapchainState,
    queue_signals: QueueSignals,

    /// Whether swapchain recreation has been requested but not completed yet.
    pub recreate_pending: bool,

    requested_info: SwapchainInfo,
    retired: RetiredSwapchains,
    timing_queue_failed: bool,

    /// The surface which supports this swapchain.
    ///
    /// _Note:_ This field is read-only.
    pub surface: Surface,
}

impl Swapchain {
    /// Creates a [`vk::SwapchainKHR`] object.
    #[profiling::function]
    pub fn create(surface: Surface, info: impl Into<SwapchainInfo>) -> Result<Self, DriverError> {
        let requested_info = info.into();
        let queue_signals = QueueSignals::create(&surface)?;
        let (create, surface_min_image_count) =
            SwapchainState::create_info(&surface, requested_info)
                .map_err(Self::create_driver_error)?;
        let (live, info) = SwapchainState::create(
            &surface,
            &create,
            surface_min_image_count,
            requested_info,
            vk::SwapchainKHR::null(),
            false,
        )
        .map_err(Self::create_driver_error)?;
        let handle = live.handle();

        Ok(Self {
            handle,
            info,
            live,
            queue_signals,
            recreate_pending: false,
            requested_info,
            retired: RetiredSwapchains::default(),
            timing_queue_failed: false,
            surface,
        })
    }

    fn create_driver_error(err: SwapchainError) -> DriverError {
        match err {
            SwapchainError::DeviceLost => DriverError::InvalidData,
            SwapchainError::Driver(err) => err,
            _ => DriverError::Unsupported,
        }
    }

    /// Acquires the next available swapchain image for rendering.
    #[profiling::function]
    pub fn acquire_next_image(
        &mut self,
        acquired: vk::Semaphore,
    ) -> Result<SwapchainImage, SwapchainError> {
        if self.recreate_pending {
            self.recreate()?;
        }

        self.acquire_next_image_same_generation(
            self.generation(),
            acquired,
            self.info.acquire_timeout,
        )
    }

    /// Acquires from the specified live generation without recreating the swapchain.
    ///
    /// Returns [`SwapchainError::NotReady`] if the generation is stale or recreation is pending.
    /// Returns `NotReady` also if another acquire would exceed the surface's forward-progress
    /// limit. `timeout` is in nanoseconds; zero polls.
    #[profiling::function]
    pub fn acquire_next_image_same_generation(
        &mut self,
        generation: SwapchainGeneration,
        acquired: vk::Semaphore,
        timeout: u64,
    ) -> Result<SwapchainImage, SwapchainError> {
        if self.handle.is_null() || self.recreate_pending || generation != self.generation() {
            return Err(SwapchainError::NotReady);
        }

        // Vulkan guarantees forward progress only with at most S - M images already acquired.
        let max_held = self
            .info
            .image_count
            .saturating_sub(self.live.surface_min_image_count);
        if self.live.acquired_image_count > max_held {
            return Err(SwapchainError::NotReady);
        }

        let device = &self.surface.device;
        let mut replacement_fence = None;
        if self.live.acquired_image_count == 0 {
            self.live.replacement_confirmed |= self.retired.poll(Some(generation))?;
            if !self.retired.handles.is_empty()
                && !self.live.replacement_confirmed
                && self.live.retirement.has_queued_image()
            {
                // Follow the Khronos swapchain recreation sample: reclaim old WSI resources
                // after a signaled reacquire of a previously presented replacement image.
                // Do not add work to the paired second acquire or wait for this fence here.
                replacement_fence = Some(Fence::create(device, false)?);
            }
        }
        let fence = replacement_fence
            .as_ref()
            .map_or(vk::Fence::null(), |fence| fence.handle);
        let image = match self
            .live
            .acquire_next_image(device, acquired, fence, timeout)
        {
            Ok(acquired) => acquired,
            Err(AcquireImageError::OutOfDate) => {
                self.recreate_pending = true;

                return Err(SwapchainError::NotReady);
            }
            Err(AcquireImageError::Swapchain(
                err @ SwapchainError::FullScreenExclusiveModeLost,
            )) => {
                self.recreate_pending = true;

                return Err(err);
            }
            Err(AcquireImageError::Swapchain(err)) => return Err(err),
        };

        if let Some(mut fence) = replacement_fence {
            fence.mark_queued();
            let generation = self
                .live
                .retirement
                .proves_replacement(image.index, image.suboptimal)
                .then_some(generation);
            self.retired
                .replacement_acquires
                .push(ReplacementAcquire { fence, generation });
        }
        if self.live.replacement_confirmed && !image.suboptimal {
            // An invalidated swapchain may drop its pending presents. Confirm that WSI still
            // accepts acquisitions on this replacement before acting on its completion.
            release_replaced_generations(&mut self.retired.handles, generation);
        }
        self.recreate_pending = image.suboptimal;

        Ok(image)
    }

    fn clamp_min_image_count(min_image_count: u32, surface: vk::SurfaceCapabilitiesKHR) -> u32 {
        let min_image_count = min_image_count.max(surface.min_image_count);

        if surface.max_image_count == 0 {
            return min_image_count;
        }

        min_image_count.min(surface.max_image_count)
    }

    /// Identifies the current swapchain allocation, even if Vulkan recycles a native handle.
    pub fn generation(&self) -> SwapchainGeneration {
        self.live.generation
    }

    /// Whether one more image can be acquired while holding one without exceeding the surface's
    /// forward-progress limit. This does not indicate whether an image is immediately available.
    pub fn can_acquire_second_image(&self) -> bool {
        self.info.image_count > self.live.surface_min_image_count
    }

    fn map_present_failure(err: vk::Result) -> PresentFailure {
        match err {
            vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => {
                debug!("unable to present: {}", err);

                PresentFailure::FullScreenExclusiveModeLost
            }
            vk::Result::ERROR_OUT_OF_DATE_KHR => {
                debug!("unable to present: {}", err);

                PresentFailure::OutOfDate
            }
            wsi::TIMING_QUEUE_FULL => {
                warn!("present timing queue full; recreating without timing");

                PresentFailure::OutOfDate
            }
            vk::Result::ERROR_DEVICE_LOST => {
                info!("device lost");

                PresentFailure::DeviceLost
            }
            vk::Result::ERROR_SURFACE_LOST_KHR => {
                info!("surface lost");

                PresentFailure::SurfaceLost
            }
            vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                warn!("unable to present: {err}");

                PresentFailure::Driver(DriverError::OutOfMemory)
            }
            err => {
                warn!("unable to present: {err}");

                PresentFailure::Driver(DriverError::Unsupported)
            }
        }
    }

    fn present_failure_from_swapchain_error(err: SwapchainError) -> PresentFailure {
        match err {
            SwapchainError::Driver(err) => PresentFailure::Driver(err),
            SwapchainError::DeviceLost => PresentFailure::DeviceLost,
            SwapchainError::FullScreenExclusiveModeLost => {
                PresentFailure::FullScreenExclusiveModeLost
            }
            SwapchainError::NotReady => PresentFailure::OutOfDate,
            SwapchainError::Timeout => PresentFailure::Driver(DriverError::Unsupported),
            SwapchainError::SurfaceLost => PresentFailure::SurfaceLost,
        }
    }

    fn present_result(result: vk::Result) -> Option<PresentResult> {
        match result {
            vk::Result::SUCCESS => Some(PresentResult::QueuedOptimal),
            vk::Result::SUBOPTIMAL_KHR => Some(PresentResult::QueuedSuboptimal),
            vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => Some(
                PresentResult::NotQueued(PresentError::FullScreenExclusiveModeLost),
            ),
            vk::Result::ERROR_OUT_OF_DATE_KHR => {
                Some(PresentResult::NotQueued(PresentError::OutOfDate))
            }
            vk::Result::ERROR_SURFACE_LOST_KHR => {
                Some(PresentResult::NotQueued(PresentError::SurfaceLost))
            }
            vk::Result::ERROR_DEVICE_LOST => {
                Some(PresentResult::NotQueued(PresentError::DeviceLost))
            }
            _ => None,
        }
    }

    /// Presents images previously acquired from their [`Swapchain`] instances.
    ///
    /// A failed present consumes the supplied image and requests recreation if its swapchain
    /// cannot safely acquire it again.
    ///
    #[profiling::function]
    pub fn queue_present<'a>(
        queue_family_index: u32,
        queue_index: u32,
        present_info: impl IntoIterator<Item = PresentInfo<'a>>,
    ) -> Result<PresentBatch, PresentBatchError> {
        Self::queue_present_impl(
            queue_family_index,
            queue_index,
            present_info,
            false,
            PresentOptions::default(),
        )
    }

    /// Presents one acquired image without waiting on prior presentation retirement.
    ///
    /// The caller's submitted work must wait for the image acquisition and signal the supplied
    /// present semaphores. The queue marker used for swapchain retirement is submitted later when
    /// needed. The Vulkan queue-present call may still block in the driver.
    ///
    #[profiling::function]
    pub fn queue_present_tracked(
        queue_family_index: u32,
        queue_index: u32,
        present_info: PresentInfo<'_>,
    ) -> Result<PresentBatch, PresentBatchError> {
        Self::queue_present_with_options(
            queue_family_index,
            queue_index,
            present_info,
            PresentOptions::default(),
        )
    }

    /// Presents one acquired image with the same retirement as [`Self::queue_present_tracked`].
    ///
    /// Optional settings only apply when the live swapchain and device can honor them.
    pub fn queue_present_with_options(
        queue_family_index: u32,
        queue_index: u32,
        present_info: PresentInfo<'_>,
        options: PresentOptions,
    ) -> Result<PresentBatch, PresentBatchError> {
        Self::queue_present_impl(
            queue_family_index,
            queue_index,
            [present_info],
            true,
            options,
        )
    }

    fn queue_present_impl<'a>(
        queue_family_index: u32,
        queue_index: u32,
        present_info: impl IntoIterator<Item = PresentInfo<'a>>,
        defer_retirement: bool,
        options: PresentOptions,
    ) -> Result<PresentBatch, PresentBatchError> {
        let mut present_info = present_info.into_iter().collect::<Vec<_>>();
        let Some(first) = present_info.first() else {
            return Ok(PresentBatch::new(Box::new([])));
        };
        let present_count = present_info.len();
        let device = first.swapchain.surface.device.clone();
        let queue = QueueAddress {
            family_index: queue_family_index,
            queue_index,
        };

        let preflight = present_info.iter_mut().try_for_each(|info| {
            if !Device::is_same(&device, &info.swapchain.surface.device) {
                warn!("unable to present swapchains from different devices in one batch");

                return Err(PresentFailure::Driver(DriverError::InvalidData));
            }

            info.swapchain.validate_present_info(&info.image, queue)?;
            if !defer_retirement {
                info.swapchain
                    .live
                    .wait_for_present_idx(
                        &device,
                        info.image.index,
                        info.swapchain.info.present_timeout,
                    )
                    .map_err(Self::present_failure_from_swapchain_error)?;
            }

            Ok(())
        });

        if let Err(failure) = preflight {
            for PresentInfo {
                image, swapchain, ..
            } in present_info
            {
                // The image may own views used by a submission even though no WSI call was made.
                if swapchain.handle.is_null()
                    || image.generation() != swapchain.generation()
                    || !matches!(swapchain.live.images.get(image.index as usize), Some(None))
                {
                    continue;
                }

                swapchain.live.return_image(image);
                swapchain.request_recreate();
            }

            return Err(PresentBatchError::new(failure, present_count));
        }

        let timing = if let [info] = present_info.as_mut_slice() {
            info.swapchain.prepare_present_timing(options)
        } else {
            None
        };
        let markers = if let [info] = present_info.as_mut_slice() {
            info.swapchain
                .live
                .low_latency
                .as_mut()
                .and_then(|latency| latency.markers(options))
        } else {
            None
        };
        let collect_timing = timing.is_some_and(|info| !info.present_stage_queries.is_empty());
        // Vulkan requires the ID2 creation flag on every swapchain in the batch, including
        // entries with a zero ID. Keep legacy IDs usable for a mixed-surface batch.
        let batch_supports_id2 = present_info
            .iter()
            .all(|info| info.swapchain.live.retirement.present_id2);
        let mut image_indices = Vec::with_capacity(present_info.len());
        let mut presents = SmallVec::<[QueuedPresent; 1]>::with_capacity(present_info.len());
        let mut present_ids = SmallVec::<[u64; 1]>::with_capacity(present_info.len());
        let mut present_ids2 = SmallVec::<[u64; 1]>::with_capacity(present_info.len());
        let mut results = vec![vk::Result::ERROR_UNKNOWN; present_info.len()];
        let mut swapchains = Vec::with_capacity(present_info.len());
        let mut wait_semaphores = Vec::new();

        for info in &mut present_info {
            let retirement = &mut info.swapchain.live.retirement;
            let use_id2 = batch_supports_id2 && (retirement.wait2 || collect_timing);
            let present = retirement.next_present(use_id2, collect_timing);

            image_indices.push(info.image.index);
            swapchains.push(info.swapchain.live.handle());
            wait_semaphores.extend_from_slice(info.wait_semaphores);
            present_ids.push(if use_id2 { 0 } else { present.id });
            present_ids2.push(if use_id2 { present.id } else { 0 });
            presents.push(present);
        }

        let mut vk_present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices)
            .results(&mut results);

        let mut present_id_info;
        if present_ids.iter().any(|present_id| *present_id != 0) {
            present_id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
            vk_present_info = vk_present_info.push_next(&mut present_id_info);
        }

        let mut id2 = raw::PresentId2KHR {
            swapchain_count: present_count as u32,
            present_ids: present_ids2.as_ptr(),
            ..Default::default()
        };
        if present_ids2.iter().any(|present_id| *present_id != 0) {
            wsi::push_next!(vk_present_info, id2);
        }

        let mut timings = raw::PresentTimingsInfoEXT {
            swapchain_count: 1,
            timing_infos: timing.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
            ..Default::default()
        };
        if timing.is_some() {
            wsi::push_next!(vk_present_info, timings);
        }

        let mut meter = raw::SetPresentConfigNV {
            num_frames_per_batch: options
                .meter_frames
                .filter(|count| (1..=8).contains(count))
                .unwrap_or_default(),
            present_config_feedback: u32::MAX,
            ..Default::default()
        };
        let metered = device.physical.vk_nv_present_metering && meter.num_frames_per_batch != 0;
        if metered {
            wsi::push_next!(vk_present_info, meter);
        }

        let present = Device::with_queue(&device, queue_family_index, queue_index, |queue| {
            if let Some(markers) = markers {
                markers.start(&device, swapchains[0]);
            }

            let result = unsafe {
                Device::expect_vk_khr_swapchain(&device).queue_present(queue, &vk_present_info)
            };

            if let Some(markers) = markers {
                markers.end(&device, swapchains[0]);
            }

            result
        });
        if metered && meter.present_config_feedback != u32::MAX {
            // The provisional spec defines no values for presentConfigFeedback.
            trace!(
                "present metering feedback: {}",
                meter.present_config_feedback
            );
        }

        let timing_queue_full = present == Err(wsi::TIMING_QUEUE_FULL);
        let mut failure = present.err().map(Self::map_present_failure);
        // An engine rejection still enqueues the semaphore waits. OOM leaves them untouched.
        let enqueued_waits = present.is_ok()
            || matches!(
                present,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR
                    | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT
                    | vk::Result::ERROR_SURFACE_LOST_KHR
                    | wsi::TIMING_QUEUE_FULL)
            );
        let aggregate_result = match present {
            Ok(false) => Some(PresentResult::QueuedOptimal),
            Ok(true) => Some(PresentResult::QueuedSuboptimal),
            Err(err) => Self::present_result(err),
        };
        let present_results: Box<[_]> = results
            .iter()
            .map(|&result| {
                let result = Self::present_result(result);
                if present_count == 1 {
                    // For one swapchain the call itself gives the WSI result, even when the
                    // implementation leaves pResults untouched on failure.
                    return aggregate_result;
                }

                result.or(aggregate_result.filter(|result| result.queued()))
            })
            .collect();

        for (
            idx,
            PresentInfo {
                image, swapchain, ..
            },
        ) in present_info.into_iter().enumerate()
        {
            let result = present_results[idx];
            let queued = result.is_some_and(PresentResult::queued);
            if timing_queue_full {
                // Rejections still own the waits. Disable timing on the replacement rather than
                // retrying this request with binary semaphores already passed to Vulkan.
                swapchain.timing_queue_failed = true;
                swapchain.live.timing = None;
            }

            if result != Some(PresentResult::QueuedOptimal) {
                swapchain.request_recreate();
            }

            if !queued && failure.is_none() {
                failure = Some(Self::map_present_failure(results[idx]));
            }

            let image_idx = image.index;
            // Returning the image keeps its cached views alive after a failed present. It will
            // only be acquired again if WSI accepted it; failure forces recreation first.
            swapchain.live.return_image(image);
            if queued {
                swapchain.live.mark_present_queued(image_idx, presents[idx]);
                if collect_timing && let Some(timing) = &mut swapchain.live.timing {
                    timing.mark_present_queued();
                }

                if let Some(latency) = &mut swapchain.live.low_latency {
                    latency.mark_present_queued();
                }
            }

            if enqueued_waits || queued {
                let wait_without_id =
                    presents[idx].wait.is_none() && swapchain.supports_present_wait();
                swapchain.live.has_present_operations = true;
                let signal = swapchain.queue_signals.get_mut(queue);
                // A rejected present has no ID to wait on, but may still own the semaphore wait.
                signal.needs_idle |= !queued || wait_without_id;
                signal.needs_submit = true;
                signal.present_pending = true;

                if queued
                    && !defer_retirement
                    && let Err(err) =
                        Device::with_queue(&device, queue_family_index, queue_index, |handle| {
                            signal.submit(&device, handle)
                        })
                {
                    failure.get_or_insert_with(|| {
                        Self::present_failure_from_swapchain_error(err.into())
                    });
                }
            }
        }

        if let Some(source) = failure {
            Err(PresentBatchError {
                results: present_results,
                source,
            })
        } else {
            Ok(PresentBatch::new(
                present_results
                    .iter()
                    .map(|result| result.expect("missing result for successful present"))
                    .collect(),
            ))
        }
    }

    /// Recreates the swapchain using the currently requested configuration.
    ///
    /// Finish GPU use of the old images and synchronize any remaining acquires before calling
    /// this method.
    #[profiling::function]
    pub fn recreate(&mut self) -> Result<(), SwapchainError> {
        self.recreate_with_present_timeout(self.info.present_timeout)
    }

    /// Recreates the swapchain with the same preconditions as [`Self::recreate`], using
    /// `timeout` nanoseconds for its queue marker waits. The driver may spend additional time
    /// creating the swapchain. Retired generations are retained until a replacement completes
    /// a present, so recreation does not wait for the compositor to display the old generation.
    pub fn recreate_with_present_timeout(&mut self, timeout: u64) -> Result<(), SwapchainError> {
        self.recreate_pending = true;
        let started = (timeout != 0 && timeout != u64::MAX).then(Instant::now);
        let remaining_timeout = || match started {
            Some(started) => Duration::from_nanos(timeout)
                .saturating_sub(started.elapsed())
                .as_nanos() as u64,
            None => timeout,
        };
        let (create, surface_min_image_count) =
            SwapchainState::create_info(&self.surface, self.requested_info)?;

        self.queue_signals
            .wait_for_and_reset_all(&self.surface.device, remaining_timeout)?;
        self.retired.poll(None)?;
        if let Some(latency) = &mut self.live.low_latency {
            latency.wait_pending(remaining_timeout())?;
        }

        // Creating a replacement retires its old swapchain even on failure. Do not expose the
        // old handle to acquiring, present-wait, or another creation attempt.
        let old_swapchain = std::mem::take(&mut self.handle);
        self.live.images.fill_with(|| None);
        let replacement = SwapchainState::create(
            &self.surface,
            &create,
            surface_min_image_count,
            self.requested_info,
            old_swapchain,
            self.timing_queue_failed,
        );
        if !old_swapchain.is_null() && self.live.has_present_operations {
            let handle = self.live.handle.take();
            self.retired.handles.push((self.live.generation, handle));
        }
        // A swapchain which never submitted to WSI can be destroyed immediately.
        let (live, info) = replacement.inspect_err(|_| self.live.handle.destroy())?;
        self.live = live;

        self.handle = self.live.handle();
        self.info = info;
        self.recreate_pending = false;

        Ok(())
    }

    /// Whether a retired generation of this swapchain still retains WSI resources.
    ///
    /// After retiring the generation and completing application submissions that use its images,
    /// keep its present semaphores alive until this returns `false`.
    pub fn retains_retired_generation(&self, generation: SwapchainGeneration) -> bool {
        self.retired
            .handles
            .iter()
            .any(|(retired, _)| *retired == generation)
    }

    /// Requests recreation before the next ordinary acquisition.
    pub fn request_recreate(&mut self) {
        self.recreate_pending = true;
    }

    /// Updates the requested information which controls this swapchain.
    ///
    /// The live effective [`info`](Self::info) field updates [`acquire_timeout`](SwapchainInfo::acquire_timeout)
    /// immediately. Other fields are updated lazily after the next successful acquire recreates the
    /// swapchain and reflects the runtime values that were actually selected.
    pub fn set_info(&mut self, info: impl Into<SwapchainInfo>) {
        let info: SwapchainInfo = info.into();

        let recreate = self.requested_info.height != info.height
            || self.requested_info.clipped != info.clipped
            || self.requested_info.image_array_layers != info.image_array_layers
            || self.requested_info.image_sharing_mode != info.image_sharing_mode
            || self.requested_info.low_latency != info.low_latency
            || self.requested_info.min_image_count != info.min_image_count
            || self.requested_info.pre_transform != info.pre_transform
            || self.requested_info.present_mode != info.present_mode
            || self.requested_info.present_timing != info.present_timing
            || self.requested_info.composite_alpha != info.composite_alpha
            || self.requested_info.surface != info.surface
            || self.requested_info.width != info.width;

        if self.requested_info.present_timing != info.present_timing
            || self.requested_info.present_mode != info.present_mode
        {
            self.timing_queue_failed = false;
        }
        self.requested_info = info;
        self.info.acquire_timeout = info.acquire_timeout;
        self.info.present_timeout = info.present_timeout;

        trace!("requested info: {:?}", self.requested_info);

        if recreate {
            self.recreate_pending = true;
        }
    }

    /// The latest accepted present ID associated with this image index, if a wait or timing query
    /// needed an ID. Read it directly after the image is accepted to retain that specific present.
    pub fn queued_present_id(&self, image_idx: u32) -> Option<PresentId> {
        if self.handle.is_null() {
            return None;
        }

        let QueuedPresent { id, wait } = self.live.retirement.queued_present(image_idx)?;
        if id == 0 {
            return None;
        }

        Some(PresentId {
            generation: self.generation(),
            id,
            wait,
        })
    }

    /// Whether this swapchain assigns IDs and supports waiting on them.
    pub fn supports_present_wait(&self) -> bool {
        !self.handle.is_null() && self.live.retirement.wait_backend(true).is_some()
    }

    /// Whether absolute target times can be used on the live swapchain.
    pub fn presentation_timing_supported(&self) -> bool {
        !self.handle.is_null()
            && self
                .live
                .timing
                .as_ref()
                .is_some_and(PresentationTiming::usable)
    }

    fn prepare_present_timing(
        &mut self,
        options: PresentOptions,
    ) -> Option<raw::PresentTimingInfoEXT> {
        let timing = self.live.timing.as_mut()?;
        match timing.prepare(
            &self.surface.device,
            self.handle,
            self.live.generation,
            options,
        ) {
            Ok(info) => info,
            Err(err) => {
                warn!("unable to prepare present timing: {err}");
                self.live.timing = None;

                None
            }
        }
    }

    /// Drains available timing feedback for this generation without waiting for presents.
    ///
    /// Feedback is bounded. When the presentation engine is slow to report, new presents can
    /// omit feedback; if the application is slow to read it, the oldest buffered samples can
    /// be dropped. Call with `PresentOptions::collect_timing` and no target to prime timing.
    pub fn past_presentation_timing(&mut self) -> Result<Vec<PresentTimingSample>, SwapchainError> {
        if self.handle.is_null() {
            return Ok(Vec::new());
        }

        let Some(timing) = &mut self.live.timing else {
            return Ok(Vec::new());
        };
        match timing.drain(&self.surface.device, self.handle, self.live.generation) {
            Ok(samples) => Ok(samples),
            Err(err @ (vk::Result::ERROR_DEVICE_LOST | vk::Result::ERROR_SURFACE_LOST_KHR)) => {
                Err(map_swapchain_driver_error(err))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.request_recreate();

                Ok(Vec::new())
            }
            Err(err) => {
                warn!("unable to read present timing: {err}");
                self.live.timing = None;

                Ok(Vec::new())
            }
        }
    }

    /// Reads the presentation engine's current refresh period and mode, when known.
    pub fn presentation_refresh_interval(
        &self,
    ) -> Result<Option<PresentationRefresh>, SwapchainError> {
        let Some(timing) = self.live.timing.as_ref().filter(|_| !self.handle.is_null()) else {
            return Ok(None);
        };

        match timing.refresh(&self.surface.device, self.handle) {
            Ok(refresh) => Ok(refresh),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(None),
            Err(err) => Err(map_swapchain_driver_error(err)),
        }
    }

    /// Sleeps before the next application-rendered frame when NVIDIA low latency is enabled.
    ///
    /// The timeline wait uses `timeout_ns`. A timeout leaves the signal pending and lets the
    /// caller continue; later calls reuse the pending signal until it has completed.
    pub fn latency_sleep(&mut self, timeout_ns: u64) -> Result<LatencySleepStatus, SwapchainError> {
        if self.handle.is_null() || self.recreate_pending {
            return Ok(LatencySleepStatus::Skipped);
        }

        if let Some(latency) = &mut self.live.low_latency {
            return latency.sleep(self.handle, timeout_ns);
        }

        Ok(LatencySleepStatus::Skipped)
    }

    fn supported_surface_usage(
        device: &Device,
        surface_format: vk::Format,
        surface_capabilities: vk::ImageUsageFlags,
    ) -> Result<vk::ImageUsageFlags, DriverError> {
        let image_usage = surface_capabilities & !vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;

        if image_usage.is_empty() {
            warn!("surface reports no supported swapchain image usage");

            return Err(DriverError::Unsupported);
        }

        if device
            .physical
            .image_format_properties(
                surface_format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                image_usage,
                vk::ImageCreateFlags::empty(),
            )
            .inspect_err(|err| {
                warn!(
                    "unable to get image format properties: {:?} {:?} {err}",
                    surface_format, image_usage
                )
            })?
            .is_none()
        {
            warn!(
                "unsupported swapchain image usage combination: {:?} {:?}",
                surface_format, image_usage
            );

            return Err(DriverError::Unsupported);
        }

        Ok(image_usage)
    }

    fn validate_present_info(
        &self,
        image: &SwapchainImage,
        queue: QueueAddress,
    ) -> Result<(), PresentFailure> {
        if self.handle.is_null() {
            return Err(PresentFailure::OutOfDate);
        }

        let acquired = self.live.images.get(image.index as usize);
        if image.generation() != self.generation() || !matches!(acquired, Some(None)) {
            return Err(PresentFailure::Driver(DriverError::InvalidData));
        }

        if !self
            .queue_signals
            .families
            .get(queue.family_index as usize)
            .is_some_and(|family| (queue.queue_index as usize) < family.queue_signals.len())
        {
            return Err(PresentFailure::Driver(DriverError::InvalidData));
        }

        Ok(())
    }

    /// Waits on the specific accepted presentation; `timeout` is in nanoseconds and zero polls.
    ///
    /// The ID can be retained across image reuse. Waiting on an ID from a different generation
    /// returns [`PresentWaitStatus::OutOfDate`] without calling Vulkan. Timing-only IDs cannot
    /// be waited on.
    pub fn wait_for_present(
        &mut self,
        present_id: PresentId,
        timeout: u64,
    ) -> Result<PresentWaitStatus, SwapchainError> {
        if self.handle.is_null() || present_id.generation != self.generation() {
            return Ok(PresentWaitStatus::OutOfDate);
        }

        let Some(backend) = present_id.wait else {
            return Err(DriverError::Unsupported.into());
        };
        match self
            .live
            .wait_for_present_id(&self.surface.device, backend, present_id.id, timeout)
        {
            Ok(()) => Ok(PresentWaitStatus::Complete),
            Err(SwapchainError::NotReady | SwapchainError::FullScreenExclusiveModeLost) => {
                self.recreate_pending = true;

                Ok(PresentWaitStatus::OutOfDate)
            }
            Err(SwapchainError::Timeout) => Ok(PresentWaitStatus::Timeout),
            Err(err) => Err(err),
        }
    }

    /// Waits for a previously queued present on `image_idx` from the live swapchain to complete.
    ///
    /// This does not search retired swapchain handles after recreation. Callers that may span
    /// recreation should retire their own pending image references before acquiring again.
    ///
    /// # Safety
    ///
    /// Callers must ensure that `image_idx` refers to an image acquired from this swapchain and
    /// that waiting for the associated present is valid for the current lifetime of the swapchain.
    pub unsafe fn wait_for_present_image(
        &mut self,
        image_idx: u32,
        timeout: u64,
    ) -> Result<(), SwapchainError> {
        if self.handle.is_null() {
            return Err(SwapchainError::NotReady);
        }

        self.live
            .wait_for_present_idx(&self.surface.device, image_idx, timeout)
    }

    /// Waits for all queue markers and, where possible, outstanding presents on the live swapchain.
    ///
    /// When presentation completion is unavailable (for example, on an invalidated swapchain),
    /// queue idle is a best-effort shutdown fallback. It does not prove that the presentation
    /// engine released its resources. For pacing, wait on an individual [`PresentId`] instead.
    pub fn wait_for_pending_presents(&mut self) -> Result<(), SwapchainError> {
        self.wait_for_pending_presents_with_timeout(self.info.present_timeout, false)
    }

    /// Drains queue work before destroying the swapchain.
    ///
    /// The presentation engine can defer the last image indefinitely for an occluded window.
    /// Bound the wait for present IDs; on timeout, wait for queue idle instead. Queue idle alone
    /// does not establish scanout completion.
    pub fn drain_for_shutdown(&mut self) -> Result<(), SwapchainError> {
        self.wait_for_pending_presents_with_timeout(
            self.info.present_timeout.min(SHUTDOWN_PRESENT_TIMEOUT_NS),
            true,
        )
    }

    fn wait_for_pending_presents_with_timeout(
        &mut self,
        timeout: u64,
        shutting_down: bool,
    ) -> Result<(), SwapchainError> {
        self.queue_signals
            .wait_for_and_reset_all(&self.surface.device, || u64::MAX)?;
        self.retired.poll(None)?;

        let can_wait = self.supports_present_wait();
        let mut wait_all = !can_wait || !self.retired.handles.is_empty();
        if can_wait
            && self
                .queue_signals
                .families
                .iter()
                .flat_map(|family| family.queue_signals.iter())
                .any(|signal| signal.present_pending)
        {
            match self
                .live
                .wait_for_all_presents(&self.surface.device, timeout)
            {
                Ok(()) => {}
                Err(
                    SwapchainError::NotReady
                    | SwapchainError::FullScreenExclusiveModeLost
                    | SwapchainError::SurfaceLost,
                ) => {
                    // This generation can no longer be paced with present IDs. Preserve the
                    // acquire guard if the caller invokes this wait outside recreation.
                    self.recreate_pending = true;
                    wait_all = true;
                }
                Err(SwapchainError::Timeout) if shutting_down => {
                    debug!("final present wait timed out; waiting for present queues to idle");
                    wait_all = true;
                }
                Err(err) => return Err(err),
            }
        }

        self.queue_signals
            .retire_presents(&self.surface.device, wait_all)?;

        Ok(())
    }
}

impl Drop for Swapchain {
    #[profiling::function]
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        if let Err(err) = self.drain_for_shutdown() {
            // Drop is best-effort shutdown. At this point there is no recoverable path for the
            // public owner, so log the failed wait and still release the Vulkan handle.
            warn!("unable to wait for live swapchain presents: {err:?}");
            let _ = self
                .queue_signals
                .retire_presents(&self.surface.device, true);
        }

        // With no further replacement or swapchain-maintenance present fences, there is no
        // portable WSI completion check for outstanding retired swapchains at shutdown.
        // These fences only drain outstanding acquire signals.
        self.retired.replacement_acquires.clear();
        self.live.low_latency = None;
        self.live.images.fill_with(|| None);
        self.retired.handles.clear();
        self.live.handle.destroy();
        self.handle = vk::SwapchainKHR::null();
    }
}

impl Eq for Swapchain {}

impl PartialEq for Swapchain {
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

/// Describes the condition of a swapchain.
#[derive(Clone, Copy, Debug)]
pub enum SwapchainError {
    /// This frame is lost but more may be acquired later.
    DeviceLost,

    /// Recoverable driver error.
    Driver(DriverError),

    /// Exclusive full-screen ownership was lost and the swapchain should be recreated.
    FullScreenExclusiveModeLost,

    /// No image is currently available, but a future acquire may succeed.
    NotReady,

    /// The surface was lost and must be recreated, which includes any operating system window.
    SurfaceLost,

    /// No image was acquired before the configured acquire timeout elapsed.
    Timeout,
}

impl From<DriverError> for SwapchainError {
    fn from(err: DriverError) -> Self {
        match err {
            DriverError::InvalidData => Self::DeviceLost,
            err => Self::Driver(err),
        }
    }
}

#[derive(Debug)]
struct SwapchainHandle {
    device: Device,
    handle: vk::SwapchainKHR,
}

impl SwapchainHandle {
    fn new(device: &Device, handle: vk::SwapchainKHR) -> Self {
        Self {
            device: device.clone(),
            handle,
        }
    }

    fn destroy(&mut self) {
        Self::destroy_raw(&self.device, &mut self.handle);
    }

    fn destroy_raw(device: &Device, handle: &mut vk::SwapchainKHR) {
        if handle.is_null() {
            return;
        }

        unsafe {
            Device::expect_vk_khr_swapchain(device).destroy_swapchain(*handle, None);
        }

        *handle = vk::SwapchainKHR::null();
    }

    fn raw(&self) -> vk::SwapchainKHR {
        self.handle
    }

    fn take(&mut self) -> Self {
        Self::new(&self.device, std::mem::take(&mut self.handle))
    }
}

impl Drop for SwapchainHandle {
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        self.destroy();
    }
}

/// Identifies one live swapchain allocation, independently of its Vulkan handle.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SwapchainGeneration(u64);

impl SwapchainGeneration {
    fn next() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);

        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// An opaque type representing a swapchain image.
///
/// A swapchain accepts only images acquired from its current generation.
#[derive(Debug)]
#[read_only::embed]
pub struct SwapchainImage {
    #[readonly]
    pub(self) image: Image,

    /// The swapchain image index.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub index: u32,

    /// Whether the swapchain was suboptimal when this image was acquired.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub suboptimal: bool,

    #[readonly]
    pub(self) generation: SwapchainGeneration,
}

impl SwapchainImage {
    #[cfg(test)]
    pub(crate) fn from_raw(
        device: &Device,
        handle: vk::Image,
        info: impl Into<ImageInfo>,
        index: u32,
    ) -> Self {
        Self {
            read_only: ReadOnlySwapchainImage {
                image: unsafe { Image::from_raw(device, handle, info) },
                index,
                suboptimal: false,

                generation: SwapchainGeneration::next(),
            },
        }
    }

    /// Identifies the swapchain allocation from which this image was acquired.
    pub fn generation(&self) -> SwapchainGeneration {
        self.generation
    }

    /// Creates an acquired wrapper for the same native swapchain image.
    ///
    /// # Safety
    ///
    /// The caller must ensure the Vulkan image handle remains valid for the lifetime of the
    /// returned image. This should only be called for images owned by a live swapchain, and each
    /// detached wrapper must be used according to the swapchain image acquire/present lifecycle.
    pub unsafe fn to_detached(&self) -> Self {
        Self {
            read_only: ReadOnlySwapchainImage {
                image: unsafe { self.image.to_detached() },
                index: self.index,
                suboptimal: self.suboptimal,

                generation: self.generation,
            },
        }
    }
}

impl Deref for ReadOnlySwapchainImage {
    type Target = Image;

    fn deref(&self) -> &Self::Target {
        &self.image
    }
}

/// Information used to create a [`Swapchain`] instance.
#[derive(Builder, Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[builder(
    build_fn(private, name = "fallible_build"),
    derive(Clone, Copy, Debug),
    pattern = "owned"
)]
pub struct SwapchainInfo {
    /// Timeout in nanoseconds used when acquiring the next image.
    ///
    /// Do not use `u64::MAX` on surfaces where acquire forward progress cannot be guaranteed.
    #[builder(default = "u64::MAX")]
    pub acquire_timeout: u64,

    /// Alpha compositing mode used by the presentation engine.
    #[builder(default = vk::CompositeAlphaFlagsKHR::OPAQUE)]
    pub composite_alpha: vk::CompositeAlphaFlagsKHR,

    /// Whether to clip pixels obscured by other windows on the native surface.
    #[builder(default = "true")]
    pub clipped: bool,

    /// The initial height of the surface.
    #[builder(default)]
    pub height: u32,

    /// The requested number of array layers for each swapchain image.
    #[builder(default = "1")]
    pub image_array_layers: u32,

    /// Sharing mode used for swapchain images.
    #[builder(default = vk::SharingMode::EXCLUSIVE)]
    pub image_sharing_mode: vk::SharingMode,

    /// Requests NVIDIA low-latency sleep and markers when supported.
    #[builder(default)]
    pub low_latency: bool,

    /// The minimum number of presentable images that the application needs.
    #[builder(default = "2")]
    pub min_image_count: u32,

    /// Transform applied to presented images.
    #[builder(default = vk::SurfaceTransformFlagsKHR::IDENTITY)]
    pub pre_transform: vk::SurfaceTransformFlagsKHR,

    /// `vk::PresentModeKHR` determines timing and queueing with which frames are displayed.
    #[builder(default = vk::PresentModeKHR::IMMEDIATE)]
    pub present_mode: vk::PresentModeKHR,

    /// Timeout in nanoseconds used when presenting an image.
    #[builder(default = "u64::MAX")]
    pub present_timeout: u64,

    /// Requests absolute timing and asynchronous timing feedback when supported.
    #[builder(default)]
    pub present_timing: bool,

    /// The format and color space of the surface.
    #[builder(default)]
    pub surface: vk::SurfaceFormatKHR,

    /// The initial width of the surface.
    #[builder(default)]
    pub width: u32,
}

impl SwapchainInfo {
    /// Specifies a default swapchain with the given `width`, `height` and `format` values.
    #[inline(always)]
    pub fn new(width: u32, height: u32, surface: vk::SurfaceFormatKHR) -> SwapchainInfo {
        Self {
            acquire_timeout: u64::MAX,
            clipped: true,
            composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            height,
            image_array_layers: 1,
            image_sharing_mode: vk::SharingMode::EXCLUSIVE,
            low_latency: false,
            min_image_count: 2,
            pre_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
            present_mode: vk::PresentModeKHR::IMMEDIATE,
            present_timeout: u64::MAX,
            present_timing: false,
            surface,
            width,
        }
    }

    /// Creates a default `SwapchainInfoBuilder`.
    pub fn builder() -> SwapchainInfoBuilder {
        Default::default()
    }

    /// Converts a `SwapchainInfo` into a `SwapchainInfoBuilder`.
    pub fn into_builder(self) -> SwapchainInfoBuilder {
        let Self {
            acquire_timeout,
            clipped,
            composite_alpha,
            height,
            image_array_layers,
            image_sharing_mode,
            low_latency,
            min_image_count,
            pre_transform,
            present_mode,
            present_timeout,
            present_timing,
            surface,
            width,
        } = self;

        let acquire_timeout = Some(acquire_timeout);
        let clipped = Some(clipped);
        let composite_alpha = Some(composite_alpha);
        let height = Some(height);
        let image_array_layers = Some(image_array_layers);
        let image_sharing_mode = Some(image_sharing_mode);
        let low_latency = Some(low_latency);
        let min_image_count = Some(min_image_count);
        let pre_transform = Some(pre_transform);
        let present_mode = Some(present_mode);
        let present_timeout = Some(present_timeout);
        let present_timing = Some(present_timing);
        let surface = Some(surface);
        let width = Some(width);

        SwapchainInfoBuilder {
            acquire_timeout,
            clipped,
            composite_alpha,
            height,
            image_array_layers,
            image_sharing_mode,
            low_latency,
            min_image_count,
            pre_transform,
            present_mode,
            present_timeout,
            present_timing,
            surface,
            width,
        }
    }
}

impl From<SwapchainInfoBuilder> for SwapchainInfo {
    fn from(info: SwapchainInfoBuilder) -> Self {
        info.build()
    }
}

impl From<EffectiveSwapchainInfo> for SwapchainInfo {
    fn from(info: EffectiveSwapchainInfo) -> Self {
        let EffectiveSwapchainInfo {
            acquire_timeout,
            clipped,
            composite_alpha,
            height,
            image_array_layers,
            image_count: _,
            image_sharing_mode,
            low_latency,
            min_image_count,
            pre_transform,
            present_mode,
            present_timeout,
            present_timing,
            surface,
            width,
        } = info;

        Self {
            acquire_timeout,
            clipped,
            composite_alpha,
            height,
            image_array_layers,
            image_sharing_mode,
            low_latency,
            min_image_count,
            pre_transform,
            present_mode,
            present_timeout,
            present_timing,
            surface,
            width,
        }
    }
}

impl SwapchainInfoBuilder {
    /// Builds a new `SwapchainInfo`.
    #[inline(always)]
    pub fn build(self) -> SwapchainInfo {
        self.fallible_build().expect("all fields have defaults")
    }
}

#[derive(Debug)]
struct SwapchainState {
    acquired_image_count: u32,
    generation: SwapchainGeneration,
    handle: SwapchainHandle,
    has_present_operations: bool,
    images: Box<[Option<Image>]>,
    low_latency: Option<LowLatency>,
    replacement_confirmed: bool,
    retirement: PresentRetirement,
    surface_min_image_count: u32,
    timing: Option<PresentationTiming>,
}

impl SwapchainState {
    fn handle(&self) -> vk::SwapchainKHR {
        self.handle.raw()
    }

    fn wait_for_all_presents(
        &mut self,
        device: &Device,
        timeout: u64,
    ) -> Result<(), SwapchainError> {
        let started = (timeout != 0 && timeout != u64::MAX).then(Instant::now);
        for backend in [PresentWaitBackend::Legacy, PresentWaitBackend::Wait2] {
            let id = self
                .retirement
                .image_presents
                .iter()
                .flatten()
                .filter(|present| present.wait == Some(backend))
                .map(|present| present.id)
                .max();
            if let Some(id) = id {
                let remaining = started.map_or(timeout, |started| {
                    Duration::from_nanos(timeout)
                        .saturating_sub(started.elapsed())
                        .as_nanos() as u64
                });
                trace!("waiting for final {backend:?} present id={id} timeout_ns={remaining}");
                self.wait_for_present_id(device, backend, id, remaining)?;
            }
        }

        Ok(())
    }

    fn wait_for_present_id(
        &mut self,
        device: &Device,
        backend: PresentWaitBackend,
        present_id: u64,
        timeout: u64,
    ) -> Result<(), SwapchainError> {
        let completed = self.retirement.completed_present_ids[backend as usize];
        if present_id > completed {
            unsafe {
                Self::wait_for_present(device, self.handle(), backend, present_id, timeout)?;
            }
            self.retirement.completed_present_ids[backend as usize] = present_id;
        }

        Ok(())
    }

    unsafe fn wait_for_present(
        device: &Device,
        swapchain: vk::SwapchainKHR,
        backend: PresentWaitBackend,
        present_id: u64,
        timeout: u64,
    ) -> Result<(), SwapchainError> {
        let result = match backend {
            PresentWaitBackend::Legacy => unsafe {
                Device::expect_vk_khr_present_wait(device)
                    .wait_for_present(swapchain, present_id, timeout)
            },
            PresentWaitBackend::Wait2 => {
                let wait = Device::present_wait2(device).expect("missing VK_KHR_present_wait2");
                let info = raw::PresentWait2InfoKHR {
                    present_id,
                    timeout,
                    ..Default::default()
                };
                let result = unsafe {
                    wait(
                        wsi::device_handle(device),
                        wsi::swapchain_handle(swapchain),
                        &info,
                    )
                };

                wsi::result(result).result()
            }
        };
        match result {
            Ok(()) | Err(vk::Result::SUBOPTIMAL_KHR) => Ok(()),
            Err(vk::Result::TIMEOUT) => Err(SwapchainError::Timeout),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Err(SwapchainError::NotReady),
            Err(vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                Err(SwapchainError::FullScreenExclusiveModeLost)
            }
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => Err(SwapchainError::SurfaceLost),
            Err(vk::Result::ERROR_DEVICE_LOST) => Err(SwapchainError::DeviceLost),
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                Err(DriverError::OutOfMemory.into())
            }
            Err(err) => {
                warn!("unable to wait for present: {err}");

                Err(DriverError::Unsupported.into())
            }
        }
    }

    fn create_info(
        surface: &Surface,
        mut requested_info: SwapchainInfo,
    ) -> Result<(vk::SwapchainCreateInfoKHR<'static>, u32), SwapchainError> {
        let device = &surface.device;
        let surface_caps = unsafe {
            Device::expect_vk_khr_surface(device)
                .get_physical_device_surface_capabilities(device.physical.handle, surface.handle)
        }
        .map_err(|err| {
            warn!("unable to get surface capabilities: {err}");

            map_swapchain_driver_error(err)
        })?;

        {
            let composite_alpha = Surface::composite_alpha_or_default(
                surface_caps.supported_composite_alpha,
                requested_info.composite_alpha,
            );
            if requested_info.composite_alpha != composite_alpha {
                warn!(
                    "requested composite alpha unsupported: {:?}; falling back to {:?}",
                    requested_info.composite_alpha, composite_alpha
                );

                requested_info.composite_alpha = composite_alpha;
            }
        }

        {
            let image_array_layers = requested_info
                .image_array_layers
                .clamp(1, surface_caps.max_image_array_layers);
            if requested_info.image_array_layers != image_array_layers {
                warn!(
                    "requested image array layers unsupported: {}; falling back to {}",
                    requested_info.image_array_layers, image_array_layers
                );

                requested_info.image_array_layers = image_array_layers;
            }
        }

        {
            if requested_info.image_sharing_mode == vk::SharingMode::CONCURRENT
                && device.physical.queue_families.len() < 2
            {
                warn!(
                    "requested concurrent image sharing with one queue family; falling back to exclusive"
                );

                requested_info.image_sharing_mode = vk::SharingMode::EXCLUSIVE;
            }
        }

        {
            requested_info.min_image_count =
                Swapchain::clamp_min_image_count(requested_info.min_image_count, surface_caps);
        }

        {
            if !surface_caps
                .supported_transforms
                .contains(requested_info.pre_transform)
            {
                warn!(
                    "requested pre-transform unsupported: {:?}; falling back to {:?}",
                    requested_info.pre_transform, surface_caps.current_transform
                );

                requested_info.pre_transform = surface_caps.current_transform;
            }
        }

        {
            let present_modes = surface.present_modes_vk().map_err(|err| {
                warn!("unable to get present modes: {err}");

                map_swapchain_driver_error(err)
            })?;
            if !present_modes.contains(&requested_info.present_mode) {
                warn!(
                    "requested present mode unsupported: {:?}; falling back to FIFO",
                    requested_info.present_mode
                );

                requested_info.present_mode = vk::PresentModeKHR::FIFO;
            }
        }

        {
            // TODO: There is special handling for the MAX case we're not doing (read specs)
            if surface_caps.current_extent.width == u32::MAX
                && surface_caps.current_extent.height == u32::MAX
            {
                requested_info.width = requested_info.width.clamp(
                    surface_caps.min_image_extent.width,
                    surface_caps.max_image_extent.width,
                );
                requested_info.height = requested_info.height.clamp(
                    surface_caps.min_image_extent.height,
                    surface_caps.max_image_extent.height,
                );
            } else {
                requested_info.width = surface_caps.current_extent.width;
                requested_info.height = surface_caps.current_extent.height;
            }

            if requested_info.width == 0 || requested_info.height == 0 {
                warn!(
                    "invalid surface extent: computed {}x{}",
                    requested_info.width, requested_info.height
                );

                return Err(SwapchainError::NotReady);
            }
        }

        let image_extent = vk::Extent2D {
            width: requested_info.width,
            height: requested_info.height,
        };
        let image_usage = Swapchain::supported_surface_usage(
            device,
            requested_info.surface.format,
            surface_caps.supported_usage_flags,
        )?;

        let swapchain_create_info = vk::SwapchainCreateInfoKHR::default()
            .clipped(requested_info.clipped)
            .composite_alpha(requested_info.composite_alpha)
            .image_color_space(requested_info.surface.color_space)
            .image_extent(image_extent)
            .image_format(requested_info.surface.format)
            .image_sharing_mode(requested_info.image_sharing_mode)
            .image_usage(image_usage)
            .min_image_count(requested_info.min_image_count)
            .pre_transform(requested_info.pre_transform)
            .present_mode(requested_info.present_mode)
            .image_array_layers(requested_info.image_array_layers)
            .surface(surface.handle);

        Ok((swapchain_create_info, surface_caps.min_image_count))
    }

    fn create(
        surface: &Surface,
        create: &vk::SwapchainCreateInfoKHR<'_>,
        surface_min_image_count: u32,
        requested_info: SwapchainInfo,
        old_swapchain: vk::SwapchainKHR,
        timing_queue_failed: bool,
    ) -> Result<(Self, EffectiveSwapchainInfo), SwapchainError> {
        let device = &surface.device;
        let mut create = create.old_swapchain(old_swapchain);
        let queue_family_indices = matches!(create.image_sharing_mode, vk::SharingMode::CONCURRENT)
            .then(|| (0..device.physical.queue_families.len() as u32).collect::<Box<_>>());

        if let Some(queue_family_indices) = &queue_family_indices {
            create = create.queue_family_indices(queue_family_indices);
        }

        let timed_mode = matches!(
            create.present_mode,
            vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED | FIFO_LATEST_READY
        );
        let support = surface
            .presentation_support(
                requested_info.present_timing && !timing_queue_failed && timed_mode,
                requested_info.low_latency,
            )
            .unwrap_or_else(|err| {
                warn!("unable to get optional surface presentation capabilities: {err}");

                Default::default()
            });
        let timing_stage = PresentTimingStage::nearest(support.timing_stages);
        let mut flags = raw::SwapchainCreateFlagsKHR::empty();
        if support.id2 {
            flags |= raw::SwapchainCreateFlagsKHR::PRESENT_ID_2;
        }

        if support.wait2 {
            flags |= raw::SwapchainCreateFlagsKHR::PRESENT_WAIT_2;
        }

        if timing_stage.is_some() {
            flags |= raw::SwapchainCreateFlagsKHR::PRESENT_TIMING_EXT;
        }
        create.flags |= vk::SwapchainCreateFlagsKHR::from_raw(flags.bits());

        let enable_low_latency = support.latency_modes.contains(&create.present_mode);
        if requested_info.low_latency && !enable_low_latency {
            debug!(
                "nvidia low latency unavailable for {:?} presentation",
                create.present_mode
            );
        }

        let mut latency_create =
            vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
        if enable_low_latency {
            create = create.push_next(&mut latency_create);
        }

        let vk_khr_swapchain = Device::expect_vk_khr_swapchain(device);
        let mut handle = unsafe {
            vk_khr_swapchain
                .create_swapchain(&create, None)
                .map_err(|err| {
                    warn!("unable to create swapchain: {err}");

                    map_swapchain_driver_error(err)
                })?
        };
        let images = unsafe {
            vk_khr_swapchain
                .get_swapchain_images(handle)
                .map_err(|err| {
                    SwapchainHandle::destroy_raw(device, &mut handle);

                    warn!("unable to get swapchain images: {err}");

                    map_swapchain_driver_error(err)
                })?
        };

        let vk::Extent2D { height, width } = create.image_extent;
        let image_format = create.image_format;
        let image_array_layers = create.image_array_layers;
        let image_usage = create.image_usage;

        let images = {
            let image_info = ImageInfo::image_2d_array(
                width,
                height,
                image_array_layers,
                image_format,
                image_usage,
            );

            images
                .into_iter()
                .enumerate()
                .map(|(idx, image)| {
                    let index = idx as u32;
                    let image = unsafe { Image::from_raw(device, image, image_info) };

                    image.set_debug_name(format!("swapchain{index}"));

                    Some(image)
                })
                .collect::<Box<_>>()
        };

        let image_count = images.len() as _;
        let retirement = PresentRetirement::new(
            image_count as _,
            support.id2,
            support.wait2,
            device.physical.vk_khr_present_wait.is_some(),
        );
        let timing = timing_stage.and_then(|stage| {
            match PresentationTiming::create(device, handle, stage, retirement.wait_backend(true)) {
                Ok(timing) => Some(timing),
                Err(err) => {
                    warn!("unable to initialize swapchain present timing: {err}");

                    None
                }
            }
        });
        let low_latency = enable_low_latency
            .then(|| LowLatency::create(device, handle))
            .and_then(|latency| match latency {
                Ok(latency) => {
                    info!(
                        "nvidia low latency enabled for {:?} presentation",
                        create.present_mode
                    );
                    Some(latency)
                }
                Err(err) => {
                    warn!("unable to enable low latency on swapchain: {err}");

                    None
                }
            });

        let info = {
            let SwapchainInfo {
                acquire_timeout,
                clipped,
                image_array_layers,
                present_timeout,
                present_timing,
                surface,
                ..
            } = requested_info;
            let vk::SwapchainCreateInfoKHR {
                composite_alpha,
                image_sharing_mode,
                min_image_count,
                pre_transform,
                present_mode,
                ..
            } = create;

            EffectiveSwapchainInfo {
                acquire_timeout,
                clipped,
                composite_alpha,
                height,
                image_array_layers,
                image_count,
                image_sharing_mode,
                low_latency: low_latency.is_some(),
                min_image_count,
                pre_transform,
                present_mode,
                present_timeout,
                present_timing,
                surface,
                width,
            }
        };

        info!(
            "swapchain {}x{} {:?}x{image_count} {:?} {image_usage:#?}",
            info.width, info.height, info.present_mode, info.surface.format,
        );

        Ok((
            Self {
                acquired_image_count: 0,
                generation: SwapchainGeneration::next(),
                handle: SwapchainHandle::new(device, handle),
                has_present_operations: false,
                images,
                low_latency,
                replacement_confirmed: false,
                retirement,
                surface_min_image_count,
                timing,
            },
            info,
        ))
    }

    fn acquire_next_image(
        &mut self,
        device: &Device,
        acquired: vk::Semaphore,
        fence: vk::Fence,
        timeout: u64,
    ) -> Result<SwapchainImage, AcquireImageError> {
        let res = unsafe {
            Device::expect_vk_khr_swapchain(device)
                .acquire_next_image(self.handle(), timeout, acquired, fence)
                .map_err(|err| match err {
                    vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => {
                        SwapchainError::FullScreenExclusiveModeLost.into()
                    }
                    vk::Result::ERROR_OUT_OF_DATE_KHR => AcquireImageError::OutOfDate,
                    vk::Result::NOT_READY => SwapchainError::NotReady.into(),
                    vk::Result::TIMEOUT => SwapchainError::Timeout.into(),
                    vk::Result::ERROR_DEVICE_LOST => SwapchainError::DeviceLost.into(),
                    vk::Result::ERROR_SURFACE_LOST_KHR => SwapchainError::SurfaceLost.into(),
                    err => map_swapchain_driver_error(err).into(),
                })
        };

        if let Err(err) = res {
            use {AcquireImageError::*, Level::*, SwapchainError::*};

            let level = match err {
                OutOfDate | Swapchain(NotReady | Timeout) => Debug,
                Swapchain(DeviceLost | SurfaceLost) => Warn,
                _ => Error,
            };

            log!(level, "unable to acquire image: {err:?}");
        }

        let (index, suboptimal) = res?;

        if suboptimal {
            debug!("acquired image is suboptimal");
        }

        let image = self
            .images
            .get_mut(index as usize)
            .map(|image| image.take().expect("expected available image"))
            .expect("expected image");
        self.acquired_image_count += 1;

        let swapchain_image = SwapchainImage {
            read_only: ReadOnlySwapchainImage {
                image,
                index,
                suboptimal,

                generation: self.generation,
            },
        };

        Ok(swapchain_image)
    }

    fn return_image(&mut self, image: SwapchainImage) {
        let ReadOnlySwapchainImage { image, index, .. } = image.read_only;
        let entry = &mut self.images[index as usize];
        debug_assert!(entry.is_none());
        // Reset graph access tracking on reacquire; the acquire semaphore protects the previous
        // presentation and this image's contents need not be preserved.
        *entry = Some(unsafe { image.to_detached() });
        self.acquired_image_count -= 1;
    }

    fn mark_present_queued(&mut self, index: u32, present: QueuedPresent) {
        // The new present waits on rendering, which waits on acquisition of this image and
        // therefore follows its previous presentation. Failed presents leave the old ID intact.
        self.retirement.image_presents[index as usize] = Some(present);
    }

    fn wait_for_present_idx(
        &mut self,
        device: &Device,
        image_idx: u32,
        timeout: u64,
    ) -> Result<(), SwapchainError> {
        let Some(QueuedPresent {
            id,
            wait: Some(backend),
        }) = self.retirement.queued_present(image_idx)
        else {
            return Ok(());
        };

        self.wait_for_present_id(device, backend, id, timeout)
    }
}

#[cfg(test)]
mod test {
    use super::*;

    type Info = SwapchainInfo;
    type Builder = SwapchainInfoBuilder;
    type EffectiveInfo = EffectiveSwapchainInfo;

    #[test]
    fn consecutive_retirements_require_a_later_completed_replacement() {
        let first = SwapchainGeneration::next();
        let second = SwapchainGeneration::next();
        let third = SwapchainGeneration::next();
        let fourth = SwapchainGeneration::next();

        // Three generations were retired before a replacement acquired a presented image.
        let mut retired = vec![(first, ()), (second, ()), (third, ())];
        release_replaced_generations(&mut retired, second);
        assert_eq!(retired, [(second, ()), (third, ())]);
        release_replaced_generations(&mut retired, first);
        assert_eq!(retired, [(second, ()), (third, ())]);
        release_replaced_generations(&mut retired, fourth);
        assert!(retired.is_empty());
    }

    #[test]
    fn replacement_requires_a_reacquire_of_a_presented_image_even_without_present_ids() {
        let mut presents = PresentRetirement::new(2, false, false, false);
        assert!(!presents.proves_replacement(0, false));

        // This image was successfully presented without VK_KHR_present_wait.
        presents.image_presents[0] = Some(QueuedPresent::default());
        assert_eq!(presents.queued_present(0).unwrap().id, 0);
        assert!(presents.proves_replacement(0, false));
        assert!(!presents.proves_replacement(0, true));
        assert!(!presents.proves_replacement(1, false));
    }

    #[test]
    pub fn swapchain_info() {
        let info = Info::new(20, 24, vk::SurfaceFormatKHR::default());
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn swapchain_info_builder() {
        let info = Info::new(23, 64, vk::SurfaceFormatKHR::default());
        let builder = Builder::default()
            .width(23)
            .height(64)
            .surface(vk::SurfaceFormatKHR::default())
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn swapchain_info_builder_defaults() {
        assert_eq!(
            Builder::default().build(),
            Info::new(0, 0, vk::SurfaceFormatKHR::default())
        );
    }

    #[test]
    pub fn effective_swapchain_info_round_trips_to_requested_info() {
        let info = EffectiveInfo {
            acquire_timeout: 42,
            clipped: false,
            composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            height: 123,
            image_array_layers: 2,
            image_count: 7,
            image_sharing_mode: vk::SharingMode::CONCURRENT,
            low_latency: true,
            min_image_count: 3,
            pre_transform: vk::SurfaceTransformFlagsKHR::ROTATE_90,
            present_mode: vk::PresentModeKHR::FIFO,
            present_timeout: 999,
            present_timing: true,
            surface: vk::SurfaceFormatKHR::default()
                .format(vk::Format::B8G8R8A8_UNORM)
                .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
            width: 456,
        };

        assert_eq!(
            info.into_requested_info(),
            Info {
                acquire_timeout: 42,
                clipped: false,
                composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                height: 123,
                image_array_layers: 2,
                image_sharing_mode: vk::SharingMode::CONCURRENT,
                low_latency: true,
                min_image_count: 3,
                pre_transform: vk::SurfaceTransformFlagsKHR::ROTATE_90,
                present_mode: vk::PresentModeKHR::FIFO,
                present_timeout: 999,
                present_timing: true,
                surface: vk::SurfaceFormatKHR::default()
                    .format(vk::Format::B8G8R8A8_UNORM)
                    .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
                width: 456,
            }
        );
    }
}
