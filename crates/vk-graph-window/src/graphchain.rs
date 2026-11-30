//! Window graphchain creation, acquisition, and presentation helpers.

pub use vk_graph::driver::swapchain::{
    LatencySleepStatus, PresentError, PresentFailure, PresentId, PresentOptions, PresentResult,
    PresentTimingSample, PresentTimingStage, PresentWaitStatus, PresentationRefresh,
    SwapchainGeneration,
};

use {
    derive_builder::Builder,
    log::{Level, log_enabled, trace, warn},
    std::{
        error::Error,
        fmt::{Debug, Formatter},
        ops::Deref,
        slice,
        thread::panicking,
        time::{Duration, Instant},
    },
    vk_graph::{
        Graph,
        driver::{
            DriverError,
            ash::vk,
            cmd_buf::{CommandBuffer, CommandBufferInfo},
            device::Device,
            fence::Fence,
            surface::Surface,
            swapchain::{
                PresentInfo, Swapchain, SwapchainError, SwapchainImage, SwapchainInfo,
                SwapchainInfoBuilder,
            },
        },
        node::SwapchainImageNode,
        pool::{Pool, SubmissionPool},
        submission::{
            QueueSubmitInfo, RecordSelection, SemaphoreSubmitInfo, Submission, TimestampQueryPool,
        },
    },
};

/// A physical display interface.
#[read_only::embed]
pub struct Graphchain {
    acquired_count: usize,
    frame_idx: usize,
    frames: Vec<FrameSlot>,
    image_frames: Vec<usize>,
    last_present_queue_index: u32,
    requested_info: GraphchainInfo,
    rendered: PerImageSemaphore,

    /// Effective runtime information for the live graphchain.
    ///
    /// Calls to [`set_info`](Self::set_info) update the requested configuration. This field is
    /// updated when an acquire recreates the swapchain.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub info: EffectiveGraphchainInfo,

    /// The driver swapchain backing this graphchain.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub swapchain: Swapchain,
}

impl Deref for ReadOnlyGraphchain {
    type Target = Swapchain;

    fn deref(&self) -> &Self::Target {
        &self.swapchain
    }
}

impl Graphchain {
    /// Constructs a new `Graphchain` object.
    pub fn new(surface: Surface, info: impl Into<GraphchainInfo>) -> Result<Self, DriverError> {
        let mut info = info.into();

        // Frame capacity must always be able to cover at least the requested minimum image count.
        info.frame_capacity = info
            .frame_capacity
            .max(info.min_image_count as usize)
            .max(1);

        let swapchain_info: SwapchainInfo = info.into();
        let swapchain = Swapchain::create(surface, swapchain_info)?;
        let physical_device = &swapchain.surface.device.physical;
        let queue_family_index = physical_device
            .queue_families
            .iter()
            .enumerate()
            .find_map(|(idx, _)| {
                swapchain
                    .surface
                    .physical_device_support(idx as u32)
                    .ok()
                    .and_then(|supported| supported.then_some(idx as u32))
            })
            .ok_or(DriverError::Unsupported)?;

        let effective_info = {
            let GraphchainInfo {
                acquire_timeout,
                clipped,
                composite_alpha,
                frame_capacity,
                height,
                low_latency: _,
                min_image_count,
                present_mode,
                present_timing,
                surface,
                width,
            } = info;

            EffectiveGraphchainInfo {
                acquire_timeout,
                clipped,
                composite_alpha,
                frame_capacity,
                frame_count: frame_capacity,
                height,
                image_count: swapchain.info.image_count as usize,
                low_latency: swapchain.info.low_latency,
                min_image_count,
                present_mode,
                present_timing,
                queue_family_index,
                surface,
                width,
            }
        };

        let mut graphchain = Self {
            acquired_count: 0,
            frame_idx: 0,
            frames: Vec::new(),
            image_frames: Vec::new(),
            last_present_queue_index: 0,
            requested_info: info,
            rendered: PerImageSemaphore::default(),
            read_only: ReadOnlyGraphchain {
                info: effective_info,
                swapchain,
            },
        };

        graphchain.refresh_effective_info();
        graphchain.ensure_frame_count()?;
        graphchain.frame_idx = graphchain.frames.len() - 1;

        Ok(graphchain)
    }

    /// Acquires the next available swapchain image for rendering.
    ///
    /// A pending recreation retires unused acquisitions. Drop their image wrappers before
    /// calling this method. For a FIFO pair use [`Self::acquire_next_image_same_generation`].
    /// The configured timeout covers WSI acquisition, present-ID waits, and fence waits during
    /// recreation. It does not bound ordinary frame-slot fence waits, queue submission, or the
    /// driver's work to create the replacement swapchain.
    pub fn acquire_next_image(&mut self) -> Result<Option<SwapchainImage>, GraphchainError> {
        let timeout = self.read_only.info.acquire_timeout;
        let started = (timeout != 0 && timeout != u64::MAX).then(Instant::now);
        let remaining_timeout = || match started {
            Some(started) => Duration::from_nanos(timeout)
                .saturating_sub(started.elapsed())
                .as_nanos() as u64,
            None => timeout,
        };

        if self.read_only.swapchain.recreate_pending {
            match self.recreate(remaining_timeout) {
                Ok(()) => {}
                Err(
                    SwapchainError::NotReady
                    | SwapchainError::Timeout
                    | SwapchainError::FullScreenExclusiveModeLost,
                ) => return Ok(None),
                Err(err) => return Err(err.into()),
            }
        }

        self.refresh_effective_info();
        self.ensure_frame_count()?;

        let frame_idx = self.next_frame_idx();
        if !self.prepare_frame(frame_idx, true)? {
            return Ok(None);
        }

        if !self.wait_for_frame_present(frame_idx, remaining_timeout())? {
            return Ok(None);
        }

        self.frame_idx = frame_idx;
        let result =
            self.acquire_frame(self.swapchain_generation(), frame_idx, remaining_timeout());
        self.rendered.collect_retired(&self.read_only.swapchain);
        result
    }

    /// Identifies the current swapchain allocation.
    pub fn swapchain_generation(&self) -> SwapchainGeneration {
        self.read_only.swapchain.generation()
    }

    /// Whether the live swapchain supports holding two images for FIFO presentation.
    ///
    /// Requires at least three images, present IDs and waits, and room to acquire a second image
    /// within the surface's forward-progress limit. FIFO Latest Ready also requires an explicit
    /// request for that mode and working absolute timing. This checks capabilities only.
    pub fn supports_paired_present(&self) -> bool {
        let swapchain = &self.read_only.swapchain;

        let supports_mode = swapchain.info.present_mode == vk::PresentModeKHR::FIFO
            || (swapchain.info.present_mode == vk::PresentModeKHR::FIFO_LATEST_READY
                && self.requested_info.present_mode == vk::PresentModeKHR::FIFO_LATEST_READY
                && self.presentation_timing_supported());

        supports_mode
            && swapchain.info.image_count >= 3
            && swapchain.supports_present_wait()
            && swapchain.can_acquire_second_image()
    }

    /// Whether a second FIFO image can be requested while the first is still held.
    ///
    /// Requires present-wait, at least three swapchain images, a spare image within the surface's
    /// forward-progress limit, and a reusable next frame slot. Polls the slot without waiting.
    /// A successful preflight does not guarantee WSI can supply the image by a deadline.
    pub fn can_acquire_second_image(
        &mut self,
        generation: SwapchainGeneration,
    ) -> Result<bool, GraphchainError> {
        let swapchain = &self.read_only.swapchain;
        if swapchain.recreate_pending
            || generation != swapchain.generation()
            || !self.supports_paired_present()
            || self.acquired_count != 1
        {
            return Ok(false);
        }

        let frame_idx = self.next_frame_idx();

        Ok(self.prepare_frame(frame_idx, false)? && self.wait_for_frame_present(frame_idx, 0)?)
    }

    /// Reserves a second image on `generation` while the first image is still held.
    ///
    /// `timeout_ns` must be finite; zero polls. No recreation or blocking frame-slot wait takes
    /// place. `None` leaves the initial acquisition intact and does not advance the slot. If an
    /// acquire or present wait reported out-of-date or exclusive ownership loss,
    /// `swapchain.recreate_pending` is set and the initial image must be retired. A timeout
    /// or unavailable slot does not set that flag.
    /// `Some(image)` may be suboptimal; either present it or retire it with
    /// [`Self::retire_acquired_images`]. The two acquisitions may be presented in either order.
    pub fn acquire_next_image_same_generation(
        &mut self,
        generation: SwapchainGeneration,
        timeout_ns: u64,
    ) -> Result<Option<SwapchainImage>, GraphchainError> {
        if timeout_ns == u64::MAX {
            return Err(DriverError::InvalidData.into());
        }

        if !self.can_acquire_second_image(generation)? {
            return Ok(None);
        }

        self.acquire_frame(generation, self.next_frame_idx(), timeout_ns)
    }

    fn next_frame_idx(&self) -> usize {
        (self.frame_idx + 1) % self.frames.len()
    }

    fn prepare_frame(&mut self, frame_idx: usize, blocking: bool) -> Result<bool, GraphchainError> {
        let frame = &mut self.frames[frame_idx];
        if frame.acquired_image.is_some() {
            return Ok(false);
        }

        if frame.fence.is_queued() {
            if blocking {
                frame.fence.wait()?;
            } else if !frame.fence.status()? {
                return Ok(false);
            }

            frame.fence.reset()?;
        }

        Ok(true)
    }

    fn wait_for_frame_present(
        &mut self,
        frame_idx: usize,
        timeout: u64,
    ) -> Result<bool, GraphchainError> {
        let frame = &mut self.frames[frame_idx];
        let Some(id) = frame.pending_present else {
            return Ok(true);
        };

        if self.read_only.swapchain.wait_for_present(id, timeout)? != PresentWaitStatus::Complete {
            return Ok(false);
        }

        frame.pending_present = None;

        Ok(true)
    }

    fn acquire_frame(
        &mut self,
        generation: SwapchainGeneration,
        frame_idx: usize,
        timeout: u64,
    ) -> Result<Option<SwapchainImage>, GraphchainError> {
        let swapchain = &mut self.read_only.swapchain;
        let frame = &mut self.frames[frame_idx];
        let swapchain_image = match swapchain.acquire_next_image_same_generation(
            generation,
            frame.swapchain_acquired,
            timeout,
        ) {
            Ok(acquired) => acquired,
            Err(
                SwapchainError::FullScreenExclusiveModeLost
                | SwapchainError::NotReady
                | SwapchainError::Timeout,
            ) => return Ok(None),
            Err(err) => return Err(err.into()),
        };

        let image_idx = swapchain_image.index as usize;
        debug_assert!(frame.acquired_image.is_none());
        frame.acquired_image = Some(swapchain_image.index);
        self.acquired_count += 1;
        self.image_frames[image_idx] = frame_idx;
        self.frame_idx = frame_idx;

        Ok(Some(swapchain_image))
    }

    fn refresh_effective_info(&mut self) {
        let swapchain_info = self.read_only.swapchain.info;
        self.read_only.info.acquire_timeout = swapchain_info.acquire_timeout;
        self.read_only.info.clipped = swapchain_info.clipped;
        self.read_only.info.composite_alpha = swapchain_info.composite_alpha;
        self.read_only.info.frame_capacity = self.requested_info.frame_capacity;
        self.read_only.info.height = swapchain_info.height;
        self.read_only.info.image_count = swapchain_info.image_count as usize;
        self.read_only.info.low_latency = swapchain_info.low_latency;
        self.read_only.info.present_mode = swapchain_info.present_mode;
        self.read_only.info.present_timing = swapchain_info.present_timing;
        self.read_only.info.surface = swapchain_info.surface;
        self.read_only.info.width = swapchain_info.width;

        // Live frame count cannot be smaller than the live swapchain image count.
        self.read_only.info.frame_count = self
            .read_only
            .info
            .frame_capacity
            .max(self.read_only.info.image_count);

        self.image_frames.resize(self.read_only.info.image_count, 0);
    }

    /// Requests swapchain retirement before the next ordinary acquire.
    ///
    /// Use this after dropping an acquired image that will not be presented. It is safe to call
    /// after presenting another held image, and is redundant if the present already requested
    /// recreation. Acquisitions that should still be presented may be used until the next ordinary
    /// acquire. Recreation or shutdown drains any unconsumed acquire semaphores.
    pub fn retire_acquired_images(&mut self) {
        self.read_only.swapchain.request_recreate();
    }

    fn recreate(&mut self, remaining_timeout: impl Fn() -> u64) -> Result<(), SwapchainError> {
        self.drain_frames(&remaining_timeout)?;

        let swapchain = &mut self.read_only.swapchain;
        let generation = swapchain.generation();
        let result = swapchain.recreate_with_present_timeout(remaining_timeout());
        if result.is_ok() || swapchain.handle == vk::SwapchainKHR::null() {
            // vkCreateSwapchainKHR retires a supplied oldSwapchain even if creation fails.
            self.rendered.retire(generation);
        }
        self.rendered.collect_retired(swapchain);
        result?;

        for frame in &mut self.frames {
            frame.pending_present = None;
        }

        Ok(())
    }

    fn drain_frames(&mut self, remaining_timeout: impl Fn() -> u64) -> Result<(), SwapchainError> {
        for frame in &mut self.frames {
            if frame.acquired_image.is_some() {
                // No graph consumed this acquire. Wait on it in an empty submission before it
                // can be reused for the replacement swapchain or destroyed during shutdown.
                debug_assert!(!frame.fence.is_queued());
                let submit = vk::SubmitInfo::default()
                    .wait_semaphores(slice::from_ref(&frame.swapchain_acquired))
                    .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS]);

                Device::with_queue(
                    &frame.cmd_buf.device,
                    self.read_only.info.queue_family_index,
                    self.last_present_queue_index,
                    |queue| {
                        frame
                            .cmd_buf
                            .queue_submit(queue, &mut frame.fence, &[submit])
                    },
                )?;
                frame.acquired_image = None;
                self.acquired_count -= 1;
            }

            if frame.fence.is_queued() {
                let timeout = remaining_timeout();
                if timeout == u64::MAX {
                    frame.fence.wait()?;
                } else {
                    // SAFETY: this owner keeps the submitted frame fence alive and externally
                    // synchronized. Reset runs the fence's completion hooks.
                    let status = unsafe {
                        frame.cmd_buf.device.wait_for_fences(
                            slice::from_ref(&frame.fence.handle),
                            true,
                            timeout,
                        )
                    };
                    match status {
                        Ok(()) => (),
                        Err(vk::Result::TIMEOUT) => return Err(SwapchainError::Timeout),
                        Err(vk::Result::ERROR_DEVICE_LOST) => {
                            return Err(SwapchainError::DeviceLost);
                        }
                        Err(
                            vk::Result::ERROR_OUT_OF_HOST_MEMORY
                            | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                        ) => {
                            return Err(DriverError::OutOfMemory.into());
                        }
                        Err(_) => return Err(DriverError::Unsupported.into()),
                    }
                }
                frame.fence.reset()?;
            }
        }

        Ok(())
    }

    fn older_frame_indices(
        current: usize,
        count: usize,
        max_in_flight: usize,
    ) -> impl Iterator<Item = usize> {
        (max_in_flight..count)
            .rev()
            .map(move |age| (current + count - age) % count)
    }

    /// Displays the given swapchain image using passes specified in `graph`, if possible.
    #[profiling::function]
    pub fn present_image<P>(
        &mut self,
        pool: &mut P,
        graph: Graph,
        image_node: SwapchainImageNode,
        queue_index: u32,
    ) -> Result<SubmissionQueryPool, GraphchainError>
    where
        P: Pool<CommandBufferInfo, CommandBuffer> + SubmissionPool,
    {
        self.present_image_with_status(pool, graph, image_node, queue_index)?
            .into_untracked()
    }

    /// Submits the image's graph with the same pacing and retirement as [`Self::present_image`],
    /// and reports the separate WSI outcome. An outer error means the graph was not submitted.
    #[profiling::function]
    pub fn present_image_with_status<P>(
        &mut self,
        pool: &mut P,
        graph: Graph,
        image_node: SwapchainImageNode,
        queue_index: u32,
    ) -> Result<TrackedPresent, GraphchainError>
    where
        P: Pool<CommandBufferInfo, CommandBuffer> + SubmissionPool,
    {
        self.present_image_impl(
            pool,
            graph,
            image_node,
            queue_index,
            false,
            PresentOptions::default(),
        )
    }

    /// Submits the image's graph and reports the separate results of submission and presentation.
    ///
    /// The outer error means the graph was not submitted. An `Ok` always carries the query pool,
    /// even when WSI rejects the present. Use [`Self::wait_for_present`] for pacing; this path does
    /// not wait for prior presents, and reusing its frame slot waits only for its submitted graph.
    #[profiling::function]
    pub fn present_image_tracked<P>(
        &mut self,
        pool: &mut P,
        graph: Graph,
        image_node: SwapchainImageNode,
        queue_index: u32,
    ) -> Result<TrackedPresent, GraphchainError>
    where
        P: Pool<CommandBufferInfo, CommandBuffer> + SubmissionPool,
    {
        self.present_image_with_options(
            pool,
            graph,
            image_node,
            queue_index,
            PresentOptions::default(),
        )
    }

    /// Submits and presents an image as in [`Self::present_image_tracked`], with optional
    /// scheduling, feedback, metering, and low-latency markers.
    ///
    /// Settings that the live swapchain cannot honor are ignored.
    #[profiling::function]
    pub fn present_image_with_options<P>(
        &mut self,
        pool: &mut P,
        graph: Graph,
        image_node: SwapchainImageNode,
        queue_index: u32,
        options: PresentOptions,
    ) -> Result<TrackedPresent, GraphchainError>
    where
        P: Pool<CommandBufferInfo, CommandBuffer> + SubmissionPool,
    {
        self.present_image_impl(pool, graph, image_node, queue_index, true, options)
    }

    fn present_image_impl<P>(
        &mut self,
        pool: &mut P,
        graph: Graph,
        image_node: SwapchainImageNode,
        queue_index: u32,
        tracked: bool,
        options: PresentOptions,
    ) -> Result<TrackedPresent, GraphchainError>
    where
        P: Pool<CommandBufferInfo, CommandBuffer> + SubmissionPool,
    {
        trace!("present_image");

        let submission = graph.finalize();
        let image = submission.resource(image_node);
        if image.generation() != self.swapchain_generation() {
            return Err(DriverError::InvalidData.into());
        }

        let image_idx = image.index;
        let Some(&frame_idx) = self.image_frames.get(image_idx as usize) else {
            return Err(DriverError::InvalidData.into());
        };
        if self.frames[frame_idx].acquired_image != Some(image_idx) {
            return Err(DriverError::InvalidData.into());
        }

        let (image, rendered, submission) = self
            .submit_present_graph(pool, submission, image_node, frame_idx, queue_index)
            .inspect_err(|_| self.retire_acquired_images())?;
        self.last_present_queue_index = queue_index;
        let queue_family_index = self.read_only.info.queue_family_index;
        let present_info = PresentInfo {
            image,
            swapchain: &mut self.read_only.swapchain,
            wait_semaphores: slice::from_ref(&rendered),
        };
        let present = if tracked {
            Swapchain::queue_present_with_options(
                queue_family_index,
                queue_index,
                present_info,
                options,
            )
        } else {
            Swapchain::queue_present(queue_family_index, queue_index, [present_info])
        };
        let (result, failure) = match present {
            Ok(results) => (results.first().copied(), None),
            Err(err) => (err.results.first().copied().flatten(), Some(err.source)),
        };

        let present_id = if result.is_some_and(PresentResult::queued) {
            let id = self.read_only.swapchain.queued_present_id(image_idx);
            // Tracked callers pace with their present IDs. Keep the legacy frame-slot wait for
            // other callers except in MAILBOX, where a later present may replace this one.
            if !tracked && self.read_only.swapchain.info.present_mode != vk::PresentModeKHR::MAILBOX
            {
                self.frames[frame_idx].pending_present = id;
            }

            id
        } else {
            self.retire_acquired_images();

            None
        };

        Ok(TrackedPresent {
            submission,
            result,
            present_id,
            failure,
        })
    }

    fn submit_present_graph<P>(
        &mut self,
        pool: &mut P,
        submission: Submission,
        image_node: SwapchainImageNode,
        frame_idx: usize,
        queue_index: u32,
    ) -> Result<(SwapchainImage, vk::Semaphore, SubmissionQueryPool), GraphchainError>
    where
        P: Pool<CommandBufferInfo, CommandBuffer> + SubmissionPool,
    {
        let image = submission.resource(image_node);
        let image_idx = image.index;
        let image_sync_info = image.sync_info();
        let frame = &mut self.frames[frame_idx];
        let rendered = self
            .rendered
            .ensure_rendered(&frame.cmd_buf.device, image_idx)?;

        frame.cmd_buf.begin(
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;

        let wait_signal = image_sync_info.subresources.first().map(|_| {
            let wait = SemaphoreSubmitInfo {
                semaphore: frame.swapchain_acquired,
                stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                value: 0,
            };
            let signal = SemaphoreSubmitInfo {
                semaphore: rendered,
                stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                value: 0,
            };

            (wait, signal)
        });

        let (mut recording, wait, signal, record_remaining) =
            if let Some((wait, signal)) = wait_signal {
                (
                    submission.record(pool, &frame.cmd_buf, image_node)?,
                    wait,
                    signal,
                    true,
                )
            } else {
                warn!("uninitialized swapchain image");

                let wait = SemaphoreSubmitInfo {
                    semaphore: frame.swapchain_acquired,
                    stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                    value: 0,
                };
                let signal = SemaphoreSubmitInfo {
                    semaphore: rendered,
                    stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                    value: 0,
                };

                (
                    submission.record(pool, &frame.cmd_buf, RecordSelection::All)?,
                    wait,
                    signal,
                    false,
                )
            };

        let supports_synchronization2 = recording.cmd_buf.device.physical.vk_khr_synchronization2;

        let image = recording.resource(image_node);
        let image_sync_info = image.sync_info();
        let image_handle = image.handle;

        if log_enabled!(Level::Trace) {
            for sync_info in &image_sync_info.subresources {
                trace!(
                    "image {:?} {:?}->{:?}",
                    image,
                    sync_info.layout,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                );
            }
        }

        if supports_synchronization2 {
            for sync_info in &image_sync_info.subresources {
                Device::cmd_pipeline_barrier2(
                    &recording.cmd_buf.device,
                    recording.cmd_buf.handle,
                    &vk::DependencyInfo::default().image_memory_barriers(slice::from_ref(
                        &vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                sync_info.stage_mask.as_raw() as u64,
                            ))
                            .src_access_mask(vk::AccessFlags2::from_raw(
                                sync_info.access_mask.as_raw() as u64,
                            ))
                            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                            .dst_access_mask(vk::AccessFlags2::empty())
                            .old_layout(sync_info.layout.unwrap_or(vk::ImageLayout::UNDEFINED))
                            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                            .src_queue_family_index(
                                sync_info
                                    .queue_family_index
                                    .unwrap_or(vk::QUEUE_FAMILY_IGNORED),
                            )
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image_handle)
                            .subresource_range(sync_info.range),
                    )),
                );
            }
        } else {
            for sync_info in &image_sync_info.subresources {
                unsafe {
                    recording.cmd_buf.device.cmd_pipeline_barrier(
                        recording.cmd_buf.handle,
                        sync_info.stage_mask,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        slice::from_ref(
                            &vk::ImageMemoryBarrier::default()
                                .src_access_mask(sync_info.access_mask)
                                .dst_access_mask(vk::AccessFlags::empty())
                                .old_layout(sync_info.layout.unwrap_or(vk::ImageLayout::UNDEFINED))
                                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                                .src_queue_family_index(
                                    sync_info
                                        .queue_family_index
                                        .unwrap_or(vk::QUEUE_FAMILY_IGNORED),
                                )
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(image_handle)
                                .subresource_range(sync_info.range),
                        ),
                    )
                };
            }
        }

        if record_remaining {
            recording.record(RecordSelection::All)?;
        }

        recording.cmd_buf.end()?;

        let image = unsafe { recording.resource(image_node).to_detached() };

        let mut recorded = recording.finish()?;
        let waits = slice::from_ref(&wait);
        let signals = slice::from_ref(&signal);
        let submit_info = QueueSubmitInfo::queue_submit(waits, signals);
        recorded
            .queue_submit(&mut frame.fence, queue_index, submit_info)
            .map_err(|err| match err {
                // The slot fence and submit payload are already valid. vkQueueSubmit reports
                // device loss as InvalidData.
                DriverError::InvalidData => GraphchainError::DeviceLost,
                err => err.into(),
            })?;
        frame.acquired_image = None;
        self.acquired_count -= 1;

        let submission_queries = SubmissionQueryPool {
            timestamps: frame.fence.timestamps.clone(),
        };

        Ok((image, rendered, submission_queries))
    }

    /// Waits on a queued present from this swapchain generation, independently of image reuse.
    ///
    /// `timeout_ns` is the Vulkan wait timeout in nanoseconds. Zero polls; `u64::MAX` waits
    /// indefinitely. The result does not provide an exact display timestamp.
    pub fn wait_for_present(
        &mut self,
        present_id: PresentId,
        timeout_ns: u64,
    ) -> Result<PresentWaitStatus, GraphchainError> {
        Ok(self
            .read_only
            .swapchain
            .wait_for_present(present_id, timeout_ns)?)
    }

    /// Whether the live swapchain has a usable clock for absolute presentation timing.
    pub fn presentation_timing_supported(&self) -> bool {
        self.read_only.swapchain.presentation_timing_supported()
    }

    /// Drains asynchronous timing feedback for the live generation.
    ///
    /// Use [`PresentOptions::collect_timing`] on an untimed present to obtain the first sample.
    /// A platform may need to present an image before it can calibrate the clock.
    pub fn past_presentation_timing(
        &mut self,
    ) -> Result<Vec<PresentTimingSample>, GraphchainError> {
        Ok(self.read_only.swapchain.past_presentation_timing()?)
    }

    /// Reads the presentation engine's current refresh period and mode, when known.
    pub fn presentation_refresh_interval(
        &self,
    ) -> Result<Option<PresentationRefresh>, GraphchainError> {
        Ok(self.read_only.swapchain.presentation_refresh_interval()?)
    }

    /// Sleeps before the next application-rendered frame when the live swapchain enabled
    /// NVIDIA low latency. `timeout_ns` bounds the timeline wait.
    pub fn latency_sleep(&mut self, timeout_ns: u64) -> Result<LatencySleepStatus, GraphchainError> {
        Ok(self.read_only.swapchain.latency_sleep(timeout_ns)?)
    }

    /// Updates the requested information which controls the graphchain.
    ///
    /// Acquired images must be presented or discarded before recreation. If abandoning an
    /// acquisition, call [`Self::retire_acquired_images`].
    /// The live effective [`info`](Self::info) field updates [`acquire_timeout`](GraphchainInfo::acquire_timeout)
    /// immediately. Other fields are refreshed on the next ordinary acquire.
    pub fn set_info(&mut self, info: impl Into<GraphchainInfo>) {
        let info = info.into();
        let swapchain_info = info.into_swapchain_info();
        self.read_only.swapchain.set_info(swapchain_info);
        self.requested_info = info;
        self.read_only.info.acquire_timeout = info.acquire_timeout;
        self.read_only.info.clipped = info.clipped;
        self.read_only.info.min_image_count = info.min_image_count;
    }

    fn ensure_frame_count(&mut self) -> Result<(), DriverError> {
        if self.frames.len() >= self.read_only.info.frame_count {
            return Ok(());
        }

        let device = self.read_only.swapchain.surface.device.clone();
        for _ in self.frames.len()..self.read_only.info.frame_count {
            let cmd_buf = CommandBuffer::create(
                &device,
                CommandBufferInfo::new(self.read_only.info.queue_family_index),
            )?;
            let fence = Fence::create(&device, false)?;
            let swapchain_acquired = Device::create_semaphore(&device)?;
            Device::try_set_debug_utils_object_name(
                &device,
                swapchain_acquired,
                "graphchain acquired semaphore",
            );

            self.frames.push(FrameSlot {
                acquired_image: None,
                cmd_buf,
                fence,
                pending_present: None,
                swapchain_acquired,
            });
        }

        Ok(())
    }

    /// Waits for submitted work outside the most recent `max_in_flight` frame slots.
    ///
    /// Call after a successful image acquisition to limit overlapping graphchain submissions.
    /// Slot advances without a submission still count. If the graphchain has at most
    /// `max_in_flight` slots, there is nothing to wait for. This does not wait for presentation
    /// or submissions on other queues.
    ///
    /// # Panics
    ///
    /// Panics if `max_in_flight` is zero.
    #[profiling::function]
    pub fn wait_for_in_flight_limit(&mut self, max_in_flight: usize) -> Result<(), DriverError> {
        assert!(max_in_flight > 0, "frame limit must be positive");

        for index in Self::older_frame_indices(self.frame_idx, self.frames.len(), max_in_flight) {
            let fence = &mut self.frames[index].fence;
            if fence.is_queued() {
                fence.wait()?;
            }
        }

        Ok(())
    }
}

impl Debug for Graphchain {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("Graphchain")
    }
}

impl Drop for Graphchain {
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        let Some(frame) = self.frames.first() else {
            return;
        };
        let device = frame.cmd_buf.device.clone();

        // Best effort at shutdown: if no replacement completed and there are no
        // swapchain-maintenance present fences, queue idle cannot prove WSI completion.
        if self.drain_frames(|| u64::MAX).is_err()
            || self.read_only.swapchain.drain_for_shutdown().is_err()
        {
            return;
        }

        if Device::with_queue(
            &device,
            self.read_only.info.queue_family_index,
            self.last_present_queue_index,
            |queue| Device::queue_wait_idle(&device, queue),
        )
        .is_err()
        {
            return;
        }

        for frame in &mut self.frames {
            unsafe {
                frame
                    .cmd_buf
                    .device
                    .destroy_semaphore(frame.swapchain_acquired, None);
            }
        }

        self.rendered.destroy(&device);
    }
}

/// Describes error conditions relating to physical displays.
#[derive(Clone, Copy, Debug)]
pub enum GraphchainError {
    /// Unrecoverable device error; must destroy this device and display and start a new one.
    DeviceLost,

    /// The surface was lost and must be recreated.
    SurfaceLost,

    /// Recoverable driver error.
    Driver(DriverError),
}

impl Error for GraphchainError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Driver(err) => Some(err),
            Self::DeviceLost | Self::SurfaceLost => None,
        }
    }
}

impl From<()> for GraphchainError {
    fn from(_: ()) -> Self {
        Self::DeviceLost
    }
}

impl From<DriverError> for GraphchainError {
    fn from(err: DriverError) -> Self {
        Self::Driver(err)
    }
}

impl From<SwapchainError> for GraphchainError {
    fn from(err: SwapchainError) -> Self {
        match err {
            SwapchainError::DeviceLost => Self::DeviceLost,
            SwapchainError::Driver(err) => Self::Driver(err),
            SwapchainError::FullScreenExclusiveModeLost
            | SwapchainError::NotReady
            | SwapchainError::Timeout => Self::Driver(DriverError::Unsupported),
            SwapchainError::SurfaceLost => Self::SurfaceLost,
        }
    }
}

impl std::fmt::Display for GraphchainError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeviceLost => f.write_str("device lost"),
            Self::SurfaceLost => f.write_str("surface lost"),
            Self::Driver(err) => std::fmt::Display::fmt(err, f),
        }
    }
}

/// Information used to create a [`Graphchain`] instance.
#[derive(Builder, Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[builder(
    build_fn(private, name = "fallible_build"),
    derive(Clone, Copy, Debug),
    pattern = "owned"
)]
pub struct GraphchainInfo {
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

    /// The requested frame capacity used for in-flight graphchain work.
    ///
    /// The effective live capacity may be raised at runtime to match the swapchain image count.
    /// That resolved value is reflected through [`EffectiveGraphchainInfo`].
    #[builder(default = "4")]
    pub frame_capacity: usize,

    /// The initial height of the surface.
    #[builder(default)]
    pub height: u32,

    /// Requests NVIDIA low-latency sleep and markers when supported.
    #[builder(default)]
    pub low_latency: bool,

    /// The minimum number of presentable images that the application needs.
    #[builder(default = "2")]
    pub min_image_count: u32,

    /// `vk::PresentModeKHR` determines timing and queueing with which frames are displayed.
    #[builder(default = vk::PresentModeKHR::MAILBOX)]
    pub present_mode: vk::PresentModeKHR,

    /// Requests absolute presentation timing and asynchronous timing feedback when supported.
    #[builder(default)]
    pub present_timing: bool,

    /// The format and color space of the surface.
    #[builder(default)]
    pub surface: vk::SurfaceFormatKHR,

    /// The initial width of the surface.
    #[builder(default)]
    pub width: u32,
}

/// Effective runtime information for a live [`Graphchain`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct EffectiveGraphchainInfo {
    /// Timeout in nanoseconds used when acquiring the next image.
    pub acquire_timeout: u64,

    /// Active alpha compositing mode used by the presentation engine.
    pub composite_alpha: vk::CompositeAlphaFlagsKHR,

    /// Whether pixels obscured by other windows on the native surface are clipped.
    pub clipped: bool,

    frame_capacity: usize,

    /// The effective number of tracked frame slots.
    pub frame_count: usize,

    /// The live height of the surface.
    pub height: u32,

    /// The live swapchain image count.
    pub image_count: usize,

    /// Whether NVIDIA low-latency mode was enabled for the live swapchain.
    pub low_latency: bool,

    min_image_count: u32,

    /// `vk::PresentModeKHR` determines timing and queueing with which frames are displayed.
    pub present_mode: vk::PresentModeKHR,

    /// Whether presentation timing was requested when creating the live swapchain.
    pub present_timing: bool,

    /// Queue family selected for graph submission and presentation.
    pub queue_family_index: u32,

    /// The format and color space of the surface.
    pub surface: vk::SurfaceFormatKHR,

    /// The live width of the surface.
    pub width: u32,
}

impl GraphchainInfo {
    /// Specifies a default graphchain with the given `width`, `height` and `format` values.
    #[inline(always)]
    pub fn new(width: u32, height: u32, surface: vk::SurfaceFormatKHR) -> GraphchainInfo {
        Self {
            acquire_timeout: u64::MAX,
            clipped: true,
            composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            frame_capacity: 4,
            height,
            low_latency: false,
            min_image_count: 2,
            present_mode: vk::PresentModeKHR::MAILBOX,
            present_timing: false,
            surface,
            width,
        }
    }

    /// Creates a default `GraphchainInfoBuilder`.
    pub fn builder() -> GraphchainInfoBuilder {
        Default::default()
    }

    /// Converts a `GraphchainInfo` into a `GraphchainInfoBuilder`.
    pub fn into_builder(self) -> GraphchainInfoBuilder {
        GraphchainInfoBuilder {
            acquire_timeout: Some(self.acquire_timeout),
            clipped: Some(self.clipped),
            composite_alpha: Some(self.composite_alpha),
            frame_capacity: Some(self.frame_capacity),
            height: Some(self.height),
            low_latency: Some(self.low_latency),
            min_image_count: Some(self.min_image_count),
            present_mode: Some(self.present_mode),
            present_timing: Some(self.present_timing),
            surface: Some(self.surface),
            width: Some(self.width),
        }
    }

    /// Converts this graphchain info into low-level swapchain info.
    pub fn into_swapchain_info(self) -> SwapchainInfo {
        self.into()
    }
}

impl EffectiveGraphchainInfo {
    /// Creates a default `GraphchainInfoBuilder`.
    pub fn builder() -> GraphchainInfoBuilder {
        Default::default()
    }

    /// Converts an `EffectiveGraphchainInfo` into a `GraphchainInfoBuilder`.
    pub fn into_builder(self) -> GraphchainInfoBuilder {
        self.into_requested_info().into_builder()
    }

    /// Converts this effective runtime info back into requested graphchain info.
    pub fn into_requested_info(self) -> GraphchainInfo {
        let Self {
            acquire_timeout,
            clipped,
            composite_alpha,
            frame_capacity,
            frame_count: _,
            height,
            image_count: _,
            low_latency,
            min_image_count,
            present_mode,
            present_timing,
            queue_family_index: _,
            surface,
            width,
        } = self;

        GraphchainInfo {
            acquire_timeout,
            clipped,
            composite_alpha,
            frame_capacity,
            height,
            low_latency,
            min_image_count,
            present_mode,
            present_timing,
            surface,
            width,
        }
    }
}

impl From<EffectiveGraphchainInfo> for GraphchainInfo {
    fn from(info: EffectiveGraphchainInfo) -> Self {
        info.into_requested_info()
    }
}

impl From<GraphchainInfoBuilder> for GraphchainInfo {
    fn from(info: GraphchainInfoBuilder) -> Self {
        info.build()
    }
}

impl From<GraphchainInfo> for SwapchainInfo {
    fn from(val: GraphchainInfo) -> Self {
        SwapchainInfoBuilder::default()
            .acquire_timeout(val.acquire_timeout)
            .clipped(val.clipped)
            .composite_alpha(val.composite_alpha)
            .height(val.height)
            .low_latency(val.low_latency)
            .min_image_count(val.min_image_count)
            .present_mode(val.present_mode)
            .present_timing(val.present_timing)
            .surface(val.surface)
            .width(val.width)
            .build()
    }
}

impl From<GraphchainInfoBuilder> for SwapchainInfo {
    fn from(info: GraphchainInfoBuilder) -> Self {
        info.build().into_swapchain_info()
    }
}

impl GraphchainInfoBuilder {
    /// Builds a new `GraphchainInfo`.
    #[inline(always)]
    pub fn build(self) -> GraphchainInfo {
        self.fallible_build().expect("all fields have defaults")
    }
}

#[derive(Default)]
struct PerImageSemaphore {
    retired: Vec<(SwapchainGeneration, Vec<Option<vk::Semaphore>>)>,
    rendered: Vec<Option<vk::Semaphore>>,
}

impl PerImageSemaphore {
    fn ensure_rendered(
        &mut self,
        device: &Device,
        image_idx: u32,
    ) -> Result<vk::Semaphore, DriverError> {
        while self.rendered.len() <= image_idx as usize {
            self.rendered.push(None);
        }

        if self.rendered[image_idx as usize].is_none() {
            let semaphore = Device::create_semaphore(device)?;
            Device::try_set_debug_utils_object_name(
                device,
                semaphore,
                "graphchain per-image rendered semaphore",
            );

            self.rendered[image_idx as usize] = Some(semaphore);
        }

        Ok(self.rendered[image_idx as usize].expect("missing rendered semaphore"))
    }

    fn retire(&mut self, generation: SwapchainGeneration) {
        if !self.rendered.is_empty() {
            self.retired
                .push((generation, std::mem::take(&mut self.rendered)));
        }
    }

    fn collect_retired(&mut self, swapchain: &Swapchain) {
        self.retired.retain_mut(|(generation, semaphores)| {
            if swapchain.retains_retired_generation(*generation) {
                true
            } else {
                Self::destroy_all(&swapchain.surface.device, semaphores);
                false
            }
        });
    }

    fn destroy(&mut self, device: &Device) {
        for (_, mut semaphores) in self.retired.drain(..) {
            Self::destroy_all(device, &mut semaphores);
        }
        Self::destroy_all(device, &mut self.rendered);
    }

    fn destroy_all(device: &Device, semaphores: &mut Vec<Option<vk::Semaphore>>) {
        for semaphore in semaphores.drain(..).flatten() {
            unsafe { device.destroy_semaphore(semaphore, None) };
        }
    }
}

struct FrameSlot {
    acquired_image: Option<u32>,
    cmd_buf: CommandBuffer,
    fence: Fence,
    pending_present: Option<PresentId>,
    swapchain_acquired: vk::Semaphore,
}

/// Query result proxies for graph work submitted by the graphchain.
///
/// These handles are detached from the frame slot when it is reused. Timestamp completion is
/// reported after `Graphchain` observes the submitted frame fence signal.
///
/// For presentation status, use [`Graphchain::present_image_with_status`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SubmissionQueryPool {
    /// Timestamp query results for the submitted work.
    pub timestamps: TimestampQueryPool,
}

/// A successfully submitted graph and the outcome of its separate WSI present request.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TrackedPresent {
    /// Query result proxies for the submitted graph.
    pub submission: SubmissionQueryPool,

    /// Whether the image was accepted for presentation, if an image-level result is known.
    pub result: Option<PresentResult>,

    /// ID of this accepted present, when used for present-wait or timing feedback.
    pub present_id: Option<PresentId>,

    /// Failure reported by the presentation call, which may precede an image-level result.
    pub failure: Option<PresentFailure>,
}

impl TrackedPresent {
    /// Whether WSI accepted the image for presentation.
    pub fn queued(&self) -> bool {
        self.result.is_some_and(PresentResult::queued)
    }

    /// Returns failures that the legacy presenter reports as errors. Out-of-date and exclusive
    /// ownership loss are recoverable via swapchain recreation.
    pub fn presentation_error(&self) -> Option<GraphchainError> {
        Self::map_presentation_failure(self.failure)
    }

    fn map_presentation_failure(failure: Option<PresentFailure>) -> Option<GraphchainError> {
        match failure {
            Some(PresentFailure::DeviceLost) => Some(GraphchainError::DeviceLost),
            Some(PresentFailure::SurfaceLost) => Some(GraphchainError::SurfaceLost),
            Some(PresentFailure::Driver(err)) => Some(GraphchainError::Driver(err)),
            Some(PresentFailure::FullScreenExclusiveModeLost | PresentFailure::OutOfDate)
            | None => None,
        }
    }

    fn into_untracked(self) -> Result<SubmissionQueryPool, GraphchainError> {
        match self.presentation_error() {
            Some(error) => Err(error),
            None => Ok(self.submission),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    type Info = GraphchainInfo;
    type Builder = GraphchainInfoBuilder;
    type Effective = EffectiveGraphchainInfo;

    #[test]
    fn presentation_error_preserves_legacy_result_mapping() {
        use TrackedPresent as Present;

        assert!(Present::map_presentation_failure(None).is_none());
        assert!(Present::map_presentation_failure(Some(PresentFailure::OutOfDate)).is_none());
        assert!(
            Present::map_presentation_failure(Some(PresentFailure::FullScreenExclusiveModeLost))
                .is_none()
        );
        assert!(matches!(
            Present::map_presentation_failure(Some(PresentFailure::SurfaceLost)),
            Some(GraphchainError::SurfaceLost)
        ));
        assert!(matches!(
            Present::map_presentation_failure(Some(PresentFailure::DeviceLost)),
            Some(GraphchainError::DeviceLost)
        ));
        assert!(matches!(
            Present::map_presentation_failure(Some(PresentFailure::Driver(
                DriverError::OutOfMemory
            ))),
            Some(GraphchainError::Driver(DriverError::OutOfMemory))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires Wayland, Vulkan validation layers, present-wait, and a spare image"]
    fn fifo_pair_holds_both_images_and_retires_unused_acquire() -> Result<(), Box<dyn Error>> {
        use {
            vk_graph::{
                driver::{device::DeviceInfoBuilder, instance::Instance},
                pool::hash::HashPool,
            },
            winit::{
                application::ApplicationHandler,
                dpi::PhysicalSize,
                event::WindowEvent,
                event_loop::{ActiveEventLoop, EventLoop},
                platform::wayland::EventLoopBuilderExtWayland as _,
                window::{Window, WindowId},
            },
        };

        const TIMEOUT_NS: u64 = 1_000_000_000;

        fn run_pair(event_loop: &ActiveEventLoop) -> Result<(), Box<dyn Error>> {
            let window = event_loop.create_window(
                Window::default_attributes()
                    .with_title("vk-graph FIFO pair test")
                    .with_inner_size(PhysicalSize::new(160, 120)),
            )?;
            let device =
                Device::try_from_display(&window, DeviceInfoBuilder::default().debug(true))?;
            let validation = Instance::validation_report(&device.physical.instance)
                .expect("Vulkan validation report");
            let surface = Surface::create(&device, &window, &window)?;
            let format = Surface::linear_or_default(&surface.formats()?);
            let min_image_count = (surface.capabilities()?.min_image_count + 1).max(3);
            let mut graphchain = Graphchain::new(
                surface,
                GraphchainInfo::new(160, 120, format)
                    .into_builder()
                    .present_mode(vk::PresentModeKHR::FIFO)
                    .min_image_count(min_image_count)
                    .acquire_timeout(TIMEOUT_NS),
            )?;
            let mut pool = HashPool::new(&device);
            let mut present = |graphchain: &mut Graphchain, image, color| {
                let mut graph = Graph::default();
                let image = graph.bind_resource(image);
                graph.clear_color_image(image, color);
                window.pre_present_notify();

                graphchain.present_image_tracked(&mut pool, graph, image, 0)
            };

            let generation = graphchain.swapchain_generation();
            let first = graphchain.acquire_next_image()?.expect("first image");
            let first_slot = graphchain.frame_idx;
            assert!(graphchain.can_acquire_second_image(generation)?);
            assert!(
                graphchain
                    .acquire_next_image_same_generation(generation, u64::MAX)
                    .is_err()
            );
            assert_eq!(graphchain.frame_idx, first_slot);
            let second = graphchain
                .acquire_next_image_same_generation(generation, TIMEOUT_NS)?
                .expect("second image");
            assert_ne!(first.index, second.index);
            assert_eq!(first.generation(), second.generation());
            let second_slot = graphchain.frame_idx;
            assert!(
                graphchain
                    .acquire_next_image_same_generation(generation, 0)?
                    .is_none()
            );
            assert_eq!(graphchain.frame_idx, second_slot);

            let generated = present(&mut graphchain, first, [0.0, 1.0, 0.0, 1.0])?;
            assert_eq!(generated.result, Some(PresentResult::QueuedOptimal));
            let generated = generated.present_id.expect("generated ID");
            let real = present(&mut graphchain, second, [1.0, 0.0, 0.0, 1.0])?;
            assert_eq!(real.result, Some(PresentResult::QueuedOptimal));
            let real = real.present_id.expect("real ID");
            assert!(generated.get() < real.get());
            assert_eq!(
                graphchain.wait_for_present(real, TIMEOUT_NS)?,
                PresentWaitStatus::Complete
            );

            let first = graphchain
                .acquire_next_image()?
                .expect("acquire after pair");
            assert_eq!(graphchain.swapchain_generation(), generation);
            let unused = graphchain
                .acquire_next_image_same_generation(generation, TIMEOUT_NS)?
                .expect("reserve before abandonment");
            assert!(present(&mut graphchain, first, [1.0, 0.0, 0.0, 1.0])?.queued());
            drop(unused);
            graphchain.retire_acquired_images();
            assert!(
                graphchain
                    .acquire_next_image_same_generation(generation, 0)?
                    .is_none()
            );
            let acquired = graphchain
                .acquire_next_image()?
                .expect("acquire after retirement");
            let replacement = acquired.generation();
            assert_ne!(replacement, generation);
            assert_eq!(
                graphchain.wait_for_present(real, 0)?,
                PresentWaitStatus::OutOfDate
            );
            assert!(graphchain.swapchain.retains_retired_generation(generation));
            let presented = present(&mut graphchain, acquired, [1.0, 0.0, 0.0, 1.0])?;
            assert_eq!(presented.result, Some(PresentResult::QueuedOptimal));
            assert!(graphchain.swapchain.retains_retired_generation(generation));
            graphchain.retire_acquired_images();

            let mut acquired = graphchain
                .acquire_next_image()?
                .expect("acquire after consecutive retirement");
            assert_ne!(acquired.generation(), replacement);
            assert!(graphchain.swapchain.retains_retired_generation(generation));
            assert!(graphchain.swapchain.retains_retired_generation(replacement));
            assert_eq!(graphchain.rendered.retired.len(), 2);

            // Present enough images to reacquire one that WSI has already processed. Replacing
            // the live handle or merely queuing a present on it must not release the old pair.
            for _ in 0..4 * graphchain.info.image_count {
                let presented = present(&mut graphchain, acquired, [1.0, 0.0, 0.0, 1.0])?;
                assert_eq!(presented.result, Some(PresentResult::QueuedOptimal));
                let id = presented.present_id.expect("replacement present ID");
                assert_eq!(
                    graphchain.wait_for_present(id, TIMEOUT_NS)?,
                    PresentWaitStatus::Complete
                );
                acquired = graphchain
                    .acquire_next_image()?
                    .expect("replacement acquire");
                if !graphchain.swapchain.retains_retired_generation(generation) {
                    break;
                }
            }
            assert!(!graphchain.swapchain.retains_retired_generation(generation));
            assert!(!graphchain.swapchain.retains_retired_generation(replacement));
            assert!(graphchain.rendered.retired.is_empty());
            drop(acquired);
            drop(graphchain);
            drop(pool);
            drop(device);
            assert!(validation.errors().is_empty(), "{:#?}", validation.errors());

            Ok(())
        }

        #[derive(Default)]
        struct TestApp(Option<Result<(), Box<dyn Error>>>);

        impl ApplicationHandler for TestApp {
            fn resumed(&mut self, event_loop: &ActiveEventLoop) {
                self.0 = Some(run_pair(event_loop));
                event_loop.exit();
            }

            fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
        }

        let mut builder = EventLoop::builder();
        builder.with_wayland().with_any_thread(true);
        let mut test_app = TestApp::default();
        builder.build()?.run_app(&mut test_app)?;
        test_app.0.expect("Wayland event loop did not resume")
    }

    #[test]
    fn older_frame_indices_exclude_recent_slots() {
        let older = |current, count, limit| {
            Graphchain::older_frame_indices(current, count, limit).collect::<Vec<_>>()
        };
        assert!(older(0, 3, 3).is_empty());
        assert!(older(0, 4, 5).is_empty());
        assert_eq!(older(3, 4, 3), [0]);
        assert_eq!(older(0, 4, 3), [1]);
        assert_eq!(older(1, 4, 3), [2]);
        assert_eq!(older(2, 4, 3), [3]);
        assert_eq!(older(4, 5, 3), [0, 1]);
        assert_eq!(older(0, 5, 3), [1, 2]);
    }

    #[test]
    fn graphchain_info_round_trips_through_builder() {
        let info = Info {
            acquire_timeout: 42,
            clipped: false,
            composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            frame_capacity: 6,
            height: 123,
            low_latency: true,
            min_image_count: 3,
            present_mode: vk::PresentModeKHR::FIFO,
            present_timing: true,
            surface: vk::SurfaceFormatKHR::default()
                .format(vk::Format::B8G8R8A8_UNORM)
                .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
            width: 456,
        };

        assert_eq!(info, info.into_builder().build());
    }

    #[test]
    fn graphchain_info_builder_defaults() {
        assert_eq!(
            Builder::default().build(),
            Info {
                acquire_timeout: u64::MAX,
                clipped: true,
                composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
                frame_capacity: 4,
                height: 0,
                low_latency: false,
                min_image_count: 2,
                present_mode: vk::PresentModeKHR::MAILBOX,
                present_timing: false,
                surface: vk::SurfaceFormatKHR::default(),
                width: 0,
            }
        );
    }

    #[test]
    fn effective_graphchain_info_into_requested_info() {
        let info = Effective {
            acquire_timeout: 42,
            clipped: false,
            composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            frame_capacity: 6,
            frame_count: 8,
            height: 123,
            image_count: 7,
            low_latency: true,
            min_image_count: 3,
            present_mode: vk::PresentModeKHR::FIFO,
            present_timing: true,
            queue_family_index: 2,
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
                frame_capacity: 6,
                height: 123,
                low_latency: true,
                min_image_count: 3,
                present_mode: vk::PresentModeKHR::FIFO,
                present_timing: true,
                surface: vk::SurfaceFormatKHR::default()
                    .format(vk::Format::B8G8R8A8_UNORM)
                    .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
                width: 456,
            }
        );
    }

    // #[test]
    // fn effective_graphchain_info_from_requested_info() {
    //     let info = Info {
    //         acquire_timeout: 42,
    //         composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
    //         frame_capacity: 6,
    //         height: 123,
    //         min_image_count: 3,
    //         present_mode: vk::PresentModeKHR::FIFO,
    //         surface: vk::SurfaceFormatKHR::default()
    //             .format(vk::Format::B8G8R8A8_UNORM)
    //             .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
    //         width: 456,
    //     };

    //     assert_eq!(
    //         Effective::from(info),
    //         Effective {
    //             acquire_timeout: 42,
    //             composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
    //             frame_capacity: 6,
    //             frame_count: 6,
    //             height: 123,
    //             image_count: 0,
    //             present_mode: vk::PresentModeKHR::FIFO,
    //             surface: vk::SurfaceFormatKHR::default()
    //                 .format(vk::Format::B8G8R8A8_UNORM)
    //                 .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
    //             width: 456,
    //         }
    //     );
    // }

    // #[test]
    // fn effective_graphchain_info_has_only_runtime_fields() {
    //     let info = Effective {
    //         acquire_timeout: 42,
    //         composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
    //         frame_capacity: 6,
    //         frame_count: 8,
    //         height: 123,
    //         image_count: 7,
    //         present_mode: vk::PresentModeKHR::FIFO,
    //         surface: vk::SurfaceFormatKHR::default()
    //             .format(vk::Format::B8G8R8A8_UNORM)
    //             .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
    //         width: 456,
    //     };

    //     assert_eq!(info.frame_count, 8);
    //     assert_eq!(info.image_count, 7);
    // }

    // #[test]
    // fn effective_graphchain_info_round_trips_through_builder() {
    //     let info = Effective {
    //         acquire_timeout: 42,
    //         composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
    //         frame_capacity: 6,
    //         frame_count: 8,
    //         height: 123,
    //         image_count: 7,
    //         present_mode: vk::PresentModeKHR::FIFO,
    //         surface: vk::SurfaceFormatKHR::default()
    //             .format(vk::Format::B8G8R8A8_UNORM)
    //             .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
    //         width: 456,
    //     };

    //     assert_eq!(info, info.into_builder().build());
    // }

    // #[test]
    // fn effective_graphchain_info_builder_defaults() {
    //     assert_eq!(
    //         EffectiveBuilder::default().build(),
    //         Effective {
    //             acquire_timeout: u64::MAX,
    //             composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
    //             frame_capacity: 4,
    //             frame_count: 4,
    //             height: 0,
    //             image_count: 0,
    //             present_mode: vk::PresentModeKHR::MAILBOX,
    //             surface: vk::SurfaceFormatKHR::default(),
    //             width: 0,
    //         }
    //     );
    // }

    // #[test]
    // fn effective_graphchain_info_is_not_requested_info() {
    //     let info = Info {
    //         acquire_timeout: 42,
    //         composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
    //         frame_capacity: 6,
    //         height: 123,
    //         min_image_count: 3,
    //         present_mode: vk::PresentModeKHR::FIFO,
    //         surface: vk::SurfaceFormatKHR::default()
    //             .format(vk::Format::B8G8R8A8_UNORM)
    //             .color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR),
    //         width: 456,
    //     };

    //     assert_eq!(Effective::from(info).image_count, 0);
    // }
}
