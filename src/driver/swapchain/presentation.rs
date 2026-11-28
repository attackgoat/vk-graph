use {
    super::{
        LatencySleepStatus, PresentId, PresentOptions, PresentTimingSample, PresentTimingStage,
        PresentWaitBackend, PresentationRefresh, SwapchainError, SwapchainGeneration,
        map_swapchain_driver_error,
    },
    crate::driver::{
        device::Device,
        instance::Instance,
        wsi::{self, raw},
    },
    ash::{khr, vk},
    log::warn,
    smallvec::SmallVec,
    std::{
        collections::VecDeque,
        ptr, slice,
        thread::panicking,
        time::{Duration, Instant},
    },
};

const CALIBRATION_INTERVAL: Duration = Duration::from_secs(1);
const CALIBRATION_RETRY_INTERVAL: Duration = Duration::from_millis(50);
const MAX_CALIBRATION_UNCERTAINTY: Duration = Duration::from_millis(1);
const TIMING_QUEUE_SIZE: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PresentTimeDomain {
    kind: raw::TimeDomainKHR,
    id: u64,
}

#[derive(Clone, Copy, Debug)]
struct PresentClock {
    domain: PresentTimeDomain,
    host: Instant,
    timestamp: u64,
}

impl PresentClock {
    fn calibrate(
        device: &Device,
        swapchain: vk::SwapchainKHR,
        domain: PresentTimeDomain,
        stage: PresentTimingStage,
    ) -> Result<Option<Self>, vk::Result> {
        let swapchain_domain = raw::SwapchainCalibratedTimestampInfoEXT {
            swapchain: wsi::swapchain_handle(swapchain),
            present_stage: stage.flags(),
            time_domain_id: domain.id,
            ..Default::default()
        };
        let local_domain = matches!(
            domain.kind,
            raw::TimeDomainKHR::SWAPCHAIN_LOCAL_EXT | raw::TimeDomainKHR::PRESENT_STAGE_LOCAL_EXT
        );
        let info = raw::CalibratedTimestampInfoKHR {
            next: if local_domain {
                ptr::from_ref(&swapchain_domain).cast()
            } else {
                ptr::null()
            },
            time_domain: domain.kind,
            ..Default::default()
        };
        let functions = Device::presentation_timing(device).expect("missing present timing");
        let mut timestamp = 0;
        let mut max_deviation = 0;
        let start = Instant::now();
        let result = unsafe {
            (functions.calibrate)(
                wsi::device_handle(device),
                1,
                &info,
                &mut timestamp,
                &mut max_deviation,
            )
        };
        let half_query_time = start.elapsed() / 2;
        wsi::result(result).result()?;
        if timestamp == 0
            || half_query_time.saturating_add(Duration::from_nanos(max_deviation))
                > MAX_CALIBRATION_UNCERTAINTY
        {
            return Ok(None);
        }

        Ok(Some(Self {
            domain,
            host: start + half_query_time,
            timestamp,
        }))
    }

    fn timestamp(self, instant: Instant) -> Option<u64> {
        if instant >= self.host {
            let delta = instant
                .duration_since(self.host)
                .as_nanos()
                .try_into()
                .ok()?;

            self.timestamp.checked_add(delta)
        } else {
            let delta = self
                .host
                .duration_since(instant)
                .as_nanos()
                .try_into()
                .ok()?;

            self.timestamp.checked_sub(delta)
        }
    }

    fn instant(self, timestamp: u64) -> Option<Instant> {
        let delta = Duration::from_nanos(self.timestamp.abs_diff(timestamp));
        if timestamp >= self.timestamp {
            self.host.checked_add(delta)
        } else {
            self.host.checked_sub(delta)
        }
    }
}

#[derive(Debug)]
pub(super) struct PresentationTiming {
    calibratable_domains: Vec<vk::TimeDomainKHR>,
    clock: Option<PresentClock>,
    domain: Option<PresentTimeDomain>,
    domains_counter: u64,
    last_calibration: Option<Instant>,
    queued: usize,
    samples: VecDeque<PresentTimingSample>,
    stage: PresentTimingStage,
    wait: Option<PresentWaitBackend>,
}

impl PresentationTiming {
    pub fn create(
        device: &Device,
        swapchain: vk::SwapchainKHR,
        stage: PresentTimingStage,
        wait: Option<PresentWaitBackend>,
    ) -> Result<Self, vk::Result> {
        let functions = Device::presentation_timing(device).expect("missing present timing");
        let physical = &device.physical;
        let calibrated_timestamps = khr::calibrated_timestamps::Instance::new(
            Instance::entry(&physical.instance),
            &physical.instance,
        );
        let calibratable_domains = unsafe {
            calibrated_timestamps.get_physical_device_calibrateable_time_domains(physical.handle)?
        };
        let result = unsafe {
            (functions.set_queue_size)(
                wsi::device_handle(device),
                wsi::swapchain_handle(swapchain),
                TIMING_QUEUE_SIZE as u32,
            )
        };
        wsi::result(result).result()?;

        let mut timing = Self {
            calibratable_domains,
            clock: None,
            domain: None,
            domains_counter: 0,
            last_calibration: None,
            queued: 0,
            samples: VecDeque::new(),
            stage,
            wait,
        };
        timing.refresh_clock(device, swapchain, true)?;

        Ok(timing)
    }

    pub fn usable(&self) -> bool {
        self.clock.is_some()
    }

    fn refresh_clock(
        &mut self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
        force: bool,
    ) -> Result<(), vk::Result> {
        let interval = if self.usable() {
            CALIBRATION_INTERVAL
        } else {
            CALIBRATION_RETRY_INTERVAL
        };
        if !force
            && self
                .last_calibration
                .is_some_and(|last| last.elapsed() < interval)
        {
            return Ok(());
        }

        self.last_calibration = Some(Instant::now());
        let functions = Device::presentation_timing(device).expect("missing present timing");
        let query_domains = |properties: &mut _, counter: &mut _| unsafe {
            wsi::result((functions.domains)(
                wsi::device_handle(device),
                wsi::swapchain_handle(swapchain),
                properties,
                counter,
            ))
        };
        let mut properties = raw::SwapchainTimeDomainPropertiesEXT::default();
        query_domains(&mut properties, &mut self.domains_counter).result()?;
        let count = properties.time_domain_count as usize;
        self.domain = None;
        self.clock = None;
        if count == 0 {
            return Ok(());
        }

        let mut domains = SmallVec::<[raw::TimeDomainKHR; 8]>::from_elem(Default::default(), count);
        let mut ids = SmallVec::<[u64; 8]>::from_elem(0, count);
        properties.time_domains = domains.as_mut_ptr();
        properties.time_domain_ids = ids.as_mut_ptr();
        // INCOMPLETE means the domain list changed during the query. Use the entries returned
        // and recheck after the next calibration interval or when feedback reports the change.
        match query_domains(&mut properties, &mut self.domains_counter) {
            vk::Result::SUCCESS | vk::Result::INCOMPLETE => {}
            err => return Err(err),
        }

        domains.truncate(properties.time_domain_count as usize);
        // Presentation timestamps are nanoseconds. The calibrated QPC and device domains have
        // other units and must not be interpreted as nanoseconds.
        for kind in [
            raw::TimeDomainKHR::CLOCK_MONOTONIC,
            raw::TimeDomainKHR::SWAPCHAIN_LOCAL_EXT,
            raw::TimeDomainKHR::PRESENT_STAGE_LOCAL_EXT,
            raw::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
        ] {
            if !self
                .calibratable_domains
                .contains(&vk::TimeDomainKHR::from_raw(kind.as_raw()))
            {
                continue;
            }

            let Some(idx) = domains.iter().position(|&domain| domain == kind) else {
                continue;
            };
            let domain = PresentTimeDomain { kind, id: ids[idx] };
            self.domain.get_or_insert(domain);
            if let Some(clock) = PresentClock::calibrate(device, swapchain, domain, self.stage)? {
                self.domain = Some(domain);
                self.clock = Some(clock);

                break;
            }
        }

        Ok(())
    }

    pub fn prepare(
        &mut self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
        generation: SwapchainGeneration,
        options: PresentOptions,
    ) -> Result<Option<raw::PresentTimingInfoEXT>, vk::Result> {
        if options.collect_timing && self.queued == TIMING_QUEUE_SIZE {
            self.poll(device, swapchain, generation)?;
        } else {
            // Even an untimed present can make a previously unavailable domain calibratable.
            self.refresh_clock(device, swapchain, false)?;
        }

        let Some(domain) = self.domain else {
            return Ok(None);
        };
        let target_time = options
            .target_time
            .and_then(|target| self.clock?.timestamp(target))
            .unwrap_or_default();
        let collect = options.collect_timing && self.queued < TIMING_QUEUE_SIZE;
        if target_time == 0 && !collect {
            return Ok(None);
        }

        Ok(Some(raw::PresentTimingInfoEXT {
            flags: if target_time != 0 && options.nearest_refresh_cycle {
                raw::PresentTimingInfoFlagsEXT::PRESENT_AT_NEAREST_REFRESH_CYCLE
            } else {
                raw::PresentTimingInfoFlagsEXT::empty()
            },
            target_time,
            time_domain_id: domain.id,
            present_stage_queries: if collect {
                // Queue-end still yields a completed report for a dropped image.
                self.stage.flags() | raw::PresentStageFlagsEXT::QUEUE_OPERATIONS_END
            } else {
                raw::PresentStageFlagsEXT::empty()
            },
            target_time_domain_present_stage: self.stage.flags(),
            ..Default::default()
        }))
    }

    pub fn mark_present_queued(&mut self) {
        debug_assert!(self.queued < TIMING_QUEUE_SIZE);
        self.queued += 1;
    }

    fn poll(
        &mut self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
        generation: SwapchainGeneration,
    ) -> Result<(), vk::Result> {
        if self.queued == 0 {
            return self.refresh_clock(device, swapchain, false);
        }

        let functions = Device::presentation_timing(device).expect("missing present timing");
        let info = raw::PastPresentationTimingInfoEXT {
            swapchain: wsi::swapchain_handle(swapchain),
            flags: raw::PastPresentationTimingFlagsEXT::ALLOW_OUT_OF_ORDER_RESULTS,
            ..Default::default()
        };
        // At most two stages (the selected display stage and queue-end) are requested per present.
        let mut stage_times = [[raw::PresentStageTimeEXT::default(); 2]; TIMING_QUEUE_SIZE];
        let mut reports = [raw::PastPresentationTimingEXT::default(); TIMING_QUEUE_SIZE];
        for (report, stages) in reports.iter_mut().zip(&mut stage_times) {
            report.present_stage_count = stages.len() as u32;
            report.present_stages = stages.as_mut_ptr();
        }

        let mut properties = raw::PastPresentationTimingPropertiesEXT {
            presentation_timing_count: reports.len() as u32,
            presentation_timings: reports.as_mut_ptr(),
            ..Default::default()
        };
        let result =
            unsafe { (functions.past)(wsi::device_handle(device), &info, &mut properties) };
        match wsi::result(result) {
            vk::Result::SUCCESS | vk::Result::INCOMPLETE => {}
            err => return Err(err),
        }

        let previous_clock = self.clock;
        self.refresh_clock(
            device,
            swapchain,
            properties.time_domains_counter != self.domains_counter,
        )?;

        for (report, stages) in reports
            .iter()
            .zip(&stage_times)
            .take(properties.presentation_timing_count as usize)
        {
            if report.report_complete != vk::TRUE {
                continue;
            }
            self.queued = self.queued.saturating_sub(1);
            if report.present_id == 0 {
                continue;
            }

            let clock = self.clock.into_iter().chain(previous_clock).find(|clock| {
                clock.domain.id == report.time_domain_id && clock.domain.kind == report.time_domain
            });
            let scanout = stages
                .iter()
                .take(report.present_stage_count as usize)
                .find(|stage| stage.stage == self.stage.flags() && stage.time != 0)
                .and_then(|stage| clock?.instant(stage.time));

            if self.samples.len() == TIMING_QUEUE_SIZE {
                self.samples.pop_front();
            }
            self.samples.push_back(PresentTimingSample {
                id: PresentId {
                    generation,
                    id: report.present_id,
                    wait: self.wait,
                },
                scanout,
                stage: scanout.map(|_| self.stage),
            });
        }

        Ok(())
    }

    pub fn drain(
        &mut self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
        generation: SwapchainGeneration,
    ) -> Result<Vec<PresentTimingSample>, vk::Result> {
        self.poll(device, swapchain, generation)?;

        Ok(self.samples.drain(..).collect())
    }

    pub fn refresh(
        &self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
    ) -> Result<Option<PresentationRefresh>, vk::Result> {
        let functions = Device::presentation_timing(device).expect("missing present timing");
        let mut properties = raw::SwapchainTimingPropertiesEXT::default();
        let result = unsafe {
            (functions.refresh)(
                wsi::device_handle(device),
                wsi::swapchain_handle(swapchain),
                &mut properties,
                ptr::null_mut(),
            )
        };

        match wsi::result(result) {
            vk::Result::SUCCESS => Ok((properties.refresh_duration != 0
                && properties.refresh_interval != 0)
                .then(|| PresentationRefresh {
                    minimum: Duration::from_nanos(properties.refresh_duration),
                    variable: properties.refresh_interval == u64::MAX,
                })),
            vk::Result::NOT_READY => Ok(None),
            err => Err(err),
        }
    }
}

#[derive(Debug)]
pub(super) struct LowLatency {
    device: Device,
    next_marker_id: u64,
    paired_real_id: Option<u64>,
    pending: bool,
    semaphore: vk::Semaphore,
    sleep_allowed: bool,
    value: u64,
}

impl LowLatency {
    pub fn create(device: &Device, swapchain: vk::SwapchainKHR) -> Result<Self, vk::Result> {
        let mut timeline =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let semaphore = unsafe {
            device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                None,
            )?
        };
        let latency = Self {
            device: device.clone(),
            next_marker_id: 1,
            paired_real_id: None,
            pending: false,
            semaphore,
            sleep_allowed: true,
            value: 0,
        };
        let loader = Device::low_latency(device).expect("missing low latency");

        unsafe {
            loader.set_latency_sleep_mode(
                swapchain,
                Some(&vk::LatencySleepModeInfoNV::default().low_latency_mode(true)),
            )?;
        }

        Ok(latency)
    }

    pub fn markers(&mut self, options: PresentOptions) -> Option<LowLatencyMarkers> {
        if options.real_frame == options.generated_frame {
            self.paired_real_id = None;

            return None;
        }

        let id = self.next_marker_id;
        self.next_marker_id = id.checked_add(1)?;
        if options.generated_frame {
            self.paired_real_id = Some(self.next_marker_id);

            return Some(LowLatencyMarkers {
                id: self.next_marker_id,
                real: false,
                out_of_band: true,
            });
        }

        Some(LowLatencyMarkers {
            id,
            real: true,
            out_of_band: self.paired_real_id.take() == Some(id),
        })
    }

    pub fn mark_present_queued(&mut self) {
        self.sleep_allowed = true;
    }

    pub fn sleep(
        &mut self,
        swapchain: vk::SwapchainKHR,
        timeout: u64,
    ) -> Result<LatencySleepStatus, SwapchainError> {
        if !self.pending {
            if !self.sleep_allowed {
                return Ok(LatencySleepStatus::Skipped);
            }

            let value = self.value.checked_add(1).ok_or(SwapchainError::NotReady)?;
            let info = vk::LatencySleepInfoNV::default()
                .signal_semaphore(self.semaphore)
                .value(value);
            let loader = Device::low_latency(&self.device).expect("missing low latency");
            self.sleep_allowed = false;

            unsafe { loader.latency_sleep(swapchain, &info) }
                .map_err(map_swapchain_driver_error)?;
            self.value = value;
            self.pending = true;
        }

        match self.wait_pending(timeout) {
            Ok(()) => Ok(LatencySleepStatus::Signaled),
            Err(SwapchainError::Timeout) => Ok(LatencySleepStatus::TimedOut),
            Err(err) => Err(err),
        }
    }

    pub fn wait_pending(&mut self, timeout: u64) -> Result<(), SwapchainError> {
        if !self.pending {
            return Ok(());
        }

        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(slice::from_ref(&self.semaphore))
            .values(slice::from_ref(&self.value));
        unsafe { self.device.wait_semaphores(&info, timeout) }.map_err(|err| match err {
            vk::Result::TIMEOUT => SwapchainError::Timeout,
            err => map_swapchain_driver_error(err),
        })?;
        self.pending = false;

        Ok(())
    }
}

impl Drop for LowLatency {
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        match self.wait_pending(u64::MAX) {
            Ok(()) | Err(SwapchainError::DeviceLost) => unsafe {
                self.device.destroy_semaphore(self.semaphore, None);
            },
            Err(err) => warn!("unable to retire low-latency signal: {err:?}"),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LowLatencyMarkers {
    id: u64,
    real: bool,
    out_of_band: bool,
}

impl LowLatencyMarkers {
    pub fn start(self, device: &Device, swapchain: vk::SwapchainKHR) {
        if self.real {
            self.set(device, swapchain, vk::LatencyMarkerNV::PRESENT_START);
        }

        if self.out_of_band {
            self.set(
                device,
                swapchain,
                vk::LatencyMarkerNV::OUT_OF_BAND_PRESENT_START,
            );
        }
    }

    pub fn end(self, device: &Device, swapchain: vk::SwapchainKHR) {
        if self.out_of_band {
            self.set(
                device,
                swapchain,
                vk::LatencyMarkerNV::OUT_OF_BAND_PRESENT_END,
            );
        }

        if self.real {
            self.set(device, swapchain, vk::LatencyMarkerNV::PRESENT_END);
        }
    }

    fn set(self, device: &Device, swapchain: vk::SwapchainKHR, marker: vk::LatencyMarkerNV) {
        let loader = Device::low_latency(device).expect("missing low latency");
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(self.id)
            .marker(marker);

        unsafe { loader.set_latency_marker(swapchain, &info) };
    }
}
