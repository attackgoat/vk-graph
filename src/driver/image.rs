//! Image resource types

use {
    super::{
        DriverError, SharingMode, access_type_from_u8, access_type_into_u8, device::Device,
        format_aspect_mask, pipeline_stage_access_flags, sync::AccessType,
    },
    ash::vk::{self, Handle as _, ImageCreateInfo},
    derive_builder::Builder,
    gpu_allocator::{
        MemoryLocation,
        vulkan::{Allocation, AllocationCreateDesc, AllocationScheme},
    },
    log::{trace, warn},
    std::{
        collections::{HashMap, hash_map::Entry},
        fmt::{Debug, Formatter},
        marker::PhantomData,
        mem::take,
        ops::{Deref, DerefMut},
        sync::{
            Arc, OnceLock, Weak,
            atomic::{AtomicU16, AtomicU64, Ordering},
        },
        thread::panicking,
    },
};

#[cfg(feature = "parking_lot")]
use parking_lot::{Mutex, MutexGuard};

#[cfg(not(feature = "parking_lot"))]
use std::sync::{Mutex, MutexGuard};

pub(crate) const fn access_type_to_layout(access: AccessType) -> Option<vk::ImageLayout> {
    match access {
        AccessType::Nothing => None,
        AccessType::ColorAttachmentRead
        | AccessType::ColorAttachmentReadWrite
        | AccessType::ColorAttachmentWrite => Some(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        AccessType::DepthStencilAttachmentRead => {
            Some(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        }
        AccessType::DepthStencilAttachmentReadWrite | AccessType::DepthStencilAttachmentWrite => {
            Some(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        }
        AccessType::DepthAttachmentWriteStencilReadOnly => {
            Some(vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL)
        }
        AccessType::StencilAttachmentWriteDepthReadOnly => {
            Some(vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL)
        }
        AccessType::TransferRead => Some(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        AccessType::TransferWrite => Some(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        AccessType::VertexShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::FragmentShaderReadColorInputAttachment
        | AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::TessellationControlShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::TessellationEvaluationShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::GeometryShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::MeshShaderReadSampledImageOrUniformTexelBuffer
        | AccessType::TaskShaderReadSampledImageOrUniformTexelBuffer => {
            Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        }
        AccessType::FragmentShaderReadDepthStencilInputAttachment => {
            Some(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        }
        AccessType::Present => Some(vk::ImageLayout::PRESENT_SRC_KHR),
        _ => Some(vk::ImageLayout::GENERAL),
    }
}

const fn aspect_mask_at_ordinal(
    aspect_mask: vk::ImageAspectFlags,
    ordinal: u32,
) -> vk::ImageAspectFlags {
    // Common cases:
    // - COLOR with ordinal 0 -> COLOR
    // - DEPTH | STENCIL with ordinal 0 -> DEPTH
    // - DEPTH | STENCIL with ordinal 1 -> STENCIL
    let mut bits = aspect_mask.as_raw();
    let mut idx = 0;

    while bits != 0 {
        let bit = bits.trailing_zeros();
        if idx == ordinal {
            return vk::ImageAspectFlags::from_raw(1 << bit);
        }

        bits &= !(1 << bit);
        idx += 1;
    }

    vk::ImageAspectFlags::empty()
}

const fn aspect_ordinal(aspect_mask: vk::ImageAspectFlags, aspect: vk::ImageAspectFlags) -> u8 {
    let mut bits = aspect_mask.as_raw();
    let target = aspect.as_raw();
    let mut idx = 0;

    while bits != 0 {
        let bit = bits.trailing_zeros();
        if target == (1 << bit) {
            return idx;
        }

        bits &= !(1 << bit);
        idx += 1;
    }

    0
}

#[cfg(feature = "checked")]
fn assert_aspect_mask_supported(aspect_mask: vk::ImageAspectFlags) {
    use vk::ImageAspectFlags as A;

    const COLOR: A = A::COLOR;
    const DEPTH: A = A::DEPTH;
    const DEPTH_STENCIL: A = A::from_raw(A::DEPTH.as_raw() | A::STENCIL.as_raw());
    const STENCIL: A = A::STENCIL;

    assert!(matches!(
        aspect_mask,
        COLOR | DEPTH | DEPTH_STENCIL | STENCIL
    ));
}

pub(crate) fn image_subresource_range_contains(
    lhs: vk::ImageSubresourceRange,
    rhs: vk::ImageSubresourceRange,
) -> bool {
    lhs.aspect_mask.contains(rhs.aspect_mask)
        && lhs.base_array_layer <= rhs.base_array_layer
        && lhs.base_array_layer + lhs.layer_count >= rhs.base_array_layer + rhs.layer_count
        && lhs.base_mip_level <= rhs.base_mip_level
        && lhs.base_mip_level + lhs.level_count >= rhs.base_mip_level + rhs.level_count
}

pub(crate) fn image_subresource_range_intersection(
    lhs: vk::ImageSubresourceRange,
    rhs: vk::ImageSubresourceRange,
) -> Option<vk::ImageSubresourceRange> {
    if !image_subresource_range_intersects(lhs, rhs) {
        return None;
    }

    let aspect_mask = lhs.aspect_mask & rhs.aspect_mask;
    let base_array_layer = lhs.base_array_layer.max(rhs.base_array_layer);
    let end_array_layer =
        (lhs.base_array_layer + lhs.layer_count).min(rhs.base_array_layer + rhs.layer_count);
    let base_mip_level = lhs.base_mip_level.max(rhs.base_mip_level);
    let end_mip_level =
        (lhs.base_mip_level + lhs.level_count).min(rhs.base_mip_level + rhs.level_count);

    Some(vk::ImageSubresourceRange {
        aspect_mask,
        base_array_layer,
        layer_count: end_array_layer - base_array_layer,
        base_mip_level,
        level_count: end_mip_level - base_mip_level,
    })
}

pub(crate) fn image_subresource_range_intersects(
    lhs: vk::ImageSubresourceRange,
    rhs: vk::ImageSubresourceRange,
) -> bool {
    lhs.aspect_mask.intersects(rhs.aspect_mask)
        && lhs.base_array_layer < rhs.base_array_layer + rhs.layer_count
        && lhs.base_array_layer + lhs.layer_count > rhs.base_array_layer
        && lhs.base_mip_level < rhs.base_mip_level + rhs.level_count
        && lhs.base_mip_level + lhs.level_count > rhs.base_mip_level
}

fn swap_image_access_set(
    atomic: &AtomicU16,
    next_access: AccessType,
    accumulate_sampled_reads: bool,
) -> ImageAccessSet {
    let next = ImageAccessSet::from_access(next_access);
    if !accumulate_sampled_reads || !next.is_sampled_read() {
        return ImageAccessSet::from_raw(atomic.swap(next.raw(), Ordering::AcqRel));
    }

    let mut current = atomic.load(Ordering::Acquire);
    loop {
        let prev_access = ImageAccessSet::from_raw(current);
        let next = prev_access.after_access(next_access).raw();

        // A repeated sampled read has no new state to publish. Treat the load
        // as its linearization point rather than writing the same value back.
        if next == current {
            return prev_access;
        }

        match atomic.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return prev_access,
            Err(observed) => current = observed,
        }
    }
}

#[derive(Debug)]
enum Access {
    Dense(DenseAccess),
    DualAspect(DualAspectAccess),
    Uniform(UniformAccess),
}

impl Access {
    fn new(info: ImageInfo, access: AccessType) -> Self {
        let access = ImageAccessSet::from_access(access);
        let aspect_count = format_aspect_mask(info.format).as_raw().count_ones() as u8;

        if aspect_count == 1 && info.array_layer_count == 1 && info.mip_level_count == 1 {
            Self::Uniform(UniformAccess::new(access))
        } else if aspect_count == 2 && info.array_layer_count == 1 && info.mip_level_count == 1 {
            Self::DualAspect(DualAspectAccess::new(access))
        } else {
            Self::Dense(DenseAccess::new(access))
        }
    }

    fn with_access(
        &self,
        dense: &Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
        range: vk::ImageSubresourceRange,
        update: impl Fn(ImageAccessSet) -> ImageAccessSet,
    ) {
        let update_atomic = |atomic: &AtomicU16| {
            let _ = atomic.try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                Some(update(ImageAccessSet::from_raw(current)).raw())
            });
        };
        match self {
            Self::Uniform(access) => {
                update_atomic(&access.0);
            }
            Self::DualAspect(access) => {
                let aspects = format_aspect_mask(info.format);
                for range in ImageSubresourceRangeIter::new(range) {
                    update_atomic(&access.0[aspect_ordinal(aspects, range.aspect_mask) as usize]);
                }
            }
            Self::Dense(access) => {
                if access
                    .0
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                        // A promotion observed on retry must take the locked path instead.
                        if current & DenseAccess::STATE_MASK != 0 {
                            return None;
                        }

                        let previous = ImageAccessSet::from_raw(current & DenseAccess::ACCESS_MASK);
                        let next = update(previous);
                        (info.is_full_subresource_range(range) || next == previous)
                            .then_some((current & !DenseAccess::ACCESS_MASK) | next.raw())
                    })
                    .is_ok()
                {
                    return;
                }

                let dense = dense.lock();

                #[cfg(not(feature = "parking_lot"))]
                let dense = dense.expect("poisoned image dense lock");

                let mut dense = dense;
                access.ensure_dense(&mut dense, info);
                let mut map = DenseAccessMapGuard { access, dense };
                let mut cursor = DenseMapCursor::new(&map, range);

                while cursor.next_with(&mut map, &update).is_some() {}
            }
        }
    }

    fn replace<'a>(
        &'a self,
        dense: &'a Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
    ) -> AccessIter<'a> {
        self.swap_with(dense, info, next_access, access_range, false)
    }

    fn swap<'a>(
        &'a self,
        dense: &'a Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
    ) -> AccessIter<'a> {
        self.swap_with(dense, info, next_access, access_range, true)
    }

    fn swap_accesses<'a, I>(
        &'a self,
        dense_access: &'a Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
        accesses: I,
    ) -> impl Iterator<Item = (AccessType, ImageAccessSet, vk::ImageSubresourceRange)> + 'a
    where
        I: Iterator<Item = (AccessType, vk::ImageSubresourceRange, bool)> + 'a,
    {
        struct Iter<'a, I>
        where
            I: Iterator<Item = (AccessType, vk::ImageSubresourceRange, bool)>,
        {
            access: &'a Access,
            accesses: I,
            dense_access: &'a Mutex<Option<DenseMap<ImageAccessSet>>>,
            first_accesses: Option<DenseMap<bool>>,
            first_access_range: Option<vk::ImageSubresourceRange>,
            info: ImageInfo,
            current: Option<(AccessType, AccessIter<'a>)>,
            current_access: Option<(AccessType, bool, DenseMapCursor)>,
        }

        impl<I> Iterator for Iter<'_, I>
        where
            I: Iterator<Item = (AccessType, vk::ImageSubresourceRange, bool)>,
        {
            type Item = (AccessType, ImageAccessSet, vk::ImageSubresourceRange);

            fn next(&mut self) -> Option<Self::Item> {
                loop {
                    if let Some((next_access, iter)) = self.current.as_mut() {
                        if let Some((prev_access, range)) = iter.next() {
                            return Some((*next_access, prev_access, range));
                        }

                        self.current = None;
                    }

                    if let Some((next_access, preserve_sampled_reads, cursor)) =
                        self.current_access.as_mut()
                    {
                        if let Some((is_first_access, access_range)) =
                            cursor.next(self.first_accesses.as_mut().unwrap(), false)
                        {
                            let accesses = if is_first_access && !*preserve_sampled_reads {
                                self.access.replace(
                                    self.dense_access,
                                    self.info,
                                    *next_access,
                                    access_range,
                                )
                            } else {
                                self.access.swap(
                                    self.dense_access,
                                    self.info,
                                    *next_access,
                                    access_range,
                                )
                            };
                            self.current = Some((*next_access, accesses));

                            continue;
                        }

                        self.current_access = None;
                    }

                    let (next_access, access_range, preserve_sampled_reads) =
                        self.accesses.next()?;
                    let Some(first_access_range) = self.first_access_range else {
                        self.first_access_range = Some(access_range);
                        self.current = Some((
                            next_access,
                            if preserve_sampled_reads {
                                self.access.swap(
                                    self.dense_access,
                                    self.info,
                                    next_access,
                                    access_range,
                                )
                            } else {
                                self.access.replace(
                                    self.dense_access,
                                    self.info,
                                    next_access,
                                    access_range,
                                )
                            },
                        ));

                        continue;
                    };
                    let first_accesses = self.first_accesses.get_or_insert_with(|| {
                        let mut first_accesses = DenseMap::new(self.info, true);
                        first_accesses
                            .swap(false, first_access_range)
                            .for_each(drop);

                        first_accesses
                    });
                    self.current_access = Some((
                        next_access,
                        preserve_sampled_reads,
                        DenseMapCursor::new(first_accesses, access_range),
                    ));
                }
            }
        }

        impl<I> Drop for Iter<'_, I>
        where
            I: Iterator<Item = (AccessType, vk::ImageSubresourceRange, bool)>,
        {
            fn drop(&mut self) {
                while self.next().is_some() {}
            }
        }

        Iter {
            access: self,
            accesses,
            dense_access,
            first_accesses: None,
            first_access_range: None,
            info,
            current: None,
            current_access: None,
        }
    }

    fn swap_with<'a>(
        &'a self,
        dense: &'a Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
        accumulate_sampled_reads: bool,
    ) -> AccessIter<'a> {
        match self {
            Self::Uniform(uniform) => AccessIter::Uniform(Some(uniform.swap(
                next_access,
                access_range,
                accumulate_sampled_reads,
            ))),
            Self::DualAspect(dual) => AccessIter::DualAspect(DualAspectAccessIter::new(
                dual,
                info,
                next_access,
                access_range,
                accumulate_sampled_reads,
            )),
            Self::Dense(access) => {
                if let Some(previous) = access.try_swap_range(
                    next_access,
                    accumulate_sampled_reads,
                    info.is_full_subresource_range(access_range),
                ) {
                    return AccessIter::Uniform(Some((previous, access_range)));
                }

                let dense = dense.lock();

                #[cfg(not(feature = "parking_lot"))]
                let dense = dense.expect("poisoned image dense lock");

                let mut dense = dense;

                access.ensure_dense(&mut dense, info);

                AccessIter::DenseMap(ImageAccessSetMapIter::new(
                    DenseAccessMapGuard { access, dense },
                    next_access,
                    access_range,
                    accumulate_sampled_reads,
                ))
            }
        }
    }
}

enum AccessIter<'a> {
    DenseMap(ImageAccessSetMapIter<'a, DenseAccessMapGuard<'a>>),
    DualAspect(DualAspectAccessIter<'a>),
    Uniform(Option<(ImageAccessSet, vk::ImageSubresourceRange)>),
}

impl Drop for AccessIter<'_> {
    fn drop(&mut self) {
        while self.next().is_some() {}
    }
}

impl Iterator for AccessIter<'_> {
    type Item = (ImageAccessSet, vk::ImageSubresourceRange);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::DenseMap(iter) => iter.next(),
            Self::DualAspect(iter) => iter.next(),
            Self::Uniform(item) => item.take(),
        }
    }
}

#[derive(Debug)]
struct DenseAccess(AtomicU16);

impl DenseAccess {
    const ACCESS_MASK: u16 = ImageAccessSet::VALUE_MASK;
    const STATE_MASK: u16 = 0b11 << Self::STATE_SHIFT;
    const STATE_SHIFT: u16 = 13;

    fn new(access: ImageAccessSet) -> Self {
        Self(AtomicU16::new(
            (DenseAccessState::Uniform as u16) << Self::STATE_SHIFT | access.raw(),
        ))
    }

    fn ensure_dense(&self, dense: &mut Option<DenseMap<ImageAccessSet>>, info: ImageInfo) {
        if self.is_dense_active() {
            debug_assert!(dense.is_some());
            return;
        }

        self.set_promoting();
        let current = self.load();
        if let Some(map) = dense.as_mut() {
            // A demoted map keeps its allocation, but atomic uniform writes may have
            // changed the access since it was last used.
            map.reset_uniform(current);
        } else {
            *dense = Some(DenseMap::new(info, current));
        }
        self.set_dense();
    }

    fn is_dense_active(&self) -> bool {
        self.state() == DenseAccessState::Dense
    }

    fn load(&self) -> ImageAccessSet {
        ImageAccessSet::from_raw(self.0.load(Ordering::Acquire) & Self::ACCESS_MASK)
    }

    fn set_dense(&self) {
        let current = self.0.load(Ordering::Acquire);
        self.0.store(
            (current & !Self::STATE_MASK) | (DenseAccessState::Dense as u16) << Self::STATE_SHIFT,
            Ordering::Release,
        );
    }

    fn set_promoting(&self) {
        self.0.fetch_or(
            (DenseAccessState::Promoting as u16) << Self::STATE_SHIFT,
            Ordering::AcqRel,
        );
    }

    fn set_uniform(&self, next_access: ImageAccessSet) {
        self.0.store(
            (DenseAccessState::Uniform as u16) << Self::STATE_SHIFT | next_access.raw(),
            Ordering::Release,
        );
    }

    fn state(&self) -> DenseAccessState {
        match (self.0.load(Ordering::Acquire) >> Self::STATE_SHIFT) as u8 {
            0 => DenseAccessState::Uniform,
            1 => DenseAccessState::Promoting,
            2 => DenseAccessState::Dense,
            _ => unreachable!("invalid image dense access state"),
        }
    }

    fn try_swap_range(
        &self,
        next_access: AccessType,
        accumulate_sampled_reads: bool,
        whole_image: bool,
    ) -> Option<ImageAccessSet> {
        let mut current = self.0.load(Ordering::Acquire);
        loop {
            if current & Self::STATE_MASK != 0 {
                return None;
            }

            let prev_access = ImageAccessSet::from_raw(current & ImageAccessSet::VALUE_MASK);
            let next_access = if accumulate_sampled_reads {
                prev_access.after_access(next_access)
            } else {
                ImageAccessSet::from_access(next_access)
            };

            // An unchanged assignment publishes nothing. The acquire load above
            // linearizes it, including when promotion starts immediately afterward.
            if next_access == prev_access {
                return Some(prev_access);
            }

            if !whole_image {
                return None;
            }

            let packed =
                (DenseAccessState::Uniform as u16) << Self::STATE_SHIFT | next_access.raw();

            match self
                .0
                .compare_exchange_weak(current, packed, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Some(prev_access),
                Err(observed) => current = observed,
            }
        }
    }

    fn uses_dense(&self) -> bool {
        self.state() != DenseAccessState::Uniform
    }
}

struct DenseAccessMapGuard<'a> {
    access: &'a DenseAccess,
    dense: MutexGuard<'a, Option<DenseMap<ImageAccessSet>>>,
}

impl DenseAccessMapGuard<'_> {
    fn try_demote_to_uniform(&mut self) {
        let DenseAccessState::Dense = self.access.state() else {
            return;
        };

        let dense_map = self.dense.as_ref().expect("missing dense access state");
        let Some(access) = dense_map.uniform_value() else {
            return;
        };

        // Keep expanded storage for the next promotion. While uniform, the atomic
        // access is authoritative and may change without taking this lock.
        self.access.set_uniform(access);
    }
}

impl Deref for DenseAccessMapGuard<'_> {
    type Target = DenseMap<ImageAccessSet>;

    fn deref(&self) -> &Self::Target {
        self.dense.as_ref().expect("missing dense access state")
    }
}

impl DerefMut for DenseAccessMapGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.dense.as_mut().expect("missing dense access state")
    }
}

impl Drop for DenseAccessMapGuard<'_> {
    fn drop(&mut self) {
        self.try_demote_to_uniform();
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DenseAccessState {
    Uniform = 0,
    Promoting = 1,
    Dense = 2,
}

#[derive(Debug)]
pub(crate) struct DenseMap<V> {
    array_layer_count: u32,
    aspect_count: u8,
    mip_level_count: u32,
    // One value represents the entire image. Expanded storage counts unequal neighbors so
    // detecting a return to uniform state never requires a second full-image scan.
    values: Vec<V>,
    transitions: usize,
}

impl<V> DenseMap<V> {
    fn base_aspect_ordinal(&self, base_aspect_bit: u8) -> u8 {
        let stencil_bit = vk::ImageAspectFlags::STENCIL.as_raw().trailing_zeros() as u8;

        // DenseMap stores depth/stencil aspects as compact ordinals: depth = 0, stencil = 1
        (self.aspect_count == 2 && base_aspect_bit == stencil_bit) as u8
    }

    fn idx(&self, aspect: u8, array_layer: u32, mip_level: u32) -> usize {
        let idx = (array_layer * self.aspect_count as u32 * self.mip_level_count
            + mip_level * self.aspect_count as u32
            + aspect as u32) as _;

        #[cfg(feature = "checked")]
        assert!(
            idx < (self.array_layer_count * self.mip_level_count * self.aspect_count as u32)
                as usize,
            "idx={idx}, aspect={aspect}, layer={array_layer}, mip={mip_level}, aspect_count={}, mip_level_count={}, array_layer_count={}, len={}",
            self.aspect_count,
            self.mip_level_count,
            self.array_layer_count,
            self.values.len(),
        );

        idx
    }
}

impl<V: Copy> DenseMap<V> {
    pub(crate) fn new(info: ImageInfo, value: V) -> Self {
        let aspect_mask = format_aspect_mask(info.format);

        #[cfg(feature = "checked")]
        assert_aspect_mask_supported(aspect_mask);

        let aspect_count = aspect_mask.as_raw().count_ones() as u8;
        let array_layer_count = info.array_layer_count;
        let mip_level_count = info.mip_level_count;

        Self {
            array_layer_count,
            aspect_count,
            mip_level_count,
            values: vec![value],
            transitions: 0,
        }
    }

    fn reset_uniform(&mut self, value: V) {
        self.values[0] = value;
        self.values.truncate(1);
        self.transitions = 0;
    }

    fn subresource(&self, aspect: u8, array_layer: u32, mip_level: u32) -> V {
        let idx = self.idx(aspect, array_layer, mip_level);
        self.values[if self.values.len() == 1 { 0 } else { idx }]
    }
}

impl<V: Copy + PartialEq> DenseMap<V> {
    pub(crate) fn swap(
        &mut self,
        value: V,
        range: vk::ImageSubresourceRange,
    ) -> DenseMapIter<'_, &mut Self, V> {
        DenseMapIter::new(self, value, range)
    }

    fn uniform_value(&self) -> Option<V> {
        (self.transitions == 0).then(|| self.values[0])
    }

    fn set_value(&mut self, idx: usize, value: V) {
        let previous = self.values[idx];
        if previous == value {
            return;
        }

        for neighbor in [idx.checked_sub(1), idx.checked_add(1)]
            .into_iter()
            .flatten()
        {
            if let Some(&other) = self.values.get(neighbor) {
                self.transitions -= (previous != other) as usize;
                self.transitions += (value != other) as usize;
            }
        }

        self.values[idx] = value;
    }

    fn set_range(&mut self, value: V, range: vk::ImageSubresourceRange) {
        if self
            .uniform_value()
            .is_some_and(|previous| previous == value)
        {
            self.values.truncate(1);

            return;
        }

        if range.base_array_layer == 0
            && range.layer_count == self.array_layer_count
            && range.base_mip_level == 0
            && range.level_count == self.mip_level_count
            && range.aspect_mask.as_raw().count_ones() == self.aspect_count as u32
        {
            self.reset_uniform(value);

            return;
        }

        if self.values.len() == 1 {
            self.values.resize(
                (self.array_layer_count * self.mip_level_count * self.aspect_count as u32) as usize,
                self.values[0],
            );
        }

        let base_aspect =
            self.base_aspect_ordinal(range.aspect_mask.as_raw().trailing_zeros() as u8);
        for layer in range.base_array_layer..range.base_array_layer + range.layer_count {
            for mip in range.base_mip_level..range.base_mip_level + range.level_count {
                for aspect in
                    base_aspect..base_aspect + range.aspect_mask.as_raw().count_ones() as u8
                {
                    let idx = self.idx(aspect, layer, mip);
                    self.set_value(idx, value);
                }
            }
        }

        if self.transitions == 0 {
            self.values.truncate(1);
        }
    }
}

struct DenseMapCursor {
    range: DenseMapRange,
    array_layer: u32,
    aspect: u8,
    mip_level: u32,
}

impl DenseMapCursor {
    fn new<V>(map: &DenseMap<V>, range: vk::ImageSubresourceRange) -> Self {
        #[cfg(feature = "checked")]
        assert_aspect_mask_supported(range.aspect_mask);

        #[cfg(feature = "checked")]
        assert!(range.base_array_layer < map.array_layer_count);

        debug_assert!(range.base_mip_level < map.mip_level_count);
        debug_assert_ne!(range.layer_count, 0);
        debug_assert_ne!(range.level_count, 0);

        let aspect_count = range.aspect_mask.as_raw().count_ones() as _;

        debug_assert!(aspect_count <= map.aspect_count);

        let base_aspect_bit = range.aspect_mask.as_raw().trailing_zeros() as _;

        Self {
            array_layer: 0,
            aspect: 0,
            mip_level: 0,
            range: DenseMapRange {
                aspect_count,
                base_array_layer: range.base_array_layer,
                base_aspect_bit,
                base_mip_level: range.base_mip_level,
                layer_count: range.layer_count,
                level_count: range.level_count,
            },
        }
    }

    fn next<V>(&mut self, map: &mut DenseMap<V>, value: V) -> Option<(V, vk::ImageSubresourceRange)>
    where
        V: Copy + PartialEq,
    {
        self.next_with(map, |_| value)
    }

    fn next_with<V, F>(
        &mut self,
        map: &mut DenseMap<V>,
        update: F,
    ) -> Option<(V, vk::ImageSubresourceRange)>
    where
        V: Copy + PartialEq,
        F: FnOnce(V) -> V,
    {
        if self.aspect == self.range.aspect_count {
            return None;
        }

        let mut range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::from_raw(
                (1 << (self.range.base_aspect_bit + self.aspect)) as _,
            ),
            base_array_layer: self.range.base_array_layer + self.array_layer,
            base_mip_level: self.range.base_mip_level + self.mip_level,
            layer_count: 1,
            level_count: 1,
        };

        if self.aspect == 0
            && self.array_layer == 0
            && self.mip_level == 0
            && let Some(previous) = map.uniform_value()
        {
            range.aspect_mask = vk::ImageAspectFlags::from_raw(
                ((1 << self.range.aspect_count) - 1) << self.range.base_aspect_bit,
            );
            range.layer_count = self.range.layer_count;
            range.level_count = self.range.level_count;
            map.set_range(update(previous), range);
            self.aspect = self.range.aspect_count;

            return Some((previous, range));
        }

        let base_aspect_ordinal = map.base_aspect_ordinal(self.range.base_aspect_bit);
        let idx = map.idx(
            base_aspect_ordinal + self.aspect,
            range.base_array_layer,
            range.base_mip_level,
        );

        let prev_value = map.values[idx];
        let value = update(prev_value);
        map.set_value(idx, value);

        loop {
            self.mip_level += 1;
            self.mip_level %= self.range.level_count;
            if self.mip_level == 0 {
                break;
            }

            let idx = map.idx(
                base_aspect_ordinal + self.aspect,
                self.range.base_array_layer + self.array_layer,
                self.range.base_mip_level + self.mip_level,
            );
            if map.values[idx] != prev_value {
                return Some((prev_value, range));
            }

            map.set_value(idx, value);
            range.level_count += 1;
        }

        loop {
            self.array_layer += 1;
            self.array_layer %= self.range.layer_count;
            if self.array_layer == 0 {
                break;
            }

            if range.base_mip_level != self.range.base_mip_level {
                return Some((prev_value, range));
            }

            let array_layer = self.range.base_array_layer + self.array_layer;
            let end_mip_level = self.range.base_mip_level + self.range.level_count;

            for mip_level in self.range.base_mip_level..end_mip_level {
                let idx = map.idx(base_aspect_ordinal + self.aspect, array_layer, mip_level);
                let next_value = unsafe { *map.values.get_unchecked(idx) };
                if next_value != prev_value {
                    return Some((prev_value, range));
                }
            }

            for mip_level in self.range.base_mip_level..end_mip_level {
                let idx = map.idx(base_aspect_ordinal + self.aspect, array_layer, mip_level);
                map.set_value(idx, value);
            }

            range.layer_count += 1;
        }

        loop {
            self.aspect += 1;
            if self.aspect == self.range.aspect_count {
                return Some((prev_value, range));
            }

            // Only a complete layer/mip rectangle can absorb another whole aspect.
            if range.base_array_layer != self.range.base_array_layer
                || range.base_mip_level != self.range.base_mip_level
            {
                return Some((prev_value, range));
            }

            let end_array_layer = self.range.base_array_layer + self.range.layer_count;
            let end_mip_level = self.range.base_mip_level + self.range.level_count;

            for array_layer in self.range.base_array_layer..end_array_layer {
                for mip_level in self.range.base_mip_level..end_mip_level {
                    let idx = map.idx(base_aspect_ordinal + self.aspect, array_layer, mip_level);
                    let next_value = unsafe { *map.values.get_unchecked(idx) };
                    if next_value != prev_value {
                        return Some((prev_value, range));
                    }
                }
            }

            for array_layer in self.range.base_array_layer..end_array_layer {
                for mip_level in self.range.base_mip_level..end_mip_level {
                    let idx = map.idx(base_aspect_ordinal + self.aspect, array_layer, mip_level);
                    map.set_value(idx, value);
                }
            }

            range.aspect_mask = vk::ImageAspectFlags::from_raw(
                range.aspect_mask.as_raw() | (1 << (self.range.base_aspect_bit + self.aspect)),
            );
        }
    }
}

pub(crate) struct DenseMapIter<'a, M, V>
where
    M: DerefMut<Target = DenseMap<V>>,
    V: Copy + PartialEq,
{
    __: PhantomData<&'a mut DenseMap<V>>,
    cursor: DenseMapCursor,
    map: M,
    value: V,
}

impl<M, V> Drop for DenseMapIter<'_, M, V>
where
    M: DerefMut<Target = DenseMap<V>>,
    V: Copy + PartialEq,
{
    fn drop(&mut self) {
        while self.next().is_some() {}
    }
}

impl<'a, M, V: Copy + PartialEq> DenseMapIter<'a, M, V>
where
    M: DerefMut<Target = DenseMap<V>>,
{
    fn new(map: M, value: V, range: vk::ImageSubresourceRange) -> Self {
        let cursor = DenseMapCursor::new(&map, range);

        Self {
            __: PhantomData,
            cursor,
            map,
            value,
        }
    }
}

impl<'a, M, V: Copy + PartialEq> Iterator for DenseMapIter<'a, M, V>
where
    M: DerefMut<Target = DenseMap<V>>,
{
    type Item = (V, vk::ImageSubresourceRange);

    fn next(&mut self) -> Option<Self::Item> {
        self.cursor.next(&mut self.map, self.value)
    }
}

#[derive(Copy, Clone)]
struct DenseMapRange {
    aspect_count: u8,
    base_array_layer: u32,
    base_aspect_bit: u8,
    base_mip_level: u32,
    layer_count: u32,
    level_count: u32,
}

#[derive(Debug)]
struct DualAspectAccess([AtomicU16; 2]);

impl DualAspectAccess {
    fn new(access: ImageAccessSet) -> Self {
        Self([AtomicU16::new(access.raw()), AtomicU16::new(access.raw())])
    }

    fn load(&self, aspect_idx: usize) -> ImageAccessSet {
        ImageAccessSet::from_raw(self.0[aspect_idx].load(Ordering::Acquire))
    }
}

struct DualAspectAccessIter<'a> {
    accumulate_sampled_reads: bool,
    dual: &'a DualAspectAccess,
    format_aspect_mask: vk::ImageAspectFlags,
    next_access: AccessType,
    ranges: ImageSubresourceRangeIter,
}

impl<'a> DualAspectAccessIter<'a> {
    fn new(
        dual: &'a DualAspectAccess,
        info: ImageInfo,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
        accumulate_sampled_reads: bool,
    ) -> Self {
        debug_assert_eq!(access_range.base_array_layer, 0);
        debug_assert_eq!(access_range.base_mip_level, 0);
        debug_assert_eq!(access_range.layer_count, 1);
        debug_assert_eq!(access_range.level_count, 1);

        Self {
            accumulate_sampled_reads,
            dual,
            format_aspect_mask: format_aspect_mask(info.format),
            next_access,
            ranges: ImageSubresourceRangeIter::new(access_range),
        }
    }
}

impl ExactSizeIterator for DualAspectAccessIter<'_> {
    fn len(&self) -> usize {
        self.ranges.len()
    }
}

impl Iterator for DualAspectAccessIter<'_> {
    type Item = (ImageAccessSet, vk::ImageSubresourceRange);

    fn next(&mut self) -> Option<Self::Item> {
        let range = self.ranges.next()?;
        let aspect_idx = aspect_ordinal(self.format_aspect_mask, range.aspect_mask) as usize;
        let prev_access = swap_image_access_set(
            &self.dual.0[aspect_idx],
            self.next_access,
            self.accumulate_sampled_reads,
        );

        Some((prev_access, range))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ranges.size_hint()
    }
}

#[derive(Debug)]
struct ExclusiveSharing {
    image_set_queues: OnceLock<Box<Mutex<Vec<Weak<ImageSetQueue>>>>>,
    // Encoded owner or DENSE. All representation changes hold dense_sharing's mutex.
    uniform: AtomicU64,
}

impl ExclusiveSharing {
    // The reserved family cannot identify a real queue; distinct from Concurrent/Unknown.
    const DENSE: u64 = u64::MAX - 2;

    fn new(_info: ImageInfo) -> Self {
        let sharing = SharingMode::Exclusive(None);

        Self {
            uniform: AtomicU64::new(sharing.encode()),
            image_set_queues: OnceLock::new(),
        }
    }

    fn invalidate_image_set_queues(&self) {
        let Some(image_set_queues) = self.image_set_queues.get() else {
            return;
        };

        Self::lock_image_set_queues(image_set_queues).retain(|registered| {
            let Some(registered) = registered.upgrade() else {
                return false;
            };

            registered.invalidate();

            true
        });
    }

    #[cfg(test)]
    fn is_dense_sharing_active(&self) -> bool {
        self.uniform.load(Ordering::Acquire) == Self::DENSE
    }

    fn lock_image_set_queues(
        image_set_queues: &Mutex<Vec<Weak<ImageSetQueue>>>,
    ) -> MutexGuard<'_, Vec<Weak<ImageSetQueue>>> {
        let image_set_queues = image_set_queues.lock();

        #[cfg(not(feature = "parking_lot"))]
        let image_set_queues = image_set_queues.expect("poisoned image set queue lock");

        image_set_queues
    }

    fn promote_dense_sharing_and_set_ranges(
        &self,
        dense: &Mutex<Option<DenseMap<SharingMode>>>,
        info: ImageInfo,
        sharing: SharingMode,
        sharing_ranges: &[vk::ImageSubresourceRange],
    ) {
        #[cfg(test)]
        test::before_sharing_lock();

        let dense = dense.lock();

        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        let mut dense = dense;

        // Capture a preceding uniform CAS, or make a racing writer retry on the locked path.
        // Rechecking here also handles demotion while this writer waited for the mutex.
        // DENSE is stable under the mutex. Avoid a redundant read-modify-write for
        // already-mixed state; only promotion races with lock-free uniform writers.
        if self.uniform.load(Ordering::Acquire) != Self::DENSE {
            let current = SharingMode::decode(self.uniform.swap(Self::DENSE, Ordering::AcqRel));
            if let Some(map) = dense.as_mut() {
                // Reuse storage without trusting its stale owner after an atomic update.
                map.reset_uniform(current);
            } else {
                *dense = Some(DenseMap::new(info, current));
            }
        }

        let sharing_state = dense.as_mut().expect("missing dense sharing state");
        for &sharing_range in sharing_ranges {
            sharing_state.set_range(sharing, info.resolve_subresource_counts(sharing_range));
        }

        if let Some(owner) = sharing_state.uniform_value() {
            self.uniform.store(owner.encode(), Ordering::Release);
        }
    }

    fn register_image_set_queue(&self, queue: &Arc<ImageSetQueue>) {
        let mut found = false;
        let mut image_set_queues = Self::lock_image_set_queues(
            self.image_set_queues
                .get_or_init(|| Box::new(Mutex::new(Vec::new()))),
        );
        image_set_queues.retain(|registered| {
            let Some(registered) = registered.upgrade() else {
                return false;
            };

            found |= Arc::ptr_eq(&registered, queue);

            true
        });
        if !found {
            image_set_queues.push(Arc::downgrade(queue));
        }
    }

    fn set_ranges(
        &self,
        dense: &Mutex<Option<DenseMap<SharingMode>>>,
        info: ImageInfo,
        sharing: SharingMode,
        sharing_ranges: &[vk::ImageSubresourceRange],
    ) {
        if sharing_ranges.is_empty() {
            return;
        }

        // An unchanged assignment linearizes at this load; it does not publish state.
        let current = self.uniform.load(Ordering::Acquire);
        if current == sharing.encode() {
            return;
        }

        self.invalidate_image_set_queues();

        if sharing_ranges.len() == 1 && info.is_full_subresource_range(sharing_ranges[0]) {
            self.set_uniform_or_dense_sharing(dense, sharing, current);

            return;
        }

        self.promote_dense_sharing_and_set_ranges(dense, info, sharing, sharing_ranges);
    }

    fn set_uniform_or_dense_sharing(
        &self,
        dense: &Mutex<Option<DenseMap<SharingMode>>>,
        sharing: SharingMode,
        mut current: u64,
    ) {
        let encoded_sharing = sharing.encode();

        debug_assert_ne!(encoded_sharing, Self::DENSE);

        loop {
            if current == Self::DENSE {
                self.set_whole_locked(dense, sharing);
                return;
            }

            #[cfg(test)]
            if let Some(before_cas) = test::BEFORE_SHARING_CAS.with(|hook| hook.take()) {
                before_cas();
            }

            match self.uniform.compare_exchange(
                current,
                encoded_sharing,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => current = observed,
            }
        }
    }

    fn set_whole_locked(&self, dense: &Mutex<Option<DenseMap<SharingMode>>>, sharing: SharingMode) {
        #[cfg(test)]
        test::before_sharing_lock();

        let dense = dense.lock();

        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        let mut dense = dense;

        // Whole-image replacement needs no previous owner, even if another writer
        // demoted and updated the atomic owner while we waited for the mutex.
        dense
            .as_mut()
            .expect("missing dense sharing state")
            .reset_uniform(sharing);
        self.uniform.store(sharing.encode(), Ordering::Release);
    }

    fn unregister_image_set_queue(&self, queue: &Arc<ImageSetQueue>) {
        let Some(image_set_queues) = self.image_set_queues.get() else {
            return;
        };

        Self::lock_image_set_queues(image_set_queues).retain(|registered| {
            registered
                .upgrade()
                .is_some_and(|registered| !Arc::ptr_eq(&registered, queue))
        });
    }
}

/// Smart pointer handle to an [image] object.
///
/// Also contains information about the object.
///
/// ```no_run
/// # use ash::vk;
/// # use vk_graph::driver::sync::AccessType;
/// # use vk_graph::driver::DriverError;
/// # use vk_graph::driver::device::{Device, DeviceInfo};
/// # use vk_graph::driver::image::{Image, ImageInfo};
/// # fn main() -> Result<(), DriverError> {
/// # let device = Device::create(DeviceInfo::default())?;
/// let fmt = vk::Format::R8G8B8A8_UNORM;
/// let usage = vk::ImageUsageFlags::SAMPLED;
/// let info = ImageInfo::image_2d(320, 200, fmt, usage);
/// let my_img = Image::create(&device, info)?;
///
/// assert_eq!(my_img.info, info);
/// assert_ne!(my_img.handle, vk::Image::null());
/// # Ok(()) }
/// ```
///
/// [image]: https://registry.khronos.org/vulkan/specs/latest/man/html/VkImage.html
#[read_only::cast]
pub struct Image {
    access: Access,
    allocation: Option<Allocation>, // None when we don't own the image (Swapchain images)
    // Non-owning shortcut into image_view_cache, published and invalidated under its lock.
    default_image_view: AtomicU64,
    dense_access: Mutex<Option<DenseMap<ImageAccessSet>>>,
    dense_sharing: Mutex<Option<DenseMap<SharingMode>>>,

    /// The device which owns this image resource.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub device: Device,

    /// The native Vulkan resource handle of this image.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub handle: vk::Image,

    #[allow(clippy::type_complexity)]
    image_view_cache: Mutex<HashMap<ImageViewInfo, ImageView>>,

    /// Information used to create this resource.
    ///
    /// _Note:_ This field is read-only.
    #[readonly]
    pub info: ImageInfo,

    sharing: Sharing,
}

impl Image {
    /// Creates a new image on the given device.
    ///
    /// # Examples
    ///
    /// Basic usage:
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use ash::vk;
    /// # use vk_graph::driver::DriverError;
    /// # use vk_graph::driver::device::{Device, DeviceInfo};
    /// # use vk_graph::driver::image::{Image, ImageInfo};
    /// # fn main() -> Result<(), DriverError> {
    /// # let device = Device::create(DeviceInfo::default())?;
    /// let info = ImageInfo::image_2d(
    ///     32,
    ///     32,
    ///     vk::Format::R8G8B8A8_UNORM,
    ///     vk::ImageUsageFlags::SAMPLED,
    /// );
    /// let image = Image::create(&device, info)?;
    ///
    /// assert_ne!(image.handle, vk::Image::null());
    /// assert_eq!(image.info.width, 32);
    /// assert_eq!(image.info.height, 32);
    /// # Ok(()) }
    /// ```
    #[profiling::function]
    pub fn create(device: &Device, info: impl Into<ImageInfo>) -> Result<Self, DriverError> {
        let info = info.into();

        //trace!("create: {:?}", &info);
        trace!("create");

        if info.usage.is_empty() {
            return Err(DriverError::InvalidData);
        }

        let access = Access::new(info, AccessType::Nothing);

        let device = device.clone();
        let create_info: ImageCreateInfo = info.into();
        let create_info = if info.sharing_mode == vk::SharingMode::CONCURRENT {
            create_info.queue_family_indices(&device.physical.queue_family_indices)
        } else {
            create_info
        };
        let handle = unsafe {
            device.create_image(&create_info, None).map_err(|err| {
                warn!("unable to create image: {err}");

                DriverError::Unsupported
            })?
        };
        let requirements = unsafe { device.get_image_memory_requirements(handle) };
        let allocation_scheme = if info.alloc_dedicated {
            AllocationScheme::DedicatedImage(handle)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let allocation = {
            profiling::scope!("allocate");

            Device::with_allocator(&device, |allocator| {
                allocator
                    .allocate(&AllocationCreateDesc {
                        name: "image",
                        requirements,
                        location: info.memory_location(),
                        linear: false,
                        allocation_scheme,
                    })
                    .map_err(|err| {
                        warn!("unable to allocate image memory: {err}");

                        unsafe {
                            device.destroy_image(handle, None);
                        }

                        DriverError::from_alloc_err(err)
                    })
                    .and_then(|allocation| {
                        if let Err(err) = unsafe {
                            device.bind_image_memory(
                                handle,
                                allocation.memory(),
                                allocation.offset(),
                            )
                        } {
                            warn!("unable to bind image memory: {err}");

                            if let Err(err) = allocator.free(allocation) {
                                warn!("unable to free image allocation: {err}")
                            }

                            unsafe {
                                device.destroy_image(handle, None);
                            }

                            Err(DriverError::OutOfMemory)
                        } else {
                            Ok(allocation)
                        }
                    })
            })
        }?;

        debug_assert_ne!(handle, vk::Image::null());

        Ok(Self {
            access,
            allocation: Some(allocation),
            default_image_view: AtomicU64::new(0),
            dense_access: Mutex::new(None),
            dense_sharing: Mutex::new(None),
            device,
            handle,
            image_view_cache: Mutex::new(Default::default()),
            info,
            sharing: Sharing::new(info, info.sharing_mode),
        })
    }

    /// Consumes a Vulkan image created by some other library.
    ///
    /// The image is not destroyed automatically on drop, unlike images created through the
    /// [`Image::create`] function.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid [`vk::Image`] created from `device`, and `info` must accurately
    /// describe the image's format, extent, usage, sharing mode, and subresource counts. The caller
    /// remains responsible for keeping the handle and its memory backing valid until all wrappers
    /// created from this function are no longer used.
    #[profiling::function]
    pub unsafe fn from_raw(device: &Device, handle: vk::Image, info: impl Into<ImageInfo>) -> Self {
        let device = device.clone();
        let info = info.into();

        let access = Access::new(info, AccessType::Nothing);

        Self {
            access,
            allocation: None,
            default_image_view: AtomicU64::new(0),
            dense_access: Mutex::new(None),
            dense_sharing: Mutex::new(None),
            device,
            handle,
            image_view_cache: Mutex::new(Default::default()),
            info,
            sharing: Sharing::new(info, info.sharing_mode),
        }
    }

    /// Drops the given allocation, all views, and the handle.
    #[profiling::function]
    fn drop_allocation(&self, allocation: Allocation) {
        {
            profiling::scope!("views");

            drop(self.take_image_view_cache());
        }

        unsafe {
            self.device.destroy_image(self.handle, None);
        }

        {
            profiling::scope!("deallocate");

            Device::with_allocator(&self.device, |allocator| allocator.free(allocation))
        }
        .unwrap_or_else(|err| warn!("unable to free image allocation: {err}"));
    }

    pub(crate) fn register_image_set_queue(&self, queue: &Arc<ImageSetQueue>) {
        if let Sharing::Exclusive(sharing) = &self.sharing {
            sharing.register_image_set_queue(queue);
        }
    }

    /// Starts a new synchronization epoch for `access_range` and returns the preceding access.
    pub(crate) fn replace_access(
        &self,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
    ) -> impl Iterator<Item = (ImageAccessSet, vk::ImageSubresourceRange)> + '_ {
        let access_range = self.info.resolve_subresource_counts(access_range);

        #[cfg(feature = "checked")]
        {
            assert_aspect_mask_supported(access_range.aspect_mask);
            assert!(format_aspect_mask(self.info.format).contains(access_range.aspect_mask));
        }

        self.access
            .replace(&self.dense_access, self.info, next_access, access_range)
    }

    /// Sets the debugging name assigned to this image.
    pub fn set_debug_name(&self, name: impl AsRef<str>) {
        Device::try_set_debug_utils_object_name(&self.device, self.handle, &name);
        Device::try_set_private_data_object_name(
            &self.device,
            vk::ObjectType::IMAGE,
            self.handle,
            &name,
        );
    }

    pub(crate) fn set_sharing_ranges(
        &self,
        sharing: SharingMode,
        sharing_ranges: &[vk::ImageSubresourceRange],
    ) {
        self.sharing
            .set_ranges(&self.dense_sharing, self.info, sharing, sharing_ranges);
    }

    /// Keeps track of some next `access` which affects a `range` of this image.
    ///
    /// Returns the previous access for which a pipeline barrier should be used to prevent data
    /// corruption.
    pub(crate) fn swap_access(
        &self,
        next_access: AccessType,
        mut access_range: vk::ImageSubresourceRange,
    ) -> impl Iterator<Item = (ImageAccessSet, vk::ImageSubresourceRange)> + '_ {
        #[cfg(feature = "checked")]
        {
            assert_aspect_mask_supported(access_range.aspect_mask);

            assert!(format_aspect_mask(self.info.format).contains(access_range.aspect_mask));
        }

        if access_range.layer_count == vk::REMAINING_ARRAY_LAYERS {
            debug_assert!(access_range.base_array_layer < self.info.array_layer_count);

            access_range.layer_count = self.info.array_layer_count - access_range.base_array_layer
        }

        debug_assert!(
            access_range.base_array_layer + access_range.layer_count <= self.info.array_layer_count
        );

        if access_range.level_count == vk::REMAINING_MIP_LEVELS {
            debug_assert!(access_range.base_mip_level < self.info.mip_level_count);

            access_range.level_count = self.info.mip_level_count - access_range.base_mip_level
        }

        debug_assert!(
            access_range.base_mip_level + access_range.level_count <= self.info.mip_level_count
        );

        self.access
            .swap(&self.dense_access, self.info, next_access, access_range)
    }

    /// Starts one synchronization epoch and accumulates overlapping sampled reads within it.
    ///
    /// The input flag preserves preceding sampled readers when the corresponding barrier may be
    /// elided.
    pub(crate) fn swap_accesses<'a, I>(
        &'a self,
        accesses: I,
    ) -> impl Iterator<Item = (AccessType, ImageAccessSet, vk::ImageSubresourceRange)> + 'a
    where
        I: IntoIterator<Item = (AccessType, vk::ImageSubresourceRange, bool)>,
        I::IntoIter: 'a,
    {
        let info = self.info;

        #[cfg(feature = "checked")]
        let format_aspect_mask = format_aspect_mask(info.format);

        let accesses =
            accesses
                .into_iter()
                .map(move |(next_access, access_range, preserve_sampled_reads)| {
                    #[cfg(feature = "checked")]
                    {
                        assert_aspect_mask_supported(access_range.aspect_mask);

                        assert!(format_aspect_mask.contains(access_range.aspect_mask));
                    }

                    (
                        next_access,
                        info.resolve_subresource_counts(access_range),
                        preserve_sampled_reads,
                    )
                });

        self.access
            .swap_accesses(&self.dense_access, info, accesses)
    }

    /// Returns compact synchronization information for the image's current subresource accesses.
    pub fn sync_info(&self) -> ImageSyncInfo {
        ImageSyncInfo {
            subresources: ImageSyncInfo::compact_subresources(
                self.sync_info_with_sharing()
                    .map(|(subresource, sharing)| subresource.into_public(sharing)),
            ),
        }
    }

    #[inline]
    pub(crate) fn has_uniform_owner_in_family(&self, queue_family_index: u32) -> bool {
        let Sharing::Exclusive(exclusive) = &self.sharing else {
            return false;
        };
        let current = exclusive.uniform.load(Ordering::Acquire);

        current != ExclusiveSharing::DENSE
            && matches!(SharingMode::decode(current), SharingMode::Exclusive(Some((family, _)))
                if family == queue_family_index)
    }

    pub(crate) fn sync_info_with_sharing(
        &self,
    ) -> impl Iterator<Item = (ImageSubresourceSyncInfo, SharingMode)> {
        self.sync_info_with_sharing_range(vk::ImageSubresourceRange {
            aspect_mask: format_aspect_mask(self.info.format),
            base_mip_level: 0,
            level_count: self.info.mip_level_count,
            base_array_layer: 0,
            layer_count: self.info.array_layer_count,
        })
    }

    pub(crate) fn sync_info_with_sharing_range(
        &self,
        query_range: vk::ImageSubresourceRange,
    ) -> impl Iterator<Item = (ImageSubresourceSyncInfo, SharingMode)> {
        Self::sync_info_for_range(
            &self.access,
            &self.sharing,
            &self.dense_access,
            &self.dense_sharing,
            self.info,
            query_range,
        )
    }

    fn sync_info_for_range<'a>(
        access: &'a Access,
        sharing: &'a Sharing,
        dense_access: &'a Mutex<Option<DenseMap<ImageAccessSet>>>,
        dense_sharing: &'a Mutex<Option<DenseMap<SharingMode>>>,
        info: ImageInfo,
        query_range: vk::ImageSubresourceRange,
    ) -> impl Iterator<Item = (ImageSubresourceSyncInfo, SharingMode)> + 'a {
        #[derive(Clone, Copy)]
        enum SharingSource {
            Concurrent,
            Uniform(SharingMode),
            Dense,
        }

        let query_range = info.resolve_subresource_counts(query_range);
        let subresource_ranges = ImageSubresourceRangeIter::new(query_range);
        let format_aspect_mask = format_aspect_mask(info.format);
        #[derive(Clone, Copy)]
        enum AccessSource<'a> {
            Uniform(ImageAccessSet),
            DualAspect(&'a DualAspectAccess),
            Dense,
        }

        let mut access_source = match access {
            Access::Uniform(uniform) => AccessSource::Uniform(uniform.load()),
            Access::DualAspect(dual) => AccessSource::DualAspect(dual),
            Access::Dense(access) if access.uses_dense() => AccessSource::Dense,
            Access::Dense(access) => AccessSource::Uniform(access.load()),
        };
        let mut sharing_source = match sharing {
            Sharing::Concurrent => SharingSource::Concurrent,
            Sharing::Exclusive(exclusive) => {
                let current = exclusive.uniform.load(Ordering::Acquire);
                if current == ExclusiveSharing::DENSE {
                    SharingSource::Dense
                } else {
                    SharingSource::Uniform(SharingMode::decode(current))
                }
            }
        };

        let access_dense = if matches!(access_source, AccessSource::Dense) {
            #[cfg(test)]
            test::before_access_lock();

            let dense = dense_access.lock();

            #[cfg(not(feature = "parking_lot"))]
            let dense = dense.expect("poisoned image dense access lock");

            // A demoted map can be stale after a lock-free uniform update.
            let Access::Dense(access) = access else {
                unreachable!()
            };
            if !access.uses_dense() {
                access_source = AccessSource::Uniform(access.load());
            }

            Some(dense)
        } else {
            None
        };
        let sharing_dense = if matches!(sharing_source, SharingSource::Dense) {
            #[cfg(test)]
            test::before_sharing_lock();

            let dense = dense_sharing.lock();

            #[cfg(not(feature = "parking_lot"))]
            let dense = dense.expect("poisoned image dense sharing lock");

            let Sharing::Exclusive(exclusive) = sharing else {
                unreachable!()
            };
            let current = exclusive.uniform.load(Ordering::Acquire);
            if current != ExclusiveSharing::DENSE {
                // The inactive map may be stale after demotion and a subsequent atomic update.
                sharing_source = SharingSource::Uniform(SharingMode::decode(current));
            }

            Some(dense)
        } else {
            None
        };

        struct UniformSyncInfoIter {
            sync: ImageSubresourceSyncInfo,
            sharing: SharingMode,
            aspects: vk::ImageAspectFlags,
        }

        impl Iterator for UniformSyncInfoIter {
            type Item = (ImageSubresourceSyncInfo, SharingMode);

            fn next(&mut self) -> Option<Self::Item> {
                if self.aspects.is_empty() {
                    return None;
                }

                let aspect =
                    vk::ImageAspectFlags::from_raw(1 << self.aspects.as_raw().trailing_zeros());
                self.aspects &= !aspect;
                let mut sync = self.sync;
                sync.range.aspect_mask = aspect;

                Some((sync, self.sharing))
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                let len = self.len();

                (len, Some(len))
            }
        }

        impl ExactSizeIterator for UniformSyncInfoIter {
            fn len(&self) -> usize {
                self.aspects.as_raw().count_ones() as usize
            }
        }

        struct DenseSyncInfoIter<'a> {
            access_source: AccessSource<'a>,
            format_aspect_mask: vk::ImageAspectFlags,
            access_dense: Option<MutexGuard<'a, Option<DenseMap<ImageAccessSet>>>>,
            sharing_dense: Option<MutexGuard<'a, Option<DenseMap<SharingMode>>>>,
            sharing_source: SharingSource,
            subresource_ranges: ImageSubresourceRangeIter,
        }

        impl Iterator for DenseSyncInfoIter<'_> {
            type Item = (ImageSubresourceSyncInfo, SharingMode);

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                let range = self.subresource_ranges.next()?;
                let aspect = aspect_ordinal(self.format_aspect_mask, range.aspect_mask);
                let access = match self.access_source {
                    AccessSource::Uniform(access) => access,
                    AccessSource::DualAspect(dual) => dual.load(aspect as usize),
                    AccessSource::Dense => self
                        .access_dense
                        .as_ref()
                        .expect("missing dense access state")
                        .as_ref()
                        .expect("missing dense access map")
                        .subresource(aspect, range.base_array_layer, range.base_mip_level),
                };
                let sharing = match self.sharing_source {
                    SharingSource::Concurrent => SharingMode::Concurrent,
                    SharingSource::Uniform(sharing) => sharing,
                    SharingSource::Dense => self
                        .sharing_dense
                        .as_ref()
                        .expect("missing dense sharing state")
                        .as_ref()
                        .expect("missing dense sharing map")
                        .subresource(aspect, range.base_array_layer, range.base_mip_level),
                };

                Some((
                    ImageSubresourceSyncInfo::from_access_set(access, range),
                    sharing,
                ))
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.subresource_ranges.size_hint()
            }
        }

        impl ExactSizeIterator for DenseSyncInfoIter<'_> {
            fn len(&self) -> usize {
                self.subresource_ranges.len()
            }
        }

        enum SyncInfoIter<I> {
            Uniform(UniformSyncInfoIter),
            Dense(I),
        }

        impl<I> Iterator for SyncInfoIter<I>
        where
            I: Iterator<Item = (ImageSubresourceSyncInfo, SharingMode)>,
        {
            type Item = (ImageSubresourceSyncInfo, SharingMode);

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                match self {
                    Self::Uniform(iter) => iter.next(),
                    Self::Dense(iter) => iter.next(),
                }
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                match self {
                    Self::Uniform(iter) => iter.size_hint(),
                    Self::Dense(iter) => iter.size_hint(),
                }
            }
        }

        let uniform_sharing = match sharing_source {
            SharingSource::Concurrent => Some(SharingMode::Concurrent),
            SharingSource::Uniform(sharing) => Some(sharing),
            SharingSource::Dense => None,
        };

        struct CompactIter<I, P, M> {
            iter: I,
            pending: Option<(ImageSubresourceSyncInfo, SharingMode)>,
            can_merge: P,
            merge: M,
        }

        /*
        Lazily compacts adjacent iterator entries. Each pass is linear in the number of source
        entries and keeps only one pending entry, so it uses `O(1)` extra memory. The image sync
        iterator applies this twice: first to merge mip levels, then to merge array layers.
        */
        impl<I, P, M> CompactIter<I, P, M>
        where
            I: Iterator<Item = (ImageSubresourceSyncInfo, SharingMode)>,
            P: Fn(
                (ImageSubresourceSyncInfo, SharingMode),
                (ImageSubresourceSyncInfo, SharingMode),
            ) -> bool,
            M: Fn(
                &mut (ImageSubresourceSyncInfo, SharingMode),
                (ImageSubresourceSyncInfo, SharingMode),
            ),
        {
            fn new(iter: I, can_merge: P, merge: M) -> Self {
                Self {
                    iter,
                    pending: None,
                    can_merge,
                    merge,
                }
            }
        }

        impl<I, P, M> Iterator for CompactIter<I, P, M>
        where
            I: Iterator<Item = (ImageSubresourceSyncInfo, SharingMode)>,
            P: Fn(
                (ImageSubresourceSyncInfo, SharingMode),
                (ImageSubresourceSyncInfo, SharingMode),
            ) -> bool,
            M: Fn(
                &mut (ImageSubresourceSyncInfo, SharingMode),
                (ImageSubresourceSyncInfo, SharingMode),
            ),
        {
            type Item = (ImageSubresourceSyncInfo, SharingMode);

            fn next(&mut self) -> Option<Self::Item> {
                let mut pending = self.pending.take().or_else(|| self.iter.next())?;

                for next in self.iter.by_ref() {
                    if (self.can_merge)(pending, next) {
                        (self.merge)(&mut pending, next);
                    } else {
                        self.pending = Some(next);
                        return Some(pending);
                    }
                }

                Some(pending)
            }
        }

        let can_merge_mip_levels =
            |lhs: (ImageSubresourceSyncInfo, SharingMode),
             rhs: (ImageSubresourceSyncInfo, SharingMode)| {
                lhs.0.can_merge_mip_levels(rhs.0) && lhs.1 == rhs.1
            };
        let can_merge_array_layers =
            |lhs: (ImageSubresourceSyncInfo, SharingMode),
             rhs: (ImageSubresourceSyncInfo, SharingMode)| {
                lhs.0.can_merge_array_layers(rhs.0) && lhs.1 == rhs.1
            };
        let merge_array_layers =
            |lhs: &mut (ImageSubresourceSyncInfo, SharingMode),
             rhs: (ImageSubresourceSyncInfo, SharingMode)| {
                lhs.0.merge_array_layers(rhs.0);
            };
        let merge_mip_levels =
            |lhs: &mut (ImageSubresourceSyncInfo, SharingMode),
             rhs: (ImageSubresourceSyncInfo, SharingMode)| {
                lhs.0.merge_mip_levels(rhs.0);
            };

        if let (AccessSource::Uniform(access), Some(sharing)) = (access_source, uniform_sharing) {
            // These are already complete rectangles, one per aspect. Avoid both compaction
            // layers entirely, and dispatch dense iteration once per reported range, not cell.
            SyncInfoIter::Uniform(UniformSyncInfoIter {
                sync: ImageSubresourceSyncInfo::from_access_set(access, query_range),
                sharing,
                aspects: query_range.aspect_mask,
            })
        } else {
            let sync_infos = DenseSyncInfoIter {
                access_source,
                format_aspect_mask,
                access_dense,
                sharing_dense,
                sharing_source,
                subresource_ranges,
            };
            let mip_levels = CompactIter::new(sync_infos, can_merge_mip_levels, merge_mip_levels);

            SyncInfoIter::Dense(CompactIter::new(
                mip_levels,
                can_merge_array_layers,
                merge_array_layers,
            ))
        }
    }

    /// Produces a new `Image` sharing the same Vulkan handle with independent access tracking.
    ///
    /// The returned image retains the handle, device, and debug name of `self` but starts with
    /// no prior access history (`AccessType::Nothing`) and does not claim ownership of the image's
    /// memory backing. Internal caches are moved out of `self` so they are not duplicated.
    ///
    /// This is used to create separate tracking instances for swapchain images that may be
    /// used concurrently across different graph executions.
    ///
    /// # Safety
    ///
    /// The caller must ensure the Vulkan image handle remains valid for the lifetime of the
    /// returned `Image`. This function should only be called on swapchain images or other
    /// platform or extension images.
    #[profiling::function]
    pub unsafe fn to_detached(&self) -> Self {
        debug_assert!(self.allocation.is_none());

        let image_view_cache = self.take_image_view_cache();

        let Self { handle, info, .. } = *self;

        Self {
            access: Access::new(info, AccessType::Nothing),
            allocation: None,
            default_image_view: AtomicU64::new(0),
            dense_access: Mutex::new(None),
            dense_sharing: Mutex::new(None),
            device: self.device.clone(),
            handle,
            image_view_cache: Mutex::new(image_view_cache),
            info,
            sharing: Sharing::new(info, info.sharing_mode),
        }
    }

    pub(crate) fn unregister_image_set_queue(&self, queue: &Arc<ImageSetQueue>) {
        if let Sharing::Exclusive(sharing) = &self.sharing {
            sharing.unregister_image_set_queue(queue);
        }
    }

    /// Returns a cached Vulkan image view matching `info`.
    ///
    /// The returned handle remains valid until this image is dropped. Repeated calls with the same
    /// information return the same handle. Calling [`Self::to_detached`] transfers the view cache
    /// to the detached image, so callers must not retain handles across that unsafe operation.
    #[profiling::function]
    pub fn view(&self, info: ImageViewInfo) -> Result<vk::ImageView, DriverError> {
        let is_default = ImageViewInfo::from_image_info(self.info).is_ok_and(|key| key == info);
        if is_default {
            let handle = self.default_image_view.load(Ordering::Acquire);
            if handle != 0 {
                return Ok(vk::ImageView::from_raw(handle));
            }
        }

        self.with_image_view_cache(|cache| {
            let handle = match cache.entry(info) {
                Entry::Occupied(entry) => entry.get().image_view,
                Entry::Vacant(entry) => {
                    entry
                        .insert(ImageView::create(&self.device, info, self.handle)?)
                        .image_view
                }
            };

            if is_default {
                self.default_image_view
                    .store(handle.as_raw(), Ordering::Release);
            }

            Ok(handle)
        })
    }

    /// Transforms tracked access values in `range`.
    ///
    /// `update` must be side-effect-free and must not reenter access tracking: it can run under
    /// the dense lock, be retried after atomic contention, or cover multiple equal subresources.
    pub(crate) fn with_access(
        &self,
        range: vk::ImageSubresourceRange,
        update: impl Fn(ImageAccessSet) -> ImageAccessSet,
    ) {
        let range = self.info.resolve_subresource_counts(range);

        #[cfg(feature = "checked")]
        {
            assert_aspect_mask_supported(range.aspect_mask);
            assert!(format_aspect_mask(self.info.format).contains(range.aspect_mask));
        }

        self.access
            .with_access(&self.dense_access, self.info, range, update);
    }

    /// Sets the debugging name assigned to this image.
    pub fn with_debug_name(self, name: impl AsRef<str>) -> Self {
        self.set_debug_name(name);

        self
    }

    fn take_image_view_cache(&self) -> HashMap<ImageViewInfo, ImageView> {
        self.with_image_view_cache(|cache| {
            self.default_image_view.store(0, Ordering::Release);
            take(cache)
        })
    }

    fn with_image_view_cache<R>(
        &self,
        f: impl FnOnce(&mut HashMap<ImageViewInfo, ImageView>) -> R,
    ) -> R {
        let cache = self.image_view_cache.lock();

        #[cfg(not(feature = "parking_lot"))]
        let cache = cache.expect("poisoned image view lock");

        let mut cache = cache;

        f(&mut cache)
    }
}

impl Debug for Image {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let mut res = f.debug_struct(stringify!(Image));

        if let Some(debug_name) =
            &Device::private_data_object_name(&self.device, vk::ObjectType::IMAGE, self.handle)
        {
            res.field("debug_name", debug_name);
        }

        res.field("handle", &self.handle).finish_non_exhaustive()
    }
}

impl Drop for Image {
    // This function is not profiled because dropping the allocation may run during shutdown.
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        /*
        When allocation is Some, we allocated the image ourselves; otherwise somebody else owns this
        image and we should not destroy it. Usually it's the swapchain.
        */
        if let Some(allocation) = self.allocation.take() {
            Device::try_clear_private_data_object_name(
                &self.device,
                vk::ObjectType::IMAGE,
                self.handle,
            );
            Self::drop_allocation(self, allocation);
        } else {
            // Non-owned handles may already be invalid when their owner, such as a swapchain, has
            // been destroyed. Remove local metadata without issuing vkSetPrivateDataEXT.
            Device::forget_private_data_object_name(
                &self.device,
                vk::ObjectType::IMAGE,
                self.handle,
            );
        }
    }
}

impl Eq for Image {}

impl PartialEq for Image {
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct ImageAccessSet(u16);

impl ImageAccessSet {
    const ANY_SAMPLED_READ_BIT: u16 = 1 << 9;
    const SAMPLED_READ_BITS: u16 = (1 << 10) - 1;
    const SAMPLED_READ_TAG: u16 = 1 << 10;
    // Fixed-function depth/stencil resolves execute at color output, without using a color layout.
    const RESOLVE_READ_BIT: u16 = 1 << 11;
    const RESOLVE_WRITE_BIT: u16 = 1 << 12;
    const RESOLVE_BITS: u16 = Self::RESOLVE_READ_BIT | Self::RESOLVE_WRITE_BIT;
    const VALUE_MASK: u16 = Self::SAMPLED_READ_TAG | Self::SAMPLED_READ_BITS | Self::RESOLVE_BITS;

    pub(crate) const fn from_access(access: AccessType) -> Self {
        let sampled_read_bit = match access {
            AccessType::VertexShaderReadSampledImageOrUniformTexelBuffer => 1 << 0,
            AccessType::TessellationControlShaderReadSampledImageOrUniformTexelBuffer => 1 << 1,
            AccessType::TessellationEvaluationShaderReadSampledImageOrUniformTexelBuffer => 1 << 2,
            AccessType::GeometryShaderReadSampledImageOrUniformTexelBuffer => 1 << 3,
            AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer => 1 << 4,
            AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer => 1 << 5,
            AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer => 1 << 6,
            AccessType::MeshShaderReadSampledImageOrUniformTexelBuffer => 1 << 7,
            AccessType::TaskShaderReadSampledImageOrUniformTexelBuffer => 1 << 8,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer => Self::ANY_SAMPLED_READ_BIT,
            _ => 0,
        };

        if sampled_read_bit == 0 {
            Self(access_type_into_u8(access) as u16)
        } else {
            Self(Self::SAMPLED_READ_TAG | sampled_read_bit)
        }
    }

    const fn from_raw(raw: u16) -> Self {
        debug_assert!(raw & !Self::VALUE_MASK == 0);

        Self(raw)
    }

    pub(crate) const fn after_access(self, next_access: AccessType) -> Self {
        let next = Self::from_access(next_access);
        if !self.is_sampled_read() || !next.is_sampled_read() {
            return next;
        }

        let sampled_read_bits = (self.0 | next.0) & Self::SAMPLED_READ_BITS;
        if sampled_read_bits & Self::ANY_SAMPLED_READ_BIT != 0 {
            Self(Self::SAMPLED_READ_TAG | Self::ANY_SAMPLED_READ_BIT)
        } else {
            Self(Self::SAMPLED_READ_TAG | sampled_read_bits)
        }
    }

    pub(crate) const fn contains_sampled_read(self, access: AccessType) -> bool {
        let next = Self::from_access(access);
        if !self.is_sampled_read() || !next.is_sampled_read() {
            return false;
        }

        let previous_bits = self.0 & Self::SAMPLED_READ_BITS;
        let next_bits = next.0 & Self::SAMPLED_READ_BITS;

        previous_bits & Self::ANY_SAMPLED_READ_BIT != 0 || previous_bits & next_bits == next_bits
    }

    pub(crate) const fn depth_stencil_resolve_access(self) -> Option<AccessType> {
        match self.0 & Self::RESOLVE_BITS {
            Self::RESOLVE_READ_BIT => Some(AccessType::ColorAttachmentRead),
            Self::RESOLVE_WRITE_BIT => Some(AccessType::ColorAttachmentWrite),
            Self::RESOLVE_BITS => Some(AccessType::ColorAttachmentReadWrite),
            _ => None,
        }
    }

    pub(crate) const fn is_nothing(self) -> bool {
        self.0 & Self::RESOLVE_BITS == 0
            && matches!(self.non_sampled_access(), Some(AccessType::Nothing))
    }

    pub(crate) const fn is_sampled_read(self) -> bool {
        self.0 & Self::SAMPLED_READ_TAG != 0 && self.0 & Self::RESOLVE_BITS == 0
    }

    pub(crate) fn iter(self) -> ImageAccessSetIter {
        if let Some(access) = self.non_sampled_access() {
            ImageAccessSetIter {
                sampled_read_bits: 0,
                single_access: Some(access),
                resolve_access: self.depth_stencil_resolve_access(),
            }
        } else {
            ImageAccessSetIter {
                sampled_read_bits: self.0 & Self::SAMPLED_READ_BITS,
                single_access: None,
                resolve_access: self.depth_stencil_resolve_access(),
            }
        }
    }

    fn layout(self) -> Option<vk::ImageLayout> {
        self.non_sampled_access().map_or(
            Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            access_type_to_layout,
        )
    }

    pub(crate) const fn non_sampled_access(self) -> Option<AccessType> {
        if self.0 & Self::SAMPLED_READ_TAG != 0 {
            None
        } else {
            Some(access_type_from_u8(self.0 as u8))
        }
    }

    const fn raw(self) -> u16 {
        self.0
    }

    pub(crate) const fn with_depth_stencil_resolve(self, write: bool) -> Self {
        let bits = if write {
            Self::RESOLVE_WRITE_BIT
        } else {
            Self::RESOLVE_READ_BIT
        };

        Self(self.0 | bits)
    }

    pub(crate) const fn without_depth_stencil_resolve(self) -> Self {
        Self(self.0 & !Self::RESOLVE_BITS)
    }
}

impl Debug for ImageAccessSet {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if let Some(access) = self.non_sampled_access()
            && self.depth_stencil_resolve_access().is_none()
        {
            access.fmt(f)
        } else {
            f.debug_set().entries(self.iter()).finish()
        }
    }
}

pub(crate) struct ImageAccessSetIter {
    sampled_read_bits: u16,
    single_access: Option<AccessType>,
    resolve_access: Option<AccessType>,
}

impl ExactSizeIterator for ImageAccessSetIter {
    fn len(&self) -> usize {
        let base = if self.single_access.is_some()
            || self.sampled_read_bits & ImageAccessSet::ANY_SAMPLED_READ_BIT != 0
        {
            1
        } else {
            self.sampled_read_bits.count_ones() as usize
        };
        base + self.resolve_access.is_some() as usize
    }
}

impl Iterator for ImageAccessSetIter {
    type Item = AccessType;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(access) = self.single_access.take() {
            return Some(access);
        }

        if self.sampled_read_bits & ImageAccessSet::ANY_SAMPLED_READ_BIT != 0 {
            self.sampled_read_bits = 0;

            return Some(AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer);
        }

        if self.sampled_read_bits == 0 {
            return self.resolve_access.take();
        }

        let bit = self.sampled_read_bits.trailing_zeros();
        self.sampled_read_bits &= !(1 << bit);

        Some(match bit {
            0 => AccessType::VertexShaderReadSampledImageOrUniformTexelBuffer,
            1 => AccessType::TessellationControlShaderReadSampledImageOrUniformTexelBuffer,
            2 => AccessType::TessellationEvaluationShaderReadSampledImageOrUniformTexelBuffer,
            3 => AccessType::GeometryShaderReadSampledImageOrUniformTexelBuffer,
            4 => AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer,
            5 => AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer,
            6 => AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer,
            7 => AccessType::MeshShaderReadSampledImageOrUniformTexelBuffer,
            8 => AccessType::TaskShaderReadSampledImageOrUniformTexelBuffer,
            _ => unreachable!(),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();

        (len, Some(len))
    }
}

struct ImageAccessSetMapIter<'a, M>
where
    M: DerefMut<Target = DenseMap<ImageAccessSet>>,
{
    __: PhantomData<&'a mut DenseMap<ImageAccessSet>>,
    cursor: DenseMapCursor,
    map: M,
    accumulate_sampled_reads: bool,
    next_access: AccessType,
}

impl<'a, M> ImageAccessSetMapIter<'a, M>
where
    M: DerefMut<Target = DenseMap<ImageAccessSet>>,
{
    fn new(
        map: M,
        next_access: AccessType,
        range: vk::ImageSubresourceRange,
        accumulate_sampled_reads: bool,
    ) -> Self {
        let cursor = DenseMapCursor::new(&map, range);

        Self {
            __: PhantomData,
            cursor,
            map,
            accumulate_sampled_reads,
            next_access,
        }
    }
}

impl<M> Drop for ImageAccessSetMapIter<'_, M>
where
    M: DerefMut<Target = DenseMap<ImageAccessSet>>,
{
    fn drop(&mut self) {
        while self.next().is_some() {}
    }
}

impl<'a, M> Iterator for ImageAccessSetMapIter<'a, M>
where
    M: DerefMut<Target = DenseMap<ImageAccessSet>>,
{
    type Item = (ImageAccessSet, vk::ImageSubresourceRange);

    fn next(&mut self) -> Option<Self::Item> {
        let accumulate_sampled_reads = self.accumulate_sampled_reads;
        let next_access = self.next_access;

        self.cursor.next_with(&mut self.map, |prev_access| {
            if accumulate_sampled_reads {
                prev_access.after_access(next_access)
            } else {
                ImageAccessSet::from_access(next_access)
            }
        })
    }
}

/// Information used to create an [`Image`] instance.
///
/// See [`VkImageCreateInfo`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkImageCreateInfo.html).
#[derive(Builder, Clone, Copy, Debug, Hash, PartialEq, Eq)]
#[builder(
    build_fn(private, name = "fallible_build"),
    derive(Copy, Clone, Debug),
    pattern = "owned"
)]
pub struct ImageInfo {
    /// Specifies a dedicated memory allocation managed by the Vulkan driver and not by the
    /// internal memory allocation pool transient resources share.
    ///
    /// The driver may optimize access to dedicated images.
    #[builder(default)]
    pub alloc_dedicated: bool,

    /// The number of layers in the image.
    #[builder(default = "1")]
    pub array_layer_count: u32,

    /// Image extent of the Z axis, when describing a three dimensional image.
    #[builder(default)]
    pub depth: u32,

    /// A bitmask describing additional parameters of the image.
    ///
    /// See [`VkImageCreateFlagBits`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkImageCreateFlagBits.html).
    #[builder(default)]
    pub flags: vk::ImageCreateFlags,

    /// The format and type of the texel blocks that will be contained in the image.
    #[builder(default = "vk::Format::UNDEFINED")]
    pub format: vk::Format,

    /// Image extent of the Y axis, when describing a two or three dimensional image.
    #[builder(default)]
    pub height: u32,

    /// Specifies an image whose memory is host-visible and may be mapped for reads.
    ///
    /// Memory optimal for CPU readback of data may be used.
    ///
    #[builder(default)]
    pub host_readable: bool,

    /// Specifies an image whose memory is host-visible and may be mapped for writes.
    ///
    /// Memory optimal for uploading data to the GPU may be used.
    ///
    #[builder(default)]
    pub host_writable: bool,

    /// The number of levels of detail available for minified sampling of the image.
    #[builder(default = "1")]
    pub mip_level_count: u32,

    /// Specifies the number of [samples per texel].
    ///
    /// See [`VkImageCreateInfo`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkImageCreateInfo.html).
    #[builder(default = "SampleCount::Type1")]
    pub sample_count: SampleCount,

    /// Controls whether the image is accessible from a single queue family (`EXCLUSIVE`) or from
    /// multiple queue families concurrently (`CONCURRENT`).
    ///
    /// `EXCLUSIVE` (the default) restricts the image to a single queue family. This may enable
    /// driver optimizations but requires ownership transfers to use the image on a different queue
    /// family.
    ///
    /// Set to `CONCURRENT` when the image will be accessed from multiple queue families (e.g.
    /// graphics and compute on separate queues).
    ///
    /// See
    /// [`VkSharingMode`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkSharingMode.html)
    /// in the Vulkan specification.
    #[builder(default = "vk::SharingMode::EXCLUSIVE")]
    pub sharing_mode: vk::SharingMode,

    /// Specifies the tiling arrangement of the texel blocks in memory.
    ///
    /// The default value is [`vk::ImageTiling::OPTIMAL`].
    #[builder(default = "vk::ImageTiling::OPTIMAL")]
    pub tiling: vk::ImageTiling,

    /// The basic dimensionality of the image.
    ///
    /// Layers in array textures do not count as a dimension for the purposes of the image type.
    #[builder(default = "vk::ImageType::TYPE_2D")]
    pub image_type: vk::ImageType,

    /// A bitmask describing the intended usage of the image.
    ///
    /// See [`VkImageUsageFlagBits`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkImageUsageFlagBits.html).
    #[builder(default)]
    pub usage: vk::ImageUsageFlags,

    /// Image extent of the X axis.
    #[builder(default)]
    pub width: u32,
}

impl ImageInfo {
    /// Specifies a cube image.
    #[inline(always)]
    pub const fn cube(size: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> ImageInfo {
        let mut res = Self::new(vk::ImageType::TYPE_2D, size, size, 1, 6, format, usage);
        res.flags = vk::ImageCreateFlags::from_raw(
            vk::ImageCreateFlags::CUBE_COMPATIBLE.as_raw() | res.flags.as_raw(),
        );

        res
    }

    /// Specifies a one-dimensional image.
    #[inline(always)]
    pub const fn image_1d(size: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> ImageInfo {
        Self::new(vk::ImageType::TYPE_1D, size, 1, 1, 1, format, usage)
    }

    /// Specifies a two-dimensional image.
    #[inline(always)]
    pub const fn image_2d(
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> ImageInfo {
        Self::new(vk::ImageType::TYPE_2D, width, height, 1, 1, format, usage)
    }

    /// Specifies a two-dimensional image array.
    #[inline(always)]
    pub const fn image_2d_array(
        width: u32,
        height: u32,
        array_layer_count: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> ImageInfo {
        Self::new(
            vk::ImageType::TYPE_2D,
            width,
            height,
            1,
            array_layer_count,
            format,
            usage,
        )
    }

    /// Specifies a three-dimensional image.
    #[inline(always)]
    pub const fn image_3d(
        width: u32,
        height: u32,
        depth: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> ImageInfo {
        Self::new(
            vk::ImageType::TYPE_3D,
            width,
            height,
            depth,
            1,
            format,
            usage,
        )
    }

    #[inline(always)]
    const fn new(
        image_type: vk::ImageType,
        width: u32,
        height: u32,
        depth: u32,
        array_layer_count: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Self {
        Self {
            alloc_dedicated: false,
            image_type,
            width,
            height,
            depth,
            array_layer_count,
            format,
            usage,
            flags: vk::ImageCreateFlags::empty(),
            host_readable: false,
            host_writable: false,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            tiling: vk::ImageTiling::OPTIMAL,
            mip_level_count: 1,
            sample_count: SampleCount::Type1,
        }
    }

    /// Creates a default `ImageInfoBuilder`.
    pub fn builder() -> ImageInfoBuilder {
        Default::default()
    }

    /// Provides an `ImageViewInfo` for this format, type, aspect, array elements, and mip levels.
    pub fn into_image_view(self) -> ImageViewInfo {
        self.into()
    }

    pub(crate) fn resolve_subresource_counts(
        self,
        mut range: vk::ImageSubresourceRange,
    ) -> vk::ImageSubresourceRange {
        if range.layer_count == vk::REMAINING_ARRAY_LAYERS {
            range.layer_count = self.array_layer_count - range.base_array_layer;
        }

        if range.level_count == vk::REMAINING_MIP_LEVELS {
            range.level_count = self.mip_level_count - range.base_mip_level;
        }

        range
    }

    pub(crate) fn is_full_subresource_range(self, range: vk::ImageSubresourceRange) -> bool {
        range.aspect_mask == format_aspect_mask(self.format)
            && range.base_array_layer == 0
            && range.layer_count == self.array_layer_count
            && range.base_mip_level == 0
            && range.level_count == self.mip_level_count
    }

    /// Returns `true` if this image is an array.
    pub fn is_array(self) -> bool {
        self.array_layer_count > 1
    }

    /// Returns `true` if this image is a cube or cube array.
    pub fn is_cube(self) -> bool {
        self.image_type == vk::ImageType::TYPE_2D
            && self.width == self.height
            && self.depth == 1
            && self.array_layer_count >= 6
            && self.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
    }

    /// Returns `true` if this image is a cube array.
    pub fn is_cube_array(self) -> bool {
        self.is_cube() && self.array_layer_count > 6
    }

    /// Returns `true` if this information specifies host-visible memory.
    pub fn is_host_visible(self) -> bool {
        self.host_readable | self.host_writable
    }

    const fn memory_location(self) -> MemoryLocation {
        if self.host_writable {
            MemoryLocation::CpuToGpu
        } else if self.host_readable {
            MemoryLocation::GpuToCpu
        } else {
            MemoryLocation::GpuOnly
        }
    }

    /// Converts an `ImageInfo` into an `ImageInfoBuilder`.
    pub fn into_builder(self) -> ImageInfoBuilder {
        ImageInfoBuilder {
            array_layer_count: Some(self.array_layer_count),
            alloc_dedicated: Some(self.alloc_dedicated),
            depth: Some(self.depth),
            flags: Some(self.flags),
            format: Some(self.format),
            height: Some(self.height),
            host_readable: Some(self.host_readable),
            host_writable: Some(self.host_writable),
            mip_level_count: Some(self.mip_level_count),
            sample_count: Some(self.sample_count),
            sharing_mode: Some(self.sharing_mode),
            tiling: Some(self.tiling),
            image_type: Some(self.image_type),
            usage: Some(self.usage),
            width: Some(self.width),
        }
    }
}

impl From<ImageInfo> for vk::ImageCreateInfo<'_> {
    fn from(value: ImageInfo) -> Self {
        Self::default()
            .flags(value.flags)
            .image_type(value.image_type)
            .format(value.format)
            .extent(vk::Extent3D {
                width: value.width,
                height: value.height,
                depth: value.depth,
            })
            .mip_levels(value.mip_level_count)
            .array_layers(value.array_layer_count)
            .samples(value.sample_count.into())
            .tiling(value.tiling)
            .usage(value.usage)
            .sharing_mode(value.sharing_mode)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }
}

impl From<ImageInfoBuilder> for ImageInfo {
    fn from(info: ImageInfoBuilder) -> Self {
        info.build()
    }
}

impl From<ImageInfo> for vk::ImageSubresourceRange {
    fn from(info: ImageInfo) -> Self {
        let image_view_info: ImageViewInfo = info.into();

        image_view_info.into()
    }
}

impl ImageInfoBuilder {
    /// Builds a new `ImageInfo`.
    #[inline(always)]
    pub fn build(self) -> ImageInfo {
        self.fallible_build().expect("all fields have defaults")
    }

    /// Provides an `ImageViewInfo` for this format, type, aspect, array elements, and mip levels.
    pub fn into_image_view(self) -> ImageViewInfoBuilder {
        self.build().into_image_view().into_builder()
    }
}

/// The last queue to which every exclusive member of an image set was submitted.
///
/// Member queue updates invalidate this cache. Resources are externally synchronized, so
/// publication cannot race those updates.
#[derive(Debug)]
pub(crate) struct ImageSetQueue(AtomicU64);

impl ImageSetQueue {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(SharingMode::Exclusive(None).encode()))
    }

    fn invalidate(&self) {
        self.0
            .store(SharingMode::Exclusive(None).encode(), Ordering::Release);
    }

    pub(crate) fn publish(&self, queue: (u32, u32)) {
        self.0.store(
            SharingMode::Exclusive(Some(queue)).encode(),
            Ordering::Release,
        );
    }

    pub(crate) fn queue(&self) -> Option<(u32, u32)> {
        let SharingMode::Exclusive(queue) = SharingMode::decode(self.0.load(Ordering::Acquire))
        else {
            unreachable!("invalid image set queue")
        };

        queue
    }
}

struct ImageSubresourceRangeIter {
    aspect_mask: vk::ImageAspectFlags,
    aspect: u8,
    aspect_count: u8,
    array_layer: u32,
    end_array_layer: u32,
    base_array_layer: u32,
    base_mip_level: u32,
    mip_level: u32,
    end_mip_level: u32,
    remaining: usize,
}

impl ImageSubresourceRangeIter {
    fn new(range: vk::ImageSubresourceRange) -> Self {
        let aspect_mask = range.aspect_mask;
        let aspect_count = aspect_mask.as_raw().count_ones() as u8;

        Self {
            aspect_mask,
            aspect: 0,
            aspect_count,
            array_layer: range.base_array_layer,
            end_array_layer: range.base_array_layer + range.layer_count,
            base_array_layer: range.base_array_layer,
            base_mip_level: range.base_mip_level,
            mip_level: range.base_mip_level,
            end_mip_level: range.base_mip_level + range.level_count,
            remaining: aspect_count as usize
                * range.layer_count as usize
                * range.level_count as usize,
        }
    }
}

impl ExactSizeIterator for ImageSubresourceRangeIter {
    fn len(&self) -> usize {
        self.remaining
    }
}

impl Iterator for ImageSubresourceRangeIter {
    type Item = vk::ImageSubresourceRange;

    fn next(&mut self) -> Option<Self::Item> {
        if self.aspect >= self.aspect_count {
            return None;
        }

        let range = vk::ImageSubresourceRange {
            aspect_mask: aspect_mask_at_ordinal(self.aspect_mask, self.aspect as u32),
            base_array_layer: self.array_layer,
            layer_count: 1,
            base_mip_level: self.mip_level,
            level_count: 1,
        };

        self.mip_level += 1;
        if self.mip_level >= self.end_mip_level {
            self.mip_level = self.base_mip_level;
            self.array_layer += 1;
            if self.array_layer >= self.end_array_layer {
                self.array_layer = self.base_array_layer;
                self.aspect += 1;
            }
        }

        self.remaining -= 1;

        Some(range)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();

        (len, Some(len))
    }
}

/// Synchronization information for one accessed image subresource range.
#[derive(Clone, Copy, Debug)]
pub struct ImageSubresourceSyncInfo {
    /// Access types performed by `stage_mask`.
    pub access_mask: vk::AccessFlags,

    /// Required image layout for the next external use, when one is defined.
    pub layout: Option<vk::ImageLayout>,

    /// Queue-family ownership for this subresource, when exclusive ownership is known.
    pub queue_family_index: Option<u32>,

    /// The tracked image subresource range.
    pub range: vk::ImageSubresourceRange,

    /// Pipeline stages that access this `range`.
    pub stage_mask: vk::PipelineStageFlags,
}

impl ImageSubresourceSyncInfo {
    fn can_merge_array_layers(self, other: Self) -> bool {
        self.same_sync(other)
            && self.range.aspect_mask == other.range.aspect_mask
            && self.range.base_mip_level == other.range.base_mip_level
            && self.range.level_count == other.range.level_count
            && self.range.base_array_layer + self.range.layer_count == other.range.base_array_layer
    }

    fn can_merge_mip_levels(self, other: Self) -> bool {
        self.same_sync(other)
            && self.range.aspect_mask == other.range.aspect_mask
            && self.range.base_array_layer == other.range.base_array_layer
            && self.range.layer_count == other.range.layer_count
            && self.range.base_mip_level + self.range.level_count == other.range.base_mip_level
    }

    fn from_access_set(access_set: ImageAccessSet, range: vk::ImageSubresourceRange) -> Self {
        let (stage_mask, access_mask) = access_set.iter().fold(
            (vk::PipelineStageFlags::empty(), vk::AccessFlags::empty()),
            |(stage_mask, access_mask), access| {
                let (access_stage_mask, access_mask_for_type) = pipeline_stage_access_flags(access);

                (
                    stage_mask | access_stage_mask,
                    access_mask | access_mask_for_type,
                )
            },
        );

        Self {
            access_mask,
            layout: access_set.layout(),
            queue_family_index: None,
            range,
            stage_mask,
        }
    }

    fn into_public(self, sharing: SharingMode) -> Self {
        Self {
            queue_family_index: match sharing {
                SharingMode::Concurrent | SharingMode::Exclusive(None) => None,
                SharingMode::Exclusive(Some((queue_family_index, _))) => Some(queue_family_index),
            },
            ..self
        }
    }

    fn merge_array_layers(&mut self, other: Self) {
        self.range.layer_count += other.range.layer_count;
    }

    fn merge_mip_levels(&mut self, other: Self) {
        self.range.level_count += other.range.level_count;
    }

    fn same_sync(self, other: Self) -> bool {
        self.access_mask == other.access_mask
            && self.layout == other.layout
            && self.queue_family_index == other.queue_family_index
            && self.stage_mask == other.stage_mask
    }
}

/// Synchronization information for an image.
#[derive(Clone, Debug)]
pub struct ImageSyncInfo {
    /// Access state for the tracked image subresource ranges.
    pub subresources: Box<[ImageSubresourceSyncInfo]>,
}

impl ImageSyncInfo {
    fn compact_subresources(
        subresources: impl IntoIterator<Item = ImageSubresourceSyncInfo>,
    ) -> Box<[ImageSubresourceSyncInfo]> {
        let mut mip_levels = Vec::new();

        for sync_info in subresources {
            if let Some(prev) = mip_levels.last_mut()
                && ImageSubresourceSyncInfo::can_merge_mip_levels(*prev, sync_info)
            {
                prev.merge_mip_levels(sync_info);
            } else {
                mip_levels.push(sync_info);
            }
        }

        let mut array_layers = Vec::with_capacity(mip_levels.len());

        for sync_info in mip_levels {
            if let Some(prev) = array_layers.last_mut()
                && ImageSubresourceSyncInfo::can_merge_array_layers(*prev, sync_info)
            {
                prev.merge_array_layers(sync_info);
            } else {
                array_layers.push(sync_info);
            }
        }

        array_layers.into_boxed_slice()
    }

    /// Compacts adjacent subresource entries with identical synchronization requirements.
    ///
    /// This is opt-in because some callers may prefer the exact per-range snapshot produced by the
    /// internal access tracker.
    ///
    /// Runs in linear time over `subresources`. Image compaction performs two passes, first merging
    /// adjacent mip levels and then adjacent array layers, and uses temporary vector storage for
    /// each pass.
    pub fn compact(&mut self) {
        let subresources = take(&mut self.subresources);
        self.subresources = Self::compact_subresources(subresources);
    }

    /// Returns a compacted copy of this synchronization snapshot.
    ///
    /// This has the same linear-time and temporary-storage characteristics as [`Self::compact`],
    /// but consumes and returns the snapshot for use in iterator chains or expression-oriented code.
    pub fn into_compacted(mut self) -> Self {
        self.compact();
        self
    }
}

struct ImageView {
    device: Device,
    image_view: vk::ImageView,
}

impl ImageView {
    #[profiling::function]
    fn create(
        device: &Device,
        info: impl Into<ImageViewInfo>,
        image: vk::Image,
    ) -> Result<Self, DriverError> {
        let info = info.into();
        let device = device.clone();
        let create_info = vk::ImageViewCreateInfo::default()
            .view_type(info.view_type)
            .format(info.format)
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::G,
                b: vk::ComponentSwizzle::B,
                a: vk::ComponentSwizzle::A,
            })
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: info.aspect_mask,
                base_array_layer: info.base_array_layer,
                base_mip_level: info.base_mip_level,
                level_count: info.mip_level_count,
                layer_count: info.array_layer_count,
            });

        let image_view =
            unsafe { device.create_image_view(&create_info, None) }.map_err(|err| {
                warn!("unable to create image view: {err}");

                DriverError::Unsupported
            })?;

        Ok(Self { device, image_view })
    }
}

impl Drop for ImageView {
    #[profiling::function]
    fn drop(&mut self) {
        if panicking() {
            return;
        }

        unsafe {
            self.device.destroy_image_view(self.image_view, None);
        }
    }
}

/// Information used to reinterpret an existing [`Image`] instance.
///
/// See [`VkImageViewCreateInfo`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkImageViewCreateInfo.html).
#[derive(Builder, Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[builder(
    build_fn(private, name = "fallible_build"),
    derive(Clone, Copy, Debug),
    pattern = "owned"
)]
pub struct ImageViewInfo {
    /// The number of layers that will be contained in the view.
    ///
    /// The default value is `vk::REMAINING_ARRAY_LAYERS`.
    #[builder(default = "vk::REMAINING_ARRAY_LAYERS")]
    pub array_layer_count: u32,

    /// The portion of the image that will be contained in the view.
    #[builder(default = "vk::ImageAspectFlags::COLOR")]
    pub aspect_mask: vk::ImageAspectFlags,

    /// The first array layer that will be contained in the view.
    #[builder(default)]
    pub base_array_layer: u32,

    /// The first mip level that will be contained in the view.
    #[builder(default)]
    pub base_mip_level: u32,

    /// The format and type of the texel blocks that will be contained in the view.
    #[builder(default = "vk::Format::UNDEFINED")]
    pub format: vk::Format,

    /// The number of mip levels that will be contained in the view.
    ///
    /// The default value is `vk::REMAINING_MIP_LEVELS`.
    #[builder(default = "vk::REMAINING_MIP_LEVELS")]
    pub mip_level_count: u32,

    /// The basic dimensionality of the view.
    #[builder(default = "vk::ImageViewType::TYPE_2D")]
    pub view_type: vk::ImageViewType,
}

impl ImageViewInfo {
    /// Specifies a default view with the given `format` and `view_type` values.
    ///
    /// # Note
    ///
    /// Automatically sets [`aspect_mask`](Self::aspect_mask) to a suggested value.
    #[inline(always)]
    pub const fn new(format: vk::Format, view_type: vk::ImageViewType) -> ImageViewInfo {
        Self {
            array_layer_count: vk::REMAINING_ARRAY_LAYERS,
            aspect_mask: format_aspect_mask(format),
            base_array_layer: 0,
            base_mip_level: 0,
            format,
            mip_level_count: vk::REMAINING_MIP_LEVELS,
            view_type,
        }
    }

    /// Converts an `ImageViewInfo` into an `ImageViewInfoBuilder`.
    pub fn into_builder(self) -> ImageViewInfoBuilder {
        ImageViewInfoBuilder {
            array_layer_count: Some(self.array_layer_count),
            aspect_mask: Some(self.aspect_mask),
            base_array_layer: Some(self.base_array_layer),
            base_mip_level: Some(self.base_mip_level),
            format: Some(self.format),
            mip_level_count: Some(self.mip_level_count),
            view_type: Some(self.view_type),
        }
    }
}

impl From<ImageInfo> for ImageViewInfo {
    fn from(info: ImageInfo) -> Self {
        Self::from_image_info(info).expect("unsupported image type for image view info")
    }
}

impl ImageViewInfo {
    /// Creates an image view description from image creation info.
    pub fn from_image_info(info: ImageInfo) -> Result<Self, DriverError> {
        Ok(Self {
            array_layer_count: info.array_layer_count,
            aspect_mask: format_aspect_mask(info.format),
            base_array_layer: 0,
            base_mip_level: 0,
            format: info.format,
            mip_level_count: info.mip_level_count,
            view_type: match (info.image_type, info.array_layer_count) {
                (vk::ImageType::TYPE_1D, 1) => vk::ImageViewType::TYPE_1D,
                (vk::ImageType::TYPE_1D, _) => vk::ImageViewType::TYPE_1D_ARRAY,
                (vk::ImageType::TYPE_2D, 1) => vk::ImageViewType::TYPE_2D,
                (vk::ImageType::TYPE_2D, 6)
                    if info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) =>
                {
                    vk::ImageViewType::CUBE
                }
                (vk::ImageType::TYPE_2D, _)
                    if info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                        && info.array_layer_count > 6 =>
                {
                    vk::ImageViewType::CUBE_ARRAY
                }
                (vk::ImageType::TYPE_2D, _) => vk::ImageViewType::TYPE_2D_ARRAY,
                (vk::ImageType::TYPE_3D, _) => vk::ImageViewType::TYPE_3D,
                _ => {
                    warn!(
                        "invalid image view source info: image type {:?} with {} array layers",
                        info.image_type, info.array_layer_count
                    );

                    return Err(DriverError::InvalidData);
                }
            },
        })
    }
}

impl From<ImageViewInfoBuilder> for ImageViewInfo {
    fn from(info: ImageViewInfoBuilder) -> Self {
        info.build()
    }
}

impl From<ImageViewInfo> for vk::ImageSubresourceRange {
    fn from(info: ImageViewInfo) -> Self {
        Self {
            aspect_mask: info.aspect_mask,
            base_mip_level: info.base_mip_level,
            base_array_layer: info.base_array_layer,
            layer_count: info.array_layer_count,
            level_count: info.mip_level_count,
        }
    }
}

impl ImageViewInfoBuilder {
    /// Builds a new `ImageViewInfo`.
    #[inline(always)]
    pub fn build(self) -> ImageViewInfo {
        self.fallible_build().expect("all fields have defaults")
    }
}

/// Specifies sample counts supported for an image used for storage operation.
///
/// Values must not exceed the device limits specified by the physical device properties.
///
/// See [`VkSampleCountFlagBits`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkSampleCountFlagBits.html).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum SampleCount {
    /// Single image sample. This is the usual mode.
    ///
    /// This is the default value.
    #[default]
    Type1,

    /// Multiple image samples.
    Type2,

    /// Multiple image samples.
    Type4,

    /// Multiple image samples.
    Type8,

    /// Multiple image samples.
    Type16,

    /// Multiple image samples.
    Type32,

    /// Multiple image samples.
    Type64,
}

impl SampleCount {
    /// Returns `true` when the value represents a single sample mode.
    pub fn is_single(self) -> bool {
        matches!(self, Self::Type1)
    }

    /// Returns `true` when the value represents a multiple sample mode.
    pub fn is_multiple(self) -> bool {
        matches!(
            self,
            Self::Type2 | Self::Type4 | Self::Type8 | Self::Type16 | Self::Type32 | Self::Type64
        )
    }
}

impl From<SampleCount> for vk::SampleCountFlags {
    fn from(sample_count: SampleCount) -> Self {
        match sample_count {
            SampleCount::Type1 => Self::TYPE_1,
            SampleCount::Type2 => Self::TYPE_2,
            SampleCount::Type4 => Self::TYPE_4,
            SampleCount::Type8 => Self::TYPE_8,
            SampleCount::Type16 => Self::TYPE_16,
            SampleCount::Type32 => Self::TYPE_32,
            SampleCount::Type64 => Self::TYPE_64,
        }
    }
}

#[derive(Debug)]
enum Sharing {
    Concurrent,
    Exclusive(ExclusiveSharing),
}

impl Sharing {
    fn new(info: ImageInfo, sharing_mode: vk::SharingMode) -> Self {
        if sharing_mode == vk::SharingMode::CONCURRENT {
            Self::Concurrent
        } else {
            Self::Exclusive(ExclusiveSharing::new(info))
        }
    }

    fn set_ranges(
        &self,
        dense: &Mutex<Option<DenseMap<SharingMode>>>,
        info: ImageInfo,
        sharing: SharingMode,
        sharing_ranges: &[vk::ImageSubresourceRange],
    ) {
        let Self::Exclusive(exclusive) = self else {
            return;
        };

        exclusive.set_ranges(dense, info, sharing, sharing_ranges);
    }
}

#[derive(Debug)]
struct UniformAccess(AtomicU16);

impl UniformAccess {
    fn new(access: ImageAccessSet) -> Self {
        Self(AtomicU16::new(access.raw()))
    }

    fn load(&self) -> ImageAccessSet {
        ImageAccessSet::from_raw(self.0.load(Ordering::Acquire))
    }

    fn swap(
        &self,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
        accumulate_sampled_reads: bool,
    ) -> (ImageAccessSet, vk::ImageSubresourceRange) {
        debug_assert_eq!(access_range.base_array_layer, 0);
        debug_assert_eq!(access_range.base_mip_level, 0);
        debug_assert_eq!(access_range.layer_count, 1);
        debug_assert_eq!(access_range.level_count, 1);
        debug_assert_eq!(access_range.aspect_mask.as_raw().count_ones(), 1);

        self.swap_range(next_access, access_range, accumulate_sampled_reads)
    }

    fn swap_range(
        &self,
        next_access: AccessType,
        access_range: vk::ImageSubresourceRange,
        accumulate_sampled_reads: bool,
    ) -> (ImageAccessSet, vk::ImageSubresourceRange) {
        let prev_access = swap_image_access_set(&self.0, next_access, accumulate_sampled_reads);

        (prev_access, access_range)
    }
}

#[doc(hidden)]
pub mod bench {
    use super::*;

    pub struct SwapAccessBenchHarness {
        access: Access,
        dense_access: Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
    }

    impl SwapAccessBenchHarness {
        pub fn new(layers: u32, mips: u32, format: vk::Format) -> Self {
            let info = ImageInfo::image_2d(1, 1, format, vk::ImageUsageFlags::empty())
                .into_builder()
                .array_layer_count(layers)
                .mip_level_count(mips)
                .build();
            Self {
                access: Access::new(info, AccessType::Nothing),
                dense_access: Mutex::new(None),
                info,
            }
        }

        pub fn swap_access(
            &self,
            next_access: AccessType,
            mut access_range: vk::ImageSubresourceRange,
        ) -> Vec<(u16, vk::ImageSubresourceRange)> {
            #[cfg(feature = "checked")]
            {
                assert_aspect_mask_supported(access_range.aspect_mask);
                assert!(format_aspect_mask(self.info.format).contains(access_range.aspect_mask));
            }

            if access_range.layer_count == vk::REMAINING_ARRAY_LAYERS {
                debug_assert!(access_range.base_array_layer < self.info.array_layer_count);
                access_range.layer_count =
                    self.info.array_layer_count - access_range.base_array_layer;
            }

            debug_assert!(
                access_range.base_array_layer + access_range.layer_count
                    <= self.info.array_layer_count
            );

            if access_range.level_count == vk::REMAINING_MIP_LEVELS {
                debug_assert!(access_range.base_mip_level < self.info.mip_level_count);
                access_range.level_count = self.info.mip_level_count - access_range.base_mip_level;
            }

            debug_assert!(
                access_range.base_mip_level + access_range.level_count <= self.info.mip_level_count
            );

            self.access
                .swap(&self.dense_access, self.info, next_access, access_range)
                .map(|(access, range)| (access.raw(), range))
                .collect()
        }

        pub fn swap_accesses(
            &self,
            accesses: impl IntoIterator<Item = (AccessType, vk::ImageSubresourceRange)>,
            preserve_sampled_reads: bool,
        ) -> u16 {
            let info = self.info;
            self.access
                .swap_accesses(
                    &self.dense_access,
                    info,
                    accesses.into_iter().map(move |(access, range)| {
                        (
                            access,
                            info.resolve_subresource_counts(range),
                            preserve_sampled_reads,
                        )
                    }),
                )
                .fold(0, |checksum, (_, access, _)| checksum ^ access.raw())
        }

        /// Swap and consume the iterator without allocating a result vector.
        pub fn swap_checksum(
            &self,
            next_access: AccessType,
            range: vk::ImageSubresourceRange,
        ) -> (u16, usize) {
            self.access
                .swap(&self.dense_access, self.info, next_access, range)
                .fold((0, 0), |(checksum, count), (previous, _)| {
                    (checksum ^ previous.raw(), count + 1)
                })
        }
    }

    /// CPU-only access to the production ownership tracker and synchronization snapshot path.
    #[cfg(feature = "bench-internals")]
    pub struct OwnershipBenchHarness {
        sharing: Sharing,
        dense: Mutex<Option<DenseMap<SharingMode>>>,
        access: Access,
        dense_access: Mutex<Option<DenseMap<ImageAccessSet>>>,
        info: ImageInfo,
        queue: Option<Arc<ImageSetQueue>>,
    }

    #[cfg(feature = "bench-internals")]
    impl OwnershipBenchHarness {
        pub fn new(layers: u32, mips: u32) -> Self {
            let info = ImageInfo::image_2d(
                1,
                1,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::empty(),
            )
            .into_builder()
            .array_layer_count(layers)
            .mip_level_count(mips)
            .build();
            Self {
                sharing: Sharing::new(info, vk::SharingMode::EXCLUSIVE),
                dense: Mutex::new(None),
                access: Access::new(info, AccessType::TransferRead),
                dense_access: Mutex::new(None),
                info,
                queue: None,
            }
        }

        // Benchmarks use one cell or the full image; mapping cells this way retains mip boundaries.
        pub fn set(&self, owner: u32, start: u32, count: u32) {
            let whole = count == self.info.array_layer_count * self.info.mip_level_count;
            assert!(count == 1 || whole);
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_array_layer(start / self.info.mip_level_count)
                .base_mip_level(start % self.info.mip_level_count)
                .layer_count(if whole {
                    self.info.array_layer_count
                } else {
                    1
                })
                .level_count(if whole { self.info.mip_level_count } else { 1 });
            self.sharing.set_ranges(
                &self.dense,
                self.info,
                SharingMode::Exclusive(Some((owner, 0))),
                &[range],
            );
        }

        pub fn register_queue(&mut self, owner: u32) {
            let queue = Arc::new(ImageSetQueue::new());
            queue.publish((owner, 0));
            let Sharing::Exclusive(sharing) = &self.sharing else {
                unreachable!()
            };
            sharing.register_image_set_queue(&queue);
            self.queue = Some(queue);
        }

        pub fn read(&self) -> (u64, usize) {
            Image::sync_info_for_range(
                &self.access,
                &self.sharing,
                &self.dense_access,
                &self.dense,
                self.info,
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(self.info.array_layer_count)
                    .level_count(self.info.mip_level_count),
            )
            .fold((0, 0), |(checksum, count), (sync, owner)| {
                (
                    checksum
                        ^ owner.encode()
                        ^ sync.range.layer_count as u64
                        ^ sync.range.level_count as u64,
                    count + 1,
                )
            })
        }
    }
}

#[cfg(test)]
mod test {
    use {
        super::*,
        rand::{Rng, SeedableRng, rngs::SmallRng},
        std::ops::Range,
    };

    std::thread_local! {
        static BEFORE_ACCESS_LOCK: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
        pub(super) static BEFORE_SHARING_CAS: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
        static BEFORE_SHARING_LOCK: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
        static SHARING_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn before_access_lock() {
        if let Some(hook) = BEFORE_ACCESS_LOCK.with(|hook| hook.take()) {
            hook();
        }
    }

    pub(super) fn before_sharing_lock() {
        SHARING_LOCKS.with(|count| count.set(count.get() + 1));
        if let Some(hook) = BEFORE_SHARING_LOCK.with(|hook| hook.take()) {
            hook();
        }
    }

    #[test]
    fn image_sharing_waiters_recheck_after_demotion() {
        use vk::ImageAspectFlags as A;
        let info = image_subresource(vk::Format::D32_SFLOAT_S8_UINT, 2, 2);
        let whole = image_subresource_range(A::DEPTH | A::STENCIL, 0..2, 0..2);
        let partial = image_subresource_range(A::DEPTH, 0..1, 0..1);
        let owner = SharingMode::Exclusive(Some((2, 1)));
        let latest = SharingMode::Exclusive(Some((2, 0)));
        for writer in 0..3 {
            let sharing = Arc::new(Sharing::new(info, vk::SharingMode::EXCLUSIVE));
            let dense = Arc::new(Mutex::new(None));
            sharing.set_ranges(&dense, info, owner, &[partial]);
            let other = sharing.clone();
            let other_dense = dense.clone();
            BEFORE_SHARING_LOCK.with(|hook| {
                hook.set(Some(Box::new(move || {
                    other.set_ranges(&other_dense, info, owner, &[whole]);
                    other.set_ranges(&other_dense, info, latest, &[whole]);
                })))
            });
            if writer != 0 {
                sharing.set_ranges(
                    &dense,
                    info,
                    owner,
                    &[if writer == 2 { whole } else { partial }],
                );
            }
            let access = Access::new(info, AccessType::TransferRead);
            let dense_access = Mutex::new(None);
            for (snapshot, actual) in
                Image::sync_info_for_range(&access, &sharing, &dense_access, &dense, info, whole)
            {
                for cell in ImageSubresourceRangeIter::new(snapshot.range) {
                    let changed = writer == 2
                        || (writer == 1 && super::image_subresource_range_contains(partial, cell));
                    assert_eq!(actual, if changed { owner } else { latest });
                }
            }
        }
    }

    #[test]
    fn image_sharing_repromotion_retains_storage_and_refreshes_owner() {
        use vk::ImageAspectFlags as A;
        let info = image_subresource(vk::Format::D32_SFLOAT_S8_UINT, 4, 3);
        let whole = image_subresource_range(A::DEPTH | A::STENCIL, 0..4, 0..3);
        let partial = image_subresource_range(A::STENCIL, 1..3, 1..2);
        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense = Mutex::new(None);
        let owner = SharingMode::Exclusive(Some((2, 1)));
        let latest = SharingMode::Exclusive(Some((2, 0)));
        sharing.set_ranges(&dense, info, owner, &[partial]);
        let storage = {
            let map = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let map = map.unwrap();
            let map = map.as_ref().unwrap();
            (map.values.as_ptr(), map.values.capacity())
        };
        for _ in 0..8 {
            sharing.set_ranges(&dense, info, owner, &[whole]);
            sharing.set_ranges(&dense, info, latest, &[whole]);
            sharing.set_ranges(&dense, info, owner, &[partial]);
            let map = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let map = map.unwrap();
            let map = map.as_ref().unwrap();
            assert_eq!((map.values.as_ptr(), map.values.capacity()), storage);
            for aspect in 0..2 {
                for layer in 0..4 {
                    for mip in 0..3 {
                        let changed = aspect == 1 && (1..3).contains(&layer) && mip == 1;
                        assert_eq!(
                            map.subresource(aspect, layer, mip),
                            if changed { owner } else { latest }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn image_sharing_whole_update_retries_after_promotion() {
        use vk::ImageAspectFlags as A;
        let info = image_subresource(vk::Format::D32_SFLOAT_S8_UINT, 2, 2);
        let sharing = Arc::new(Sharing::new(info, vk::SharingMode::EXCLUSIVE));
        let dense = Arc::new(Mutex::new(None));
        let owner = SharingMode::Exclusive(Some((2, 1)));
        let other = sharing.clone();
        let other_dense = dense.clone();
        BEFORE_SHARING_CAS.with(|hook| {
            hook.set(Some(Box::new(move || {
                other.set_ranges(
                    &other_dense,
                    info,
                    SharingMode::Exclusive(Some((2, 0))),
                    &[image_subresource_range(A::DEPTH, 0..1, 0..1)],
                );
            })))
        });
        sharing.set_ranges(
            &dense,
            info,
            owner,
            &[image_subresource_range(A::DEPTH | A::STENCIL, 0..2, 0..2)],
        );
        let Sharing::Exclusive(exclusive) = sharing.as_ref() else {
            unreachable!()
        };
        assert_eq!(exclusive.uniform.load(Ordering::Acquire), owner.encode());
    }

    trait IntoImageAccessSet {
        fn into_access_set(self) -> ImageAccessSet;
    }

    impl IntoImageAccessSet for AccessType {
        fn into_access_set(self) -> ImageAccessSet {
            ImageAccessSet::from_access(self)
        }
    }

    impl IntoImageAccessSet for ImageAccessSet {
        fn into_access_set(self) -> ImageAccessSet {
            self
        }
    }

    // ImageSubresourceRange does not implement PartialEq
    fn assert_access_ranges_eq<L: IntoImageAccessSet, R: IntoImageAccessSet>(
        lhs: (L, vk::ImageSubresourceRange),
        rhs: (R, vk::ImageSubresourceRange),
    ) {
        assert_eq!(
            (
                lhs.0.into_access_set(),
                lhs.1.aspect_mask,
                lhs.1.base_array_layer,
                lhs.1.layer_count,
                lhs.1.base_mip_level,
                lhs.1.level_count
            ),
            (
                rhs.0.into_access_set(),
                rhs.1.aspect_mask,
                rhs.1.base_array_layer,
                rhs.1.layer_count,
                rhs.1.base_mip_level,
                rhs.1.level_count
            )
        );
    }

    fn assert_access_set_eq(access_set: ImageAccessSet, expected: &[AccessType]) {
        assert_eq!(access_set.iter().collect::<Vec<_>>(), expected);
    }

    fn image_sync_subresource(
        aspect_mask: vk::ImageAspectFlags,
        array_layers: Range<u32>,
        mip_levels: Range<u32>,
    ) -> ImageSubresourceSyncInfo {
        ImageSubresourceSyncInfo {
            access_mask: vk::AccessFlags::SHADER_READ,
            layout: Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            queue_family_index: None,
            range: image_subresource_range(aspect_mask, array_layers, mip_levels),
            stage_mask: vk::PipelineStageFlags::COMPUTE_SHADER,
        }
    }

    #[test]
    fn depth_resolve_scopes_preserve_layout_and_subresource_epochs() {
        use vk::ImageAspectFlags as A;

        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        for (format, aspects) in [
            (vk::Format::D32_SFLOAT, A::DEPTH),
            (vk::Format::D32_SFLOAT_S8_UINT, A::DEPTH),
            (vk::Format::D32_SFLOAT_S8_UINT, A::STENCIL),
            (vk::Format::D32_SFLOAT_S8_UINT, A::DEPTH | A::STENCIL),
        ] {
            for (layers, mips, partial, heterogeneous) in [
                (1, 1, false, false),
                (3, 2, false, false),
                (3, 2, true, false),
                (3, 2, false, true),
                (3, 2, true, true),
            ] {
                for base in [
                    AccessType::DepthStencilAttachmentReadWrite,
                    AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer,
                ] {
                    for annotations in [&[false][..], &[true], &[false, true], &[true, false]] {
                        let info = image_subresource(format, layers, mips);
                        let whole =
                            image_subresource_range(format_aspect_mask(format), 0..layers, 0..mips);
                        let touched = if partial {
                            image_subresource_range(aspects, 1..2, 1..2)
                        } else {
                            image_subresource_range(aspects, 0..layers, 0..mips)
                        };
                        let access = Access::new(info, base);
                        let dense = Mutex::new(None);
                        let mut base_set = ImageAccessSet::from_access(base);
                        if base_set.is_sampled_read() {
                            access
                                .swap(&dense, info, compute_read, whole)
                                .for_each(drop);
                            base_set = base_set.after_access(compute_read);
                        }
                        let history = image_subresource_range(A::DEPTH, 1..2, 1..2);
                        if heterogeneous {
                            access
                                .replace(&dense, info, AccessType::TransferWrite, history)
                                .for_each(drop);
                            assert!(
                                matches!(&access, Access::Dense(state) if state.is_dense_active())
                            );
                        }
                        // Repetition is idempotent, and read/write annotations compose in either order.
                        for &write in annotations.iter().chain(annotations.iter()) {
                            access.with_access(&dense, info, touched, |previous| {
                                previous.with_depth_stencil_resolve(write)
                            });
                        }
                        for cell in ImageSubresourceRangeIter::new(whole) {
                            let previous = access
                                .replace(&dense, info, AccessType::TransferRead, cell)
                                .collect::<Vec<_>>();
                            assert_eq!(previous.len(), 1);
                            let (set, range) = previous[0];
                            assert_access_ranges_eq((set, range), (set, cell));
                            let expected_base = if heterogeneous
                                && super::image_subresource_range_intersects(cell, history)
                            {
                                ImageAccessSet::from_access(AccessType::TransferWrite)
                            } else {
                                base_set
                            };
                            let resolved = super::image_subresource_range_intersects(touched, cell);
                            let resolve_access = if !resolved {
                                None
                            } else if annotations.len() == 2 {
                                Some(AccessType::ColorAttachmentReadWrite)
                            } else if annotations[0] {
                                Some(AccessType::ColorAttachmentWrite)
                            } else {
                                Some(AccessType::ColorAttachmentRead)
                            };
                            assert_eq!(set.without_depth_stencil_resolve(), expected_base);
                            assert_eq!(set.depth_stencil_resolve_access(), resolve_access);
                            assert_eq!(
                                set.is_sampled_read(),
                                !resolved && expected_base.is_sampled_read(),
                                "resolve scopes prohibit reader elision"
                            );
                            let mut expected = expected_base.iter().collect::<Vec<_>>();
                            expected.extend(resolve_access);
                            let mut iter = set.iter();
                            for (idx, expected_access) in expected.iter().enumerate() {
                                assert_eq!(iter.len(), expected.len() - idx);
                                assert_eq!(iter.next(), Some(*expected_access));
                            }
                            assert_eq!(iter.len(), 0);
                            assert_eq!(iter.next(), None);
                            let sync = ImageSubresourceSyncInfo::from_access_set(set, cell);
                            assert_eq!(sync.layout, expected_base.layout());
                            let mut stages = vk::PipelineStageFlags::empty();
                            let mut accesses = vk::AccessFlags::empty();
                            for expected_access in expected {
                                let (stage, access) = pipeline_stage_access_flags(expected_access);
                                stages |= stage;
                                accesses |= access;
                            }
                            assert_eq!(sync.stage_mask, stages);
                            assert_eq!(sync.access_mask, accesses);
                        }
                        for (set, _) in access.replace(&dense, info, base, whole) {
                            assert_eq!(set, ImageAccessSet::from_access(AccessType::TransferRead));
                            assert!(set.depth_stencil_resolve_access().is_none());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn image_access_transform_preserves_compact_and_dense_state() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let whole = image_subresource_range(A::COLOR, 0..2, 0..2);
        let partial = image_subresource_range(A::COLOR, 1..2, 1..2);
        let fragment_read = AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer;
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let image = Access::new(info, fragment_read);
        let dense = Mutex::new(None);
        let Access::Dense(access) = &image else {
            panic!("expected dense-capable access tracking");
        };

        image.with_access(&dense, info, whole, |previous| {
            previous.after_access(compute_read)
        });
        assert!(!access.is_dense_active());
        assert_access_set_eq(access.load(), &[fragment_read, compute_read]);
        {
            let dense = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let dense = dense.expect("poisoned image dense lock");
            assert!(
                dense.is_none(),
                "full-range transform should not allocate a dense map"
            );
        }

        image.with_access(&dense, info, partial, |previous| {
            previous.after_access(ray_read)
        });
        assert!(access.is_dense_active());
        // A full-range transform must receive each distinct history, not the packed sentinel.
        image.with_access(&dense, info, whole, |previous| {
            ImageAccessSet::from_access(if previous.contains_sampled_read(ray_read) {
                AccessType::TransferWrite
            } else {
                AccessType::TransferRead
            })
        });
        assert!(access.is_dense_active());
        {
            let dense = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let dense = dense.expect("poisoned image dense lock");
            let map = dense.as_ref().expect("missing dense access state");
            for layer in 0..2 {
                for mip in 0..2 {
                    assert_access_set_eq(
                        map.subresource(0, layer, mip),
                        &[if layer == 1 && mip == 1 {
                            AccessType::TransferWrite
                        } else {
                            AccessType::TransferRead
                        }],
                    );
                }
            }
        }

        image.with_access(&dense, info, partial, |previous| {
            assert_access_set_eq(previous, &[AccessType::TransferWrite]);
            ImageAccessSet::from_access(AccessType::TransferRead)
        });
        assert!(!access.is_dense_active());
        image.with_access(&dense, info, whole, |previous| {
            assert_access_set_eq(previous, &[AccessType::TransferRead]);
            ImageAccessSet::from_access(AccessType::Nothing)
        });
        assert!(!access.is_dense_active());
        let previous = image
            .replace(&dense, info, fragment_read, whole)
            .collect::<Vec<_>>();
        assert_eq!(previous.len(), 1);
        assert_access_ranges_eq(previous[0], (AccessType::Nothing, whole));
        let dense = dense.lock();
        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");
        assert_eq!(
            dense.as_ref().and_then(DenseMap::uniform_value),
            Some(ImageAccessSet::from_access(AccessType::TransferRead))
        );
    }

    #[test]
    fn ray_tracing_sampled_image_sync_info_uses_shader_read_only_layout() {
        let sync_info = ImageSubresourceSyncInfo::from_access_set(
            ImageAccessSet::from_access(
                AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer,
            ),
            image_subresource_range(vk::ImageAspectFlags::COLOR, 0..1, 0..1),
        );

        assert_eq!(sync_info.access_mask, vk::AccessFlags::SHADER_READ);
        assert_eq!(
            sync_info.layout,
            Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        );
        assert_eq!(
            sync_info.stage_mask,
            vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR
        );
    }

    #[test]
    fn sampled_image_access_types_use_distinct_stage_bits() {
        let sampled_reads = [
            AccessType::VertexShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::TessellationControlShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::TessellationEvaluationShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::GeometryShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::MeshShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::TaskShaderReadSampledImageOrUniformTexelBuffer,
        ];

        for (idx, access) in sampled_reads.into_iter().enumerate() {
            let access_set = ImageAccessSet::from_access(access);
            assert!(access_set.is_sampled_read(), "{access:?}");
            assert_access_set_eq(access_set, &[access]);

            for other in sampled_reads.into_iter().skip(idx + 1) {
                assert_ne!(access_set, ImageAccessSet::from_access(other));
            }
        }

        let input_attachment = AccessType::FragmentShaderReadColorInputAttachment;
        let access_set = ImageAccessSet::from_access(input_attachment);
        assert!(!access_set.is_sampled_read());
        assert_access_set_eq(access_set, &[input_attachment]);
    }

    #[test]
    fn sampled_image_access_tracking_accumulates_exact_reader_stages() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 1, 1);
        let range = image_subresource_range(A::COLOR, 0..1, 0..1);
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let previous = access
            .swap(&dense, info, compute_read, range)
            .next()
            .unwrap();
        assert_access_ranges_eq(
            previous,
            (ImageAccessSet::from_access(AccessType::Nothing), range),
        );

        let previous = access.swap(&dense, info, ray_read, range).next().unwrap();
        assert_access_set_eq(previous.0, &[compute_read]);

        let previous = access
            .swap(&dense, info, AccessType::ComputeShaderWrite, range)
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[compute_read, ray_read]);

        let sync_info = ImageSubresourceSyncInfo::from_access_set(previous.0, previous.1);
        assert_eq!(sync_info.access_mask, vk::AccessFlags::SHADER_READ);
        assert_eq!(
            sync_info.stage_mask,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR
        );

        let previous = access
            .swap(&dense, info, compute_read, range)
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[AccessType::ComputeShaderWrite]);

        let previous = access
            .swap(&dense, info, AccessType::TransferWrite, range)
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[compute_read]);
    }

    #[test]
    fn broad_sampled_image_read_saturates_reader_stages() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 1, 1);
        let range = image_subresource_range(A::COLOR, 0..1, 0..1);
        let broad_read = AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(
            info,
            AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer,
        );
        let dense = Mutex::new(None);

        access.swap(&dense, info, broad_read, range).for_each(drop);
        let previous = access
            .swap(
                &dense,
                info,
                AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer,
                range,
            )
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[broad_read]);

        let sync_info = ImageSubresourceSyncInfo::from_access_set(previous.0, previous.1);
        assert_eq!(sync_info.stage_mask, vk::PipelineStageFlags::ALL_COMMANDS);
    }

    #[test]
    fn sampled_image_access_epoch_replaces_previous_reader_stages() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 1, 1);
        let range = image_subresource_range(A::COLOR, 0..1, 0..1);
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let fragment_read = AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(info, compute_read);
        let dense = Mutex::new(None);

        access.swap(&dense, info, ray_read, range).for_each(drop);
        let previous = access
            .replace(&dense, info, fragment_read, range)
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[compute_read, ray_read]);

        let previous = access
            .swap(&dense, info, AccessType::ComputeShaderWrite, range)
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[fragment_read]);
    }

    #[test]
    fn sampled_image_access_batch_replaces_epoch_and_merges_overlaps() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 2, 1);
        let range = image_subresource_range(A::COLOR, 0..2, 0..1);
        let partial_range = image_subresource_range(A::COLOR, 0..1, 0..1);
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(
            info,
            AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer,
        );
        let dense = Mutex::new(None);

        access
            .swap_accesses(&dense, info, [(compute_read, range, false)].into_iter())
            .for_each(drop);
        let previous = access
            .swap_accesses(
                &dense,
                info,
                [
                    (compute_read, range, false),
                    (ray_read, partial_range, false),
                ]
                .into_iter(),
            )
            .collect::<Vec<_>>();

        assert_eq!(previous.len(), 2);
        assert_eq!(previous[0].0, compute_read);
        assert_access_ranges_eq((previous[0].1, previous[0].2), (compute_read, range));
        assert_eq!(previous[1].0, ray_read);
        assert_access_ranges_eq(
            (previous[1].1, previous[1].2),
            (compute_read, partial_range),
        );

        let dense = dense.lock();

        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        let dense = dense.as_ref().expect("missing dense access state");
        assert_access_set_eq(dense.subresource(0, 0, 0), &[compute_read, ray_read]);
        assert_access_set_eq(dense.subresource(0, 1, 0), &[compute_read]);
    }

    #[test]
    fn sampled_image_access_batch_preserves_only_elided_ranges() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 2, 1);
        let transferred_range = image_subresource_range(A::COLOR, 0..1, 0..1);
        let untransferred_range = image_subresource_range(A::COLOR, 1..2, 0..1);
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(info, compute_read);
        let dense = Mutex::new(None);

        access
            .swap_accesses(
                &dense,
                info,
                [
                    (ray_read, transferred_range, false),
                    (ray_read, untransferred_range, true),
                ]
                .into_iter(),
            )
            .for_each(drop);

        let transferred = access
            .replace(
                &dense,
                info,
                AccessType::ComputeShaderWrite,
                transferred_range,
            )
            .next()
            .unwrap();
        let untransferred = access
            .replace(
                &dense,
                info,
                AccessType::ComputeShaderWrite,
                untransferred_range,
            )
            .next()
            .unwrap();

        assert_access_set_eq(transferred.0, &[ray_read]);
        assert_access_set_eq(untransferred.0, &[compute_read, ray_read]);
    }

    #[test]
    fn sampled_image_access_tracking_accumulates_dense_subresources() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 2, 2);
        let range = image_subresource_range(A::COLOR, 0..2, 0..2);
        let partial_range = image_subresource_range(A::COLOR, 0..1, 0..1);
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        access
            .swap(&dense, info, compute_read, range)
            .for_each(drop);
        access
            .swap(&dense, info, ray_read, partial_range)
            .for_each(drop);
        let fragment_read = AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer;
        let previous = access
            .replace(&dense, info, fragment_read, partial_range)
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[compute_read, ray_read]);

        let dense = dense.lock();

        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        let dense = dense.as_ref().expect("missing dense access state");
        assert_access_set_eq(dense.subresource(0, 0, 0), &[fragment_read]);
        assert_access_set_eq(dense.subresource(0, 1, 0), &[compute_read]);
        assert_access_set_eq(dense.subresource(0, 0, 1), &[compute_read]);
        assert_access_set_eq(dense.subresource(0, 1, 1), &[compute_read]);
    }

    #[test]
    fn sampled_image_access_tracking_accumulates_dual_aspects() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::D32_SFLOAT_S8_UINT, 1, 1);
        let compute_read = AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer;
        let ray_read = AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer;
        let access = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        access
            .swap(
                &dense,
                info,
                compute_read,
                image_subresource_range(A::DEPTH, 0..1, 0..1),
            )
            .for_each(drop);
        access
            .swap(
                &dense,
                info,
                ray_read,
                image_subresource_range(A::DEPTH | A::STENCIL, 0..1, 0..1),
            )
            .for_each(drop);
        let fragment_read = AccessType::FragmentShaderReadSampledImageOrUniformTexelBuffer;
        let previous = access
            .replace(
                &dense,
                info,
                fragment_read,
                image_subresource_range(A::DEPTH, 0..1, 0..1),
            )
            .next()
            .unwrap();
        assert_access_set_eq(previous.0, &[compute_read, ray_read]);

        let Access::DualAspect(access) = access else {
            panic!("expected dual-aspect access tracking");
        };
        assert_access_set_eq(access.load(0), &[fragment_read]);
        assert_access_set_eq(access.load(1), &[ray_read]);
    }

    #[test]
    pub fn image_access_basic() {
        use vk::ImageAspectFlags as A;

        let mut image = DenseMap::new(
            image_subresource(vk::Format::R8G8B8A8_UNORM, 1, 1),
            AccessType::Nothing,
        );

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }
    }

    #[test]
    pub fn image_access_uniform() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8G8B8A8_UNORM, 1, 1);
        let image = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::AnyShaderWrite,
            image_subresource_range(A::COLOR, 0..1, 0..1),
        );

        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::Nothing,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            ),
        );
        assert!(accesses.next().is_none());
    }

    #[test]
    pub fn image_access_dual_aspect_tracks_aspects_independently() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::D32_SFLOAT_S8_UINT, 1, 1);
        let image = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::DepthStencilAttachmentWrite,
            image_subresource_range(A::DEPTH, 0..1, 0..1),
        );

        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::Nothing,
                image_subresource_range(A::DEPTH, 0..1, 0..1),
            ),
        );
        assert!(accesses.next().is_none());

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::DepthStencilAttachmentRead,
            image_subresource_range(A::STENCIL, 0..1, 0..1),
        );

        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::Nothing,
                image_subresource_range(A::STENCIL, 0..1, 0..1),
            ),
        );
        assert!(accesses.next().is_none());

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::AnyShaderReadOther,
            image_subresource_range(A::DEPTH | A::STENCIL, 0..1, 0..1),
        );

        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::DepthStencilAttachmentWrite,
                image_subresource_range(A::DEPTH, 0..1, 0..1),
            ),
        );
        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::DepthStencilAttachmentRead,
                image_subresource_range(A::STENCIL, 0..1, 0..1),
            ),
        );
        assert!(accesses.next().is_none());
    }

    #[test]
    pub fn image_access_dense_promotes_only_on_partial_update() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let image = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let Access::Dense(access) = &image else {
            panic!("expected dense-capable access tracking");
        };

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::AnyShaderReadOther,
            image_subresource_range(A::COLOR, 0..2, 0..2),
        );

        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::Nothing,
                image_subresource_range(A::COLOR, 0..2, 0..2),
            ),
        );
        assert!(accesses.next().is_none());
        assert!(!access.is_dense_active());

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::AnyShaderWrite,
            image_subresource_range(A::COLOR, 0..1, 0..1),
        );

        assert_access_ranges_eq(
            accesses.next().unwrap(),
            (
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            ),
        );
        assert!(accesses.next().is_none());
        assert!(access.is_dense_active());
    }

    #[test]
    pub fn image_access_dense_collapses_to_uniform_after_equalizing_updates() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let image = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let Access::Dense(access) = &image else {
            panic!("expected dense-capable access tracking");
        };

        {
            let mut accesses = image.swap(
                &dense,
                info,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        assert!(access.is_dense_active());

        {
            let mut accesses = image.swap(
                &dense,
                info,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..2, 0..2),
            );

            assert!(accesses.next().is_some());
            while accesses.next().is_some() {}
        }

        assert!(!access.is_dense_active());
        assert_eq!(
            access.load(),
            ImageAccessSet::from_access(AccessType::AnyShaderReadOther)
        );

        let dense = dense.lock();
        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        assert_eq!(
            dense.as_ref().and_then(DenseMap::uniform_value),
            Some(ImageAccessSet::from_access(AccessType::AnyShaderReadOther))
        );
    }

    #[test]
    fn image_access_repromotion_reuses_storage_and_refreshes_atomic_access() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 4, 4);
        let whole = image_subresource_range(A::COLOR, 0..4, 0..4);
        let partial = image_subresource_range(A::COLOR, 2..3, 1..2);
        let access = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        access
            .replace(&dense, info, AccessType::TransferRead, partial)
            .for_each(drop);
        let storage = {
            let map = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let map = map.unwrap();
            let map = map.as_ref().unwrap();
            (map.values.as_ptr(), map.values.capacity())
        };

        for _ in 0..8 {
            access
                .replace(&dense, info, AccessType::TransferRead, whole)
                .for_each(drop);
            // The uniform fast path changes the atomic value without updating the map.
            access
                .replace(&dense, info, AccessType::TransferWrite, whole)
                .for_each(drop);
            access
                .replace(&dense, info, AccessType::HostRead, partial)
                .for_each(drop);

            let map = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let map = map.unwrap();
            let map = map.as_ref().unwrap();
            assert_eq!((map.values.as_ptr(), map.values.capacity()), storage);
            for layer in 0..4 {
                for mip in 0..4 {
                    assert_eq!(
                        map.subresource(0, layer, mip),
                        ImageAccessSet::from_access(if layer == 2 && mip == 1 {
                            AccessType::HostRead
                        } else {
                            AccessType::TransferWrite
                        })
                    );
                }
            }
        }
    }

    #[test]
    fn image_access_snapshot_rechecks_demoted_map_after_waiting() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let whole = image_subresource_range(A::COLOR, 0..2, 0..2);
        let partial = image_subresource_range(A::COLOR, 0..1, 0..1);
        let access = Arc::new(Access::new(info, AccessType::Nothing));
        let dense = Arc::new(Mutex::new(None));
        access
            .replace(&dense, info, AccessType::TransferRead, partial)
            .for_each(drop);

        let other_access = access.clone();
        let other_dense = dense.clone();
        BEFORE_ACCESS_LOCK.with(|hook| {
            hook.set(Some(Box::new(move || {
                other_access
                    .replace(&other_dense, info, AccessType::TransferRead, whole)
                    .for_each(drop);
                other_access
                    .replace(&other_dense, info, AccessType::TransferWrite, whole)
                    .for_each(drop);
            })));
        });

        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense_sharing = Mutex::new(None);
        let snapshot =
            Image::sync_info_for_range(&access, &sharing, &dense, &dense_sharing, info, whole)
                .collect::<Vec<_>>();
        assert_eq!(snapshot.len(), 1);
        assert!(super::image_subresource_range_contains(
            snapshot[0].0.range,
            whole
        ));
        assert!(super::image_subresource_range_contains(
            whole,
            snapshot[0].0.range
        ));
        assert_eq!(
            snapshot[0].0.layout,
            Some(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        );
        assert_eq!(snapshot[0].0.access_mask, vk::AccessFlags::TRANSFER_WRITE);
    }

    #[test]
    pub fn image_access_dense_stays_active_for_mixed_updates() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let image = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let Access::Dense(access) = &image else {
            panic!("expected dense-capable access tracking");
        };

        {
            let mut accesses = image.swap(
                &dense,
                info,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = image.swap(
                &dense,
                info,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::COLOR, 1..2, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 1..2, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        assert!(access.is_dense_active());

        let dense = dense.lock();
        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        let dense_map = dense.as_ref().expect("missing dense access map");
        assert_eq!(
            dense_map.subresource(0, 0, 0),
            ImageAccessSet::from_access(AccessType::AnyShaderReadOther)
        );
        assert_eq!(
            dense_map.subresource(0, 1, 0),
            ImageAccessSet::from_access(AccessType::AnyShaderWrite)
        );
        assert_eq!(
            dense_map.subresource(0, 0, 1),
            ImageAccessSet::from_access(AccessType::Nothing)
        );
        assert_eq!(
            dense_map.subresource(0, 1, 1),
            ImageAccessSet::from_access(AccessType::Nothing)
        );
    }

    #[test]
    pub fn image_access_dense_iter_drains_on_drop() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let image = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);

        let Access::Dense(access) = &image else {
            panic!("expected dense-capable access tracking");
        };

        {
            let mut accesses = image.swap(
                &dense,
                info,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = image.swap(
                &dense,
                info,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::COLOR, 1..2, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 1..2, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        let mut accesses = image.swap(
            &dense,
            info,
            AccessType::HostRead,
            image_subresource_range(A::COLOR, 0..2, 0..2),
        );

        assert!(accesses.next().is_some());
        drop(accesses);

        assert!(!access.is_dense_active());
        assert_eq!(
            access.load(),
            ImageAccessSet::from_access(AccessType::HostRead)
        );

        let dense = dense.lock();
        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        assert_eq!(
            dense.as_ref().and_then(DenseMap::uniform_value),
            Some(ImageAccessSet::from_access(AccessType::HostRead))
        );
    }

    #[test]
    pub fn image_access_color() {
        use vk::ImageAspectFlags as A;

        let mut image = DenseMap::new(
            image_subresource(vk::Format::R8G8B8A8_UNORM, 3, 3),
            AccessType::Nothing,
        );

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::COLOR, 0..3, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..3, 0..3),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::ComputeShaderWrite,
                image_subresource_range(A::COLOR, 0..3, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderReadOther,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 0..1, 1..3),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 1..3, 0..3),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostRead,
                image_subresource_range(A::COLOR, 0..3, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::ComputeShaderWrite,
                    image_subresource_range(A::COLOR, 0..3, 0..3),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostWrite,
                image_subresource_range(A::COLOR, 1..2, 1..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 1..2, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::GeometryShaderReadOther,
                image_subresource_range(A::COLOR, 0..3, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 0..1, 0..3),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 1..2, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostWrite,
                    image_subresource_range(A::COLOR, 1..2, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 1..2, 2..3),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 2..3, 0..3),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::VertexBuffer,
                image_subresource_range(A::COLOR, 0..3, 1..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 0..3, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::ColorAttachmentRead,
                image_subresource_range(A::COLOR, 0..3, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::VertexBuffer,
                    image_subresource_range(A::COLOR, 0..1, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 0..1, 2..3),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 1..2, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::VertexBuffer,
                    image_subresource_range(A::COLOR, 1..2, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 1..2, 2..3),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 2..3, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::VertexBuffer,
                    image_subresource_range(A::COLOR, 2..3, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::GeometryShaderReadOther,
                    image_subresource_range(A::COLOR, 2..3, 2..3),
                ),
            );
            assert!(accesses.next().is_none());
        }
    }

    #[test]
    pub fn image_access_layers() {
        use vk::ImageAspectFlags as A;

        let mut image = DenseMap::new(
            image_subresource(vk::Format::R8G8B8A8_UNORM, 3, 1),
            AccessType::Nothing,
        );

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::COLOR, 0..3, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..3, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 2..3, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 2..3, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostRead,
                image_subresource_range(A::COLOR, 0..2, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 0..2, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 1..2, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 1..2, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostWrite,
                image_subresource_range(A::COLOR, 0..3, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderReadOther,
                    image_subresource_range(A::COLOR, 0..3, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }
    }

    #[test]
    pub fn image_access_levels() {
        use vk::ImageAspectFlags as A;

        let mut image = DenseMap::new(
            image_subresource(vk::Format::R8G8B8A8_UNORM, 1, 3),
            AccessType::Nothing,
        );

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::COLOR, 0..1, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::COLOR, 0..1, 0..3),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 2..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 0..1, 2..3),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostRead,
                image_subresource_range(A::COLOR, 0..1, 0..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::COLOR, 0..1, 0..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 0..1, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::COLOR, 0..1, 1..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::HostRead,
                    image_subresource_range(A::COLOR, 0..1, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostWrite,
                image_subresource_range(A::COLOR, 0..1, 0..3),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderReadOther,
                    image_subresource_range(A::COLOR, 0..1, 0..3),
                ),
            );
            assert!(accesses.next().is_none());
        }
    }

    #[test]
    pub fn image_access_depth_stencil() {
        use vk::ImageAspectFlags as A;

        let mut image = DenseMap::new(
            image_subresource(vk::Format::D24_UNORM_S8_UINT, 4, 3),
            AccessType::Nothing,
        );

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::DEPTH, 0..4, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::DEPTH, 0..4, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::STENCIL, 0..4, 1..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 0..4, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::DEPTH | A::STENCIL, 0..4, 0..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::DEPTH, 0..1, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::DEPTH, 0..1, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::DEPTH, 1..2, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::DEPTH, 1..2, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::DEPTH, 2..3, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::DEPTH, 2..3, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::DEPTH, 3..4, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::DEPTH, 3..4, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 0..1, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::STENCIL, 0..1, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 1..2, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::STENCIL, 1..2, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 2..3, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::STENCIL, 2..3, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 3..4, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::STENCIL, 3..4, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AccelerationStructureBuildWrite,
                image_subresource_range(A::DEPTH | A::STENCIL, 0..4, 0..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderReadOther,
                    image_subresource_range(A::DEPTH | A::STENCIL, 0..4, 0..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AccelerationStructureBuildRead,
                image_subresource_range(A::DEPTH, 1..3, 0..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AccelerationStructureBuildWrite,
                    image_subresource_range(A::DEPTH, 1..3, 0..2),
                ),
            );
            assert!(accesses.next().is_none());
        }
    }

    #[test]
    pub fn image_access_stencil() {
        use vk::ImageAspectFlags as A;

        let mut image = DenseMap::new(
            image_subresource(vk::Format::S8_UINT, 2, 2),
            AccessType::Nothing,
        );

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderWrite,
                image_subresource_range(A::STENCIL, 0..2, 0..1),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 0..2, 0..1),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::AnyShaderReadOther,
                image_subresource_range(A::STENCIL, 0..2, 1..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::Nothing,
                    image_subresource_range(A::STENCIL, 0..2, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }

        {
            let mut accesses = DenseMapIter::new(
                &mut image,
                AccessType::HostRead,
                image_subresource_range(A::STENCIL, 0..2, 0..2),
            );

            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::STENCIL, 0..1, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderReadOther,
                    image_subresource_range(A::STENCIL, 0..1, 1..2),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderWrite,
                    image_subresource_range(A::STENCIL, 1..2, 0..1),
                ),
            );
            assert_access_ranges_eq(
                accesses.next().unwrap(),
                (
                    AccessType::AnyShaderReadOther,
                    image_subresource_range(A::STENCIL, 1..2, 1..2),
                ),
            );
            assert!(accesses.next().is_none());
        }
    }

    #[test]
    pub fn image_info_cube() {
        let info = ImageInfo::cube(42, vk::Format::R32_SFLOAT, vk::ImageUsageFlags::empty());
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_cube_builder() {
        let info = ImageInfo::cube(42, vk::Format::R32_SFLOAT, vk::ImageUsageFlags::empty());
        let builder = ImageInfoBuilder::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_SFLOAT)
            .width(42)
            .height(42)
            .depth(1)
            .array_layer_count(6)
            .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_1d() {
        let info = ImageInfo::image_1d(42, vk::Format::R32_SFLOAT, vk::ImageUsageFlags::empty());
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_1d_builder() {
        let info = ImageInfo::image_1d(42, vk::Format::R32_SFLOAT, vk::ImageUsageFlags::empty());
        let builder = ImageInfoBuilder::default()
            .image_type(vk::ImageType::TYPE_1D)
            .format(vk::Format::R32_SFLOAT)
            .width(42)
            .height(1)
            .depth(1)
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_2d() {
        let info =
            ImageInfo::image_2d(42, 84, vk::Format::R32_SFLOAT, vk::ImageUsageFlags::empty());
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_2d_builder() {
        let info =
            ImageInfo::image_2d(42, 84, vk::Format::R32_SFLOAT, vk::ImageUsageFlags::empty());
        let builder = ImageInfoBuilder::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_SFLOAT)
            .width(42)
            .height(84)
            .depth(1)
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_2d_array() {
        let info = ImageInfo::image_2d_array(
            42,
            84,
            100,
            vk::Format::default(),
            vk::ImageUsageFlags::empty(),
        );
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_2d_array_builder() {
        let info = ImageInfo::image_2d_array(
            42,
            84,
            100,
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::empty(),
        );
        let builder = ImageInfoBuilder::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_SFLOAT)
            .width(42)
            .height(84)
            .depth(1)
            .array_layer_count(100)
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_3d() {
        let info = ImageInfo::image_3d(
            42,
            84,
            100,
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::empty(),
        );
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_image_3d_builder() {
        let info = ImageInfo::image_3d(
            42,
            84,
            100,
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::empty(),
        );
        let builder = ImageInfoBuilder::default()
            .image_type(vk::ImageType::TYPE_3D)
            .format(vk::Format::R32_SFLOAT)
            .width(42)
            .height(84)
            .depth(100)
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_info_builder_defaults() {
        let info = ImageInfo {
            array_layer_count: 1,
            alloc_dedicated: false,
            depth: 0,
            flags: vk::ImageCreateFlags::empty(),
            format: vk::Format::UNDEFINED,
            height: 0,
            host_readable: false,
            host_writable: false,
            mip_level_count: 1,
            sample_count: SampleCount::Type1,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            tiling: vk::ImageTiling::OPTIMAL,
            image_type: vk::ImageType::TYPE_2D,
            usage: vk::ImageUsageFlags::empty(),
            width: 0,
        };

        assert_eq!(ImageInfoBuilder::default().build(), info);
    }

    fn image_access_fuzz(aspect_count: u8, array_layer_count: u32, mip_level_count: u32) {
        const FUZZ_COUNT: usize = 100_000;
        static ACCESS_TYPES: &[AccessType] = &[
            AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::AnyShaderReadOther,
            AccessType::AnyShaderWrite,
            AccessType::ColorAttachmentRead,
            AccessType::ColorAttachmentWrite,
            AccessType::HostRead,
            AccessType::HostWrite,
            AccessType::Nothing,
        ];

        let fmt = match aspect_count {
            1 => vk::Format::R8G8B8A8_UNORM,
            2 => vk::Format::D24_UNORM_S8_UINT,
            _ => unreachable!(),
        };

        let mut rng = SmallRng::seed_from_u64(42);
        let total = (aspect_count as u32 * array_layer_count * mip_level_count) as usize;
        let mut access_map = DenseMap::new(
            image_subresource(fmt, array_layer_count, mip_level_count),
            AccessType::Nothing,
        );
        let mut data = vec![AccessType::Nothing; total];
        let mut covered = vec![false; total];

        let aspect_bits = format_aspect_mask(fmt);

        for iteration in 0..FUZZ_COUNT {
            covered.fill(false);
            let new_access = ACCESS_TYPES[rng.random_range(..ACCESS_TYPES.len())];

            // Pick a valid aspect mask from the format's supported aspects
            let aspect_mask = if aspect_count == 2 && rng.random_bool(0.5) {
                aspect_bits
            } else {
                let bit_index =
                    rng.random_range(..aspect_count) + aspect_bits.as_raw().trailing_zeros() as u8;
                vk::ImageAspectFlags::from_raw(1 << bit_index)
            };

            let layer_start = rng.random_range(..array_layer_count);
            let layer_end = rng.random_range(layer_start + 1..=array_layer_count);
            let mip_start = rng.random_range(..mip_level_count);
            let mip_end = rng.random_range(mip_start + 1..=mip_level_count);

            let requested =
                image_subresource_range(aspect_mask, layer_start..layer_end, mip_start..mip_end);

            for (prev, range) in access_map.swap(new_access, requested) {
                assert!(
                    super::image_subresource_range_contains(requested, range),
                    "out-of-range coverage at iteration {iteration}: requested {requested:?}, returned {range:?}"
                );
                let range_mask = range.aspect_mask.as_raw();
                for ai in 0..range_mask.count_ones() as u8 {
                    let bit = range_mask.trailing_zeros() + ai as u32;
                    let a = (aspect_bits.as_raw() & ((1 << bit) - 1)).count_ones() as u8;
                    for l in range.base_array_layer..range.base_array_layer + range.layer_count {
                        for m in range.base_mip_level..range.base_mip_level + range.level_count {
                            let idx = (l * aspect_count as u32 * mip_level_count
                                + m * aspect_count as u32
                                + a as u32) as usize;
                            assert!(
                                !std::mem::replace(&mut covered[idx], true),
                                "duplicate coverage at iteration {iteration}: aspect={a} layer={l} mip={m}"
                            );
                            assert_eq!(
                                data[idx], prev,
                                "prev mismatch at aspect={a} layer={l} mip={m} idx={idx}: expected {prev:?}, got {:?}",
                                data[idx],
                            );
                        }
                    }
                }
            }

            for a in 0..aspect_count {
                let bit = aspect_bits.as_raw().trailing_zeros() as u8 + a;
                if aspect_mask.as_raw() & (1 << bit) == 0 {
                    continue;
                }
                for l in layer_start..layer_end {
                    for m in mip_start..mip_end {
                        let idx = access_map.idx(a, l, m);
                        assert!(
                            covered[idx],
                            "missing coverage at iteration {iteration}: aspect={a} layer={l} mip={m} requested {requested:?}"
                        );
                        data[idx] = new_access;
                    }
                }
            }
        }
    }

    #[test]
    pub fn image_access_fuzz_small() {
        image_access_fuzz(1, 3, 3);
    }

    #[test]
    pub fn image_access_fuzz_medium() {
        image_access_fuzz(2, 4, 3);
    }

    #[test]
    pub fn image_access_fuzz_large() {
        image_access_fuzz(1, 10, 10);
    }

    fn image_access_fuzz_through_access(
        aspect_count: u8,
        array_layer_count: u32,
        mip_level_count: u32,
    ) {
        const FUZZ_COUNT: usize = 10_000;
        static ACCESS_TYPES: &[AccessType] = &[
            AccessType::ComputeShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::RayTracingShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::AnyShaderReadSampledImageOrUniformTexelBuffer,
            AccessType::AnyShaderReadOther,
            AccessType::AnyShaderWrite,
            AccessType::ColorAttachmentRead,
            AccessType::ColorAttachmentWrite,
            AccessType::HostRead,
            AccessType::HostWrite,
            AccessType::Nothing,
        ];

        let fmt = match aspect_count {
            1 => vk::Format::R8G8B8A8_UNORM,
            2 => vk::Format::D24_UNORM_S8_UINT,
            _ => unreachable!(),
        };

        let mut rng = SmallRng::seed_from_u64(42);
        let info = image_subresource(fmt, array_layer_count, mip_level_count);
        let total = (aspect_count as u32 * array_layer_count * mip_level_count) as usize;
        let access = Access::new(info, AccessType::Nothing);
        let dense = Mutex::new(None);
        let mut data = vec![ImageAccessSet::from_access(AccessType::Nothing); total];
        let mut covered = vec![false; total];

        let aspect_bits = format_aspect_mask(fmt);

        for iteration in 0..FUZZ_COUNT {
            covered.fill(false);
            let new_access = ACCESS_TYPES[rng.random_range(..ACCESS_TYPES.len())];

            let aspect_mask = if aspect_count == 2 && rng.random_bool(0.5) {
                aspect_bits
            } else {
                let bit_index =
                    rng.random_range(..aspect_count) + aspect_bits.as_raw().trailing_zeros() as u8;
                vk::ImageAspectFlags::from_raw(1 << bit_index)
            };

            let layer_start = rng.random_range(..array_layer_count);
            let layer_end = rng.random_range(layer_start + 1..=array_layer_count);
            let mip_start = rng.random_range(..mip_level_count);
            let mip_end = rng.random_range(mip_start + 1..=mip_level_count);

            let range =
                image_subresource_range(aspect_mask, layer_start..layer_end, mip_start..mip_end);
            let resolved = info.resolve_subresource_counts(range);

            for (prev, returned_range) in access.swap(&dense, info, new_access, resolved) {
                assert!(
                    super::image_subresource_range_contains(resolved, returned_range),
                    "out-of-range coverage at iteration {iteration}: requested {resolved:?}, returned {returned_range:?}"
                );
                let range_mask = returned_range.aspect_mask.as_raw();
                for ai in 0..range_mask.count_ones() as u8 {
                    let bit = range_mask.trailing_zeros() + ai as u32;
                    let a = (aspect_bits.as_raw() & ((1 << bit) - 1)).count_ones() as u8;
                    for l in returned_range.base_array_layer
                        ..returned_range.base_array_layer + returned_range.layer_count
                    {
                        for m in returned_range.base_mip_level
                            ..returned_range.base_mip_level + returned_range.level_count
                        {
                            let idx = (l * aspect_count as u32 * mip_level_count
                                + m * aspect_count as u32
                                + a as u32) as usize;
                            assert!(
                                !std::mem::replace(&mut covered[idx], true),
                                "duplicate coverage at iteration {iteration}: aspect={a} layer={l} mip={m}"
                            );
                            assert_eq!(
                                data[idx], prev,
                                "prev mismatch at aspect={a} layer={l} mip={m} idx={idx}: expected {prev:?}, got {:?}",
                                data[idx],
                            );
                        }
                    }
                }
            }

            for a in 0..aspect_count {
                let bit = aspect_bits.as_raw().trailing_zeros() as u8 + a;
                if aspect_mask.as_raw() & (1 << bit) == 0 {
                    continue;
                }
                for l in layer_start..layer_end {
                    for m in mip_start..mip_end {
                        let idx = (l * aspect_count as u32 * mip_level_count
                            + m * aspect_count as u32
                            + a as u32) as usize;
                        assert!(
                            covered[idx],
                            "missing coverage at iteration {iteration}: aspect={a} layer={l} mip={m} requested {resolved:?}"
                        );
                        data[idx] = data[idx].after_access(new_access);
                    }
                }
            }
        }
    }

    #[test]
    pub fn image_access_fuzz_access_uniform() {
        image_access_fuzz_through_access(1, 1, 1);
    }

    #[test]
    pub fn image_access_fuzz_access_dual_aspect() {
        image_access_fuzz_through_access(2, 1, 1);
    }

    #[test]
    pub fn image_access_fuzz_access_dense_small() {
        image_access_fuzz_through_access(1, 4, 4);
    }

    #[test]
    pub fn image_access_fuzz_access_dense_large() {
        image_access_fuzz_through_access(1, 8, 8);
    }

    #[test]
    pub fn image_access_fuzz_access_dense_dual_aspect() {
        image_access_fuzz_through_access(2, 3, 3);
    }

    #[test]
    pub fn image_sync_info_compact_merges_mips_then_layers() {
        use vk::ImageAspectFlags as A;

        let mut sync_info = ImageSyncInfo {
            subresources: vec![
                image_sync_subresource(A::COLOR, 0..1, 0..1),
                image_sync_subresource(A::COLOR, 0..1, 1..2),
                image_sync_subresource(A::COLOR, 1..2, 0..1),
                image_sync_subresource(A::COLOR, 1..2, 1..2),
            ]
            .into_boxed_slice(),
        };

        sync_info.compact();

        assert_eq!(sync_info.subresources.len(), 1);
        let subresource = &sync_info.subresources[0];
        let range = image_subresource_range(A::COLOR, 0..2, 0..2);
        assert_eq!(subresource.access_mask, vk::AccessFlags::SHADER_READ);
        assert_eq!(
            subresource.layout,
            Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        );
        assert_eq!(subresource.range.aspect_mask, range.aspect_mask);
        assert_eq!(subresource.range.base_array_layer, range.base_array_layer);
        assert_eq!(subresource.range.layer_count, range.layer_count);
        assert_eq!(subresource.range.base_mip_level, range.base_mip_level);
        assert_eq!(subresource.range.level_count, range.level_count);
        assert_eq!(
            subresource.stage_mask,
            vk::PipelineStageFlags::COMPUTE_SHADER
        );
    }

    #[test]
    pub fn image_sync_info_compact_keeps_different_sync_separate() {
        use vk::ImageAspectFlags as A;

        let sync_info = ImageSyncInfo {
            subresources: vec![
                image_sync_subresource(A::COLOR, 0..1, 0..1),
                ImageSubresourceSyncInfo {
                    access_mask: vk::AccessFlags::SHADER_WRITE,
                    layout: Some(vk::ImageLayout::GENERAL),
                    queue_family_index: None,
                    range: image_subresource_range(A::COLOR, 0..1, 1..2),
                    stage_mask: vk::PipelineStageFlags::COMPUTE_SHADER,
                },
            ]
            .into_boxed_slice(),
        };

        let sync_info = sync_info.into_compacted();

        assert_eq!(sync_info.subresources.len(), 2);
        let subresource = &sync_info.subresources[0];
        let range = image_subresource_range(A::COLOR, 0..1, 0..1);
        assert_eq!(subresource.access_mask, vk::AccessFlags::SHADER_READ);
        assert_eq!(
            subresource.layout,
            Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        );
        assert_eq!(subresource.range.aspect_mask, range.aspect_mask);
        assert_eq!(subresource.range.base_array_layer, range.base_array_layer);
        assert_eq!(subresource.range.layer_count, range.layer_count);
        assert_eq!(subresource.range.base_mip_level, range.base_mip_level);
        assert_eq!(subresource.range.level_count, range.level_count);
        assert_eq!(
            subresource.stage_mask,
            vk::PipelineStageFlags::COMPUTE_SHADER
        );
        assert_eq!(
            sync_info.subresources[1].access_mask,
            vk::AccessFlags::SHADER_WRITE
        );
        assert_eq!(
            sync_info.subresources[1].layout,
            Some(vk::ImageLayout::GENERAL)
        );
    }

    #[test]
    pub fn image_sync_info_compact_keeps_different_queue_families_separate() {
        use vk::ImageAspectFlags as A;

        let sync_info = ImageSyncInfo {
            subresources: vec![
                ImageSubresourceSyncInfo {
                    access_mask: vk::AccessFlags::SHADER_READ,
                    layout: Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    queue_family_index: Some(1),
                    range: image_subresource_range(A::COLOR, 0..1, 0..1),
                    stage_mask: vk::PipelineStageFlags::COMPUTE_SHADER,
                },
                ImageSubresourceSyncInfo {
                    access_mask: vk::AccessFlags::SHADER_READ,
                    layout: Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    queue_family_index: Some(2),
                    range: image_subresource_range(A::COLOR, 0..1, 1..2),
                    stage_mask: vk::PipelineStageFlags::COMPUTE_SHADER,
                },
            ]
            .into_boxed_slice(),
        };

        let sync_info = sync_info.into_compacted();

        assert_eq!(sync_info.subresources.len(), 2);
        assert_eq!(sync_info.subresources[0].queue_family_index, Some(1));
        assert_eq!(sync_info.subresources[1].queue_family_index, Some(2));
    }

    #[test]
    fn image_set_queue_invalidates_registered_queues() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 1, 1);
        let sharing = ExclusiveSharing::new(info);
        let dense = Mutex::new(None);
        let lhs = Arc::new(ImageSetQueue::new());
        let rhs = Arc::new(ImageSetQueue::new());

        sharing.set_ranges(
            &dense,
            info,
            SharingMode::Exclusive(Some((7, 3))),
            &[image_subresource_range(A::COLOR, 0..1, 0..1)],
        );
        assert_eq!(lhs.queue(), None);
        lhs.publish((7, 3));
        rhs.publish((7, 3));
        assert_eq!(lhs.queue(), Some((7, 3)));

        sharing.register_image_set_queue(&lhs);
        sharing.register_image_set_queue(&lhs);
        sharing.register_image_set_queue(&rhs);
        let registered_queue_count = || {
            ExclusiveSharing::lock_image_set_queues(
                sharing
                    .image_set_queues
                    .get()
                    .expect("missing image set queue registrations"),
            )
            .len()
        };
        assert_eq!(registered_queue_count(), 2);

        // An unchanged assignment preserves valid set caches as well as avoiding promotion.
        sharing.set_ranges(
            &dense,
            info,
            SharingMode::Exclusive(Some((7, 3))),
            &[image_subresource_range(A::COLOR, 0..1, 0..1)],
        );
        assert_eq!(lhs.queue(), Some((7, 3)));
        assert_eq!(rhs.queue(), Some((7, 3)));

        sharing.set_ranges(
            &dense,
            info,
            SharingMode::Exclusive(Some((8, 4))),
            &[image_subresource_range(A::COLOR, 0..1, 0..1)],
        );
        assert_eq!(lhs.queue(), None);
        assert_eq!(rhs.queue(), None);

        drop(rhs);
        sharing.invalidate_image_set_queues();
        assert_eq!(registered_queue_count(), 1);

        sharing.unregister_image_set_queue(&lhs);
        assert_eq!(registered_queue_count(), 0);
    }

    #[test]
    pub fn image_ownership_set_promotes_dense_on_partial_update() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense = Mutex::new(None);

        sharing.set_ranges(
            &dense,
            info,
            SharingMode::Exclusive(Some((7, 3))),
            &[image_subresource_range(A::COLOR, 0..1, 0..1)],
        );

        match &sharing {
            Sharing::Exclusive(exclusive) => {
                assert!(exclusive.is_dense_sharing_active());
            }
            Sharing::Concurrent => panic!("expected exclusive ownership"),
        }

        let dense = dense.lock();

        #[cfg(not(feature = "parking_lot"))]
        let dense = dense.expect("poisoned image dense lock");

        let dense = dense.as_ref().expect("missing dense sharing state");
        assert_eq!(
            dense.subresource(0, 0, 0),
            SharingMode::Exclusive(Some((7, 3)))
        );
        assert_eq!(dense.subresource(0, 1, 0), SharingMode::Exclusive(None));
        assert_eq!(dense.subresource(0, 0, 1), SharingMode::Exclusive(None));
        assert_eq!(dense.subresource(0, 1, 1), SharingMode::Exclusive(None));
    }

    #[test]
    pub fn image_ownership_set_whole_image_stays_uniform() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 2, 2);
        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense = Mutex::new(None);

        sharing.set_ranges(
            &dense,
            info,
            SharingMode::Exclusive(Some((1, 2))),
            &[image_subresource_range(A::COLOR, 0..2, 0..2)],
        );

        match &sharing {
            Sharing::Exclusive(exclusive) => {
                assert!(!exclusive.is_dense_sharing_active());
                assert!(exclusive.image_set_queues.get().is_none());
                assert_eq!(
                    SharingMode::decode(exclusive.uniform.load(Ordering::Acquire)),
                    SharingMode::Exclusive(Some((1, 2)))
                );
            }
            Sharing::Concurrent => panic!("expected exclusive ownership"),
        }
    }

    #[test]
    fn reduced_snapshot_preserves_layers_mips_and_aspects() {
        use vk::ImageAspectFlags as A;

        for format in [vk::Format::R8_UINT, vk::Format::D32_SFLOAT_S8_UINT] {
            let info = image_subresource(format, 4, 4);
            let aspects = format_aspect_mask(format);
            let range = image_subresource_range(aspects, 1..3, 1..3);
            let access = Access::new(info, AccessType::TransferWrite);
            let dense_access = Mutex::new(None);
            let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
            let dense_sharing = Mutex::new(None);

            // Exercise both the atomic and promoted ownership sources.
            for promoted in [false, true] {
                if promoted {
                    sharing.set_ranges(
                        &dense_sharing,
                        info,
                        SharingMode::Exclusive(Some((2, 1))),
                        &[range],
                    );
                }
                let snapshots = Image::sync_info_for_range(
                    &access,
                    &sharing,
                    &dense_access,
                    &dense_sharing,
                    info,
                    range,
                )
                .collect::<Vec<_>>();
                assert_eq!(snapshots.len(), aspects.as_raw().count_ones() as usize);
                for ((snapshot, owner), aspect) in snapshots.into_iter().zip(
                    [A::COLOR, A::DEPTH, A::STENCIL]
                        .into_iter()
                        .filter(|aspect| aspects.contains(*aspect)),
                ) {
                    assert_access_ranges_eq(
                        (AccessType::TransferWrite, snapshot.range),
                        (
                            AccessType::TransferWrite,
                            image_subresource_range(aspect, 1..3, 1..3),
                        ),
                    );
                    assert_eq!(
                        owner,
                        if promoted {
                            SharingMode::Exclusive(Some((2, 1)))
                        } else {
                            SharingMode::Exclusive(None)
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn reduced_snapshot_preserves_mixed_coverage() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 3, 3);
        let access = Access::new(info, AccessType::TransferRead);
        let dense_access = Mutex::new(None);
        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense_sharing = Mutex::new(None);
        let changed = image_subresource_range(A::COLOR, 1..2, 1..2);
        access
            .swap(&dense_access, info, AccessType::TransferWrite, changed)
            .for_each(drop);
        sharing.set_ranges(
            &dense_sharing,
            info,
            SharingMode::Exclusive(Some((2, 1))),
            &[changed],
        );
        let mut visited = [[false; 3]; 3];
        for (snapshot, owner) in Image::sync_info_for_range(
            &access,
            &sharing,
            &dense_access,
            &dense_sharing,
            info,
            image_subresource_range(A::COLOR, 0..3, 0..3),
        ) {
            let range = snapshot.range;
            assert!(range.base_array_layer + range.layer_count <= 3);
            assert!(range.base_mip_level + range.level_count <= 3);
            for layer in range.base_array_layer..range.base_array_layer + range.layer_count {
                for mip in range.base_mip_level..range.base_mip_level + range.level_count {
                    assert!(!visited[layer as usize][mip as usize]);
                    visited[layer as usize][mip as usize] = true;
                    let changed = layer == 1 && mip == 1;
                    assert_eq!(
                        owner,
                        if changed {
                            SharingMode::Exclusive(Some((2, 1)))
                        } else {
                            SharingMode::Exclusive(None)
                        }
                    );
                    assert_eq!(
                        snapshot.layout,
                        access_type_to_layout(if changed {
                            AccessType::TransferWrite
                        } else {
                            AccessType::TransferRead
                        })
                    );
                }
            }
        }
        assert!(visited.into_iter().flatten().all(|visited| visited));
    }

    #[test]
    fn reduced_partial_noop_does_not_promote_access() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 64, 8);
        let image = Access::new(info, AccessType::TransferWrite);
        let dense = Mutex::new(None);
        let range = image_subresource_range(A::COLOR, 63..64, 7..8);
        let mut iter = image.swap(&dense, info, AccessType::TransferWrite, range);
        assert!(matches!(iter, AccessIter::Uniform(_)));
        assert_access_ranges_eq(iter.next().unwrap(), (AccessType::TransferWrite, range));
        assert!(iter.next().is_none());
    }

    #[test]
    fn reduced_ownership_equalization_uses_one_value() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 64, 8);
        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense = Mutex::new(None);
        let owner = SharingMode::Exclusive(Some((2, 1)));
        sharing.set_ranges(
            &dense,
            info,
            owner,
            &[image_subresource_range(A::COLOR, 0..32, 0..8)],
        );
        sharing.set_ranges(
            &dense,
            info,
            owner,
            &[image_subresource_range(A::COLOR, 32..64, 0..8)],
        );
        {
            let map = dense.lock();
            #[cfg(not(feature = "parking_lot"))]
            let map = map.unwrap();
            let map = map.as_ref().unwrap();
            assert_eq!(map.uniform_value(), Some(owner));
            assert_eq!(map.values.len(), 1);
        }
        let owner = SharingMode::Exclusive(Some((3, 0)));
        SHARING_LOCKS.with(|count| count.set(0));
        sharing.set_ranges(
            &dense,
            info,
            owner,
            &[image_subresource_range(A::COLOR, 0..64, 0..8)],
        );
        for _ in 0..16 {
            sharing.set_ranges(
                &dense,
                info,
                owner,
                &[
                    image_subresource_range(A::COLOR, 1..3, 2..4),
                    image_subresource_range(A::COLOR, 5..7, 6..8),
                ],
            );
            let access = Access::new(info, AccessType::TransferRead);
            let dense_access = Mutex::new(None);
            let snapshots = Image::sync_info_for_range(
                &access,
                &sharing,
                &dense_access,
                &dense,
                info,
                image_subresource_range(A::COLOR, 0..64, 0..8),
            )
            .collect::<Vec<_>>();
            assert_eq!(snapshots.len(), 1);
            assert_eq!(snapshots[0].1, owner);
        }
        SHARING_LOCKS.with(|count| assert_eq!(count.get(), 0));
    }

    #[test]
    fn reduced_uniform_check_does_not_scan_dense_values() {
        use std::cell::Cell;

        #[derive(Clone, Copy)]
        struct Value<'a>(u8, &'a Cell<usize>);
        impl PartialEq for Value<'_> {
            fn eq(&self, other: &Self) -> bool {
                self.1.set(self.1.get() + 1);
                self.0 == other.0
            }
        }

        let comparisons = Cell::new(0);
        let info = image_subresource(vk::Format::R8_UINT, 64, 8);
        let mut map = DenseMap::new(info, Value(0, &comparisons));
        map.swap(
            Value(1, &comparisons),
            image_subresource_range(vk::ImageAspectFlags::COLOR, 63..64, 7..8),
        )
        .for_each(drop);
        comparisons.set(0);
        assert!(map.uniform_value().is_none());
        assert_eq!(comparisons.get(), 0);

        map.set_range(
            Value(2, &comparisons),
            image_subresource_range(vk::ImageAspectFlags::COLOR, 0..64, 0..8),
        );
        assert_eq!(comparisons.get(), 0);
        assert_eq!(map.values.len(), 1);
        assert_eq!(map.subresource(0, 63, 7).0, 2);
    }

    #[test]
    fn reduced_dense_map_matches_subresource_oracle() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::D32_SFLOAT_S8_UINT, 4, 3);
        let mut map = DenseMap::new(info, 0u8);
        let mut expected = [0u8; 24];
        let mut rng = SmallRng::seed_from_u64(83);
        for iteration in 0..10_000 {
            let layer = rng.random_range(0..4);
            let mip = rng.random_range(0..3);
            let range = image_subresource_range(
                [A::DEPTH, A::STENCIL, A::DEPTH | A::STENCIL][rng.random_range(0..3)],
                layer..rng.random_range(layer + 1..=4),
                mip..rng.random_range(mip + 1..=3),
            );
            let value = rng.random_range(0..3);
            if iteration % 2 == 0 {
                map.set_range(value, range);
            } else {
                let mut iter = map.swap(value, range);
                // Check yielded old values, then exercise completion on early drop.
                for _ in 0..iteration % 5 {
                    let Some((previous, range)) = iter.next() else {
                        break;
                    };
                    for cell in ImageSubresourceRangeIter::new(range) {
                        let aspect = aspect_ordinal(A::DEPTH | A::STENCIL, cell.aspect_mask);
                        let idx = (cell.base_array_layer * 6
                            + cell.base_mip_level * 2
                            + aspect as u32) as usize;
                        assert_eq!(previous, expected[idx]);
                    }
                }
            }
            for cell in ImageSubresourceRangeIter::new(range) {
                let aspect = aspect_ordinal(A::DEPTH | A::STENCIL, cell.aspect_mask);
                let idx =
                    (cell.base_array_layer * 6 + cell.base_mip_level * 2 + aspect as u32) as usize;
                expected[idx] = value;
            }
            assert_eq!(
                map.transitions,
                expected
                    .windows(2)
                    .filter(|pair| pair[0] != pair[1])
                    .count()
            );
            assert_eq!(
                map.uniform_value(),
                expected
                    .iter()
                    .all(|value| *value == expected[0])
                    .then_some(expected[0])
            );
            for layer in 0..4 {
                for mip in 0..3 {
                    for aspect in 0..2 {
                        assert_eq!(
                            map.subresource(aspect, layer, mip),
                            expected[(layer * 6 + mip * 2 + aspect as u32) as usize]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reduced_snapshot_keeps_queue_indices_separate() {
        use vk::ImageAspectFlags as A;

        let info = image_subresource(vk::Format::R8_UINT, 1, 2);
        let access = Access::new(info, AccessType::TransferWrite);
        let dense_access = Mutex::new(None);
        let sharing = Sharing::new(info, vk::SharingMode::EXCLUSIVE);
        let dense_sharing = Mutex::new(None);
        for mip in 0..2 {
            sharing.set_ranges(
                &dense_sharing,
                info,
                SharingMode::Exclusive(Some((2, mip))),
                &[image_subresource_range(A::COLOR, 0..1, mip..mip + 1)],
            );
        }
        let snapshots = Image::sync_info_for_range(
            &access,
            &sharing,
            &dense_access,
            &dense_sharing,
            info,
            image_subresource_range(A::COLOR, 0..1, 0..2),
        )
        .collect::<Vec<_>>();
        assert_eq!(snapshots.len(), 2);
        for (mip, (snapshot, owner)) in snapshots.into_iter().enumerate() {
            assert_eq!(owner, SharingMode::Exclusive(Some((2, mip as u32))));
            assert_access_ranges_eq(
                (AccessType::TransferWrite, snapshot.range),
                (
                    AccessType::TransferWrite,
                    image_subresource_range(A::COLOR, 0..1, mip as u32..mip as u32 + 1),
                ),
            );
        }
    }

    fn image_subresource(
        format: vk::Format,
        array_layer_count: u32,
        mip_level_count: u32,
    ) -> ImageInfo {
        ImageInfo::image_2d(1, 1, format, vk::ImageUsageFlags::empty())
            .into_builder()
            .array_layer_count(array_layer_count)
            .mip_level_count(mip_level_count)
            .build()
    }

    fn image_subresource_range(
        aspect_mask: vk::ImageAspectFlags,
        array_layers: Range<u32>,
        mip_levels: Range<u32>,
    ) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask,
            base_array_layer: array_layers.start,
            base_mip_level: mip_levels.start,
            layer_count: array_layers.len() as _,
            level_count: mip_levels.len() as _,
        }
    }

    #[test]
    pub fn image_subresource_range_contains() {
        use {
            super::image_subresource_range_contains as f, image_subresource_range as i,
            vk::ImageAspectFlags as A,
        };

        assert!(f(i(A::COLOR, 0..1, 0..1), i(A::COLOR, 0..1, 0..1)));
        assert!(f(i(A::COLOR, 0..2, 0..1), i(A::COLOR, 0..1, 0..1)));
        assert!(f(i(A::COLOR, 0..1, 0..2), i(A::COLOR, 0..1, 0..1)));
        assert!(f(i(A::COLOR, 0..2, 0..2), i(A::COLOR, 0..1, 0..1)));
        assert!(!f(i(A::COLOR, 0..1, 1..3), i(A::COLOR, 0..1, 0..1)));
        assert!(!f(i(A::COLOR, 1..3, 0..1), i(A::COLOR, 0..1, 0..1)));
        assert!(!f(i(A::COLOR, 0..1, 1..3), i(A::COLOR, 0..1, 0..2)));
        assert!(!f(i(A::COLOR, 1..3, 0..1), i(A::COLOR, 0..2, 0..1)));
    }

    #[test]
    pub fn image_subresource_range_intersects() {
        use {
            super::image_subresource_range_intersects as f, image_subresource_range as i,
            vk::ImageAspectFlags as A,
        };

        assert!(f(i(A::COLOR, 0..1, 0..1), i(A::COLOR, 0..1, 0..1)));
        assert!(!f(i(A::COLOR, 0..1, 0..1), i(A::DEPTH, 0..1, 0..1)));

        assert!(!f(i(A::COLOR, 0..1, 0..1), i(A::COLOR, 1..2, 0..1)));
        assert!(!f(i(A::COLOR, 0..1, 0..1), i(A::COLOR, 0..1, 1..2)));
        assert!(!f(i(A::COLOR, 0..1, 0..1), i(A::DEPTH, 1..2, 0..1)));
        assert!(!f(i(A::COLOR, 0..1, 0..1), i(A::DEPTH, 0..1, 1..2)));
        assert!(!f(i(A::COLOR, 1..2, 1..2), i(A::COLOR, 0..1, 0..1)));

        assert!(f(
            i(A::DEPTH | A::STENCIL, 2..3, 3..5),
            i(A::DEPTH, 2..3, 2..4)
        ));
        assert!(f(
            i(A::DEPTH | A::STENCIL, 2..3, 3..5),
            i(A::DEPTH, 2..3, 4..6)
        ));
        assert!(!f(
            i(A::DEPTH | A::STENCIL, 2..3, 3..5),
            i(A::DEPTH, 2..3, 2..3)
        ));
        assert!(!f(
            i(A::DEPTH | A::STENCIL, 2..3, 3..5),
            i(A::DEPTH, 2..3, 5..6)
        ));
    }

    #[test]
    pub fn image_subresource_range_normalize_remaining_counts() {
        let info = image_subresource(vk::Format::R8_UINT, 4, 6);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_array_layer: 1,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
            base_mip_level: 2,
            level_count: vk::REMAINING_MIP_LEVELS,
        };

        let range = info.resolve_subresource_counts(range);

        assert_eq!(range.base_array_layer, 1);
        assert_eq!(range.layer_count, 3);
        assert_eq!(range.base_mip_level, 2);
        assert_eq!(range.level_count, 4);
    }

    #[test]
    pub fn image_view_info() {
        let info = ImageViewInfo::new(vk::Format::default(), vk::ImageViewType::TYPE_1D);
        let builder = info.into_builder().build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_view_info_builder() {
        let info = ImageViewInfo::new(vk::Format::default(), vk::ImageViewType::TYPE_1D);
        let builder = ImageViewInfoBuilder::default()
            .format(vk::Format::default())
            .view_type(vk::ImageViewType::TYPE_1D)
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .build();

        assert_eq!(info, builder);
    }

    #[test]
    pub fn image_view_info_builder_defaults() {
        assert_eq!(
            ImageViewInfoBuilder::default().build(),
            ImageViewInfo::new(vk::Format::UNDEFINED, vk::ImageViewType::TYPE_2D)
        );
    }

    #[test]
    #[ignore = "requires Vulkan device"]
    fn vulkan_image_view_cache_exact_keys_and_concurrent_creation() -> Result<(), DriverError> {
        let device = crate::test_support::TestDevice::new()?;
        let mut info = ImageInfo::image_2d_array(
            8,
            8,
            4,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED,
        );
        info.flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        info.mip_level_count = 3;
        let image = Image::create(&device, info)?;
        let full = info.into_image_view();
        let slice = ImageViewInfo {
            array_layer_count: 1,
            mip_level_count: 1,
            ..full
        };

        let barrier = std::sync::Barrier::new(4);
        let handles = std::thread::scope(|scope| {
            [full, slice, full, slice]
                .map(|key| {
                    let barrier = &barrier;
                    let image = &image;
                    scope.spawn(move || {
                        barrier.wait();
                        image.view(key)
                    })
                })
                .map(|thread| thread.join().unwrap())
        });
        let [full_a, slice_a, full_b, slice_b] = handles;
        assert_eq!(full_a?, full_b?);
        assert_eq!(slice_a?, slice_b?);

        let keys = [
            full,
            slice,
            ImageViewInfo {
                base_mip_level: 1,
                ..slice
            },
            ImageViewInfo {
                base_array_layer: 1,
                ..slice
            },
            ImageViewInfo {
                view_type: vk::ImageViewType::TYPE_2D,
                ..slice
            },
            ImageViewInfo {
                format: vk::Format::R8G8B8A8_SRGB,
                ..full
            },
            ImageViewInfo {
                array_layer_count: vk::REMAINING_ARRAY_LAYERS,
                ..full
            },
            ImageViewInfo {
                mip_level_count: vk::REMAINING_MIP_LEVELS,
                ..full
            },
        ];
        for key in keys.into_iter().chain(keys.into_iter().rev()) {
            let handle = image.view(key)?;
            image.with_image_view_cache(|views| assert_eq!(views[&key].image_view, handle));
        }
        image.with_image_view_cache(|views| assert_eq!(views.len(), keys.len()));

        let depth_stencil_format = [
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT_S8_UINT,
        ]
        .into_iter()
        .find(|&format| {
            device
                .physical
                .format_properties(format)
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
        .expect("missing depth/stencil attachment format");
        let depth = Image::create(
            &device,
            ImageInfo::image_2d(
                8,
                8,
                depth_stencil_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ),
        )?;
        let full = depth.info.into_image_view();
        for aspect_mask in [
            full.aspect_mask,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageAspectFlags::STENCIL,
        ] {
            let key = ImageViewInfo {
                aspect_mask,
                ..full
            };
            let handle = depth.view(key)?;
            depth.with_image_view_cache(|views| assert_eq!(views[&key].image_view, handle));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan device"]
    fn vulkan_image_view_cache_detach_moves_owners() -> Result<(), DriverError> {
        let device = crate::test_support::TestDevice::new()?;
        let info = ImageInfo::image_2d(
            8,
            8,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED,
        );
        let backing = Image::create(&device, info)?;
        // The backing outlives both wrappers; neither owns its allocation.
        let source = unsafe { Image::from_raw(&device, backing.handle, info) };
        let full = info.into_image_view();
        let remaining = ImageViewInfo::new(info.format, vk::ImageViewType::TYPE_2D);
        let ids = [
            source.view(full)?.as_raw(),
            source.view(remaining)?.as_raw(),
        ];

        let detached = unsafe { source.to_detached() };
        source.with_image_view_cache(|views| assert!(views.is_empty()));
        assert_eq!(detached.view(full)?.as_raw(), ids[0]);
        assert_eq!(detached.view(remaining)?.as_raw(), ids[1]);

        let replacement = source.view(full)?;
        source.with_image_view_cache(|views| assert_eq!(views[&full].image_view, replacement));
        drop(detached);
        assert_eq!(source.view(full)?, replacement);
        Ok(())
    }
}
