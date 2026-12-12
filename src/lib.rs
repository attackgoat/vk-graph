/*!

A high-performance [Vulkan](https://www.vulkan.org/) driver with automated resource management and
execution. Start with [`Graph`] — bind resources, record commands, and submit for execution.

- **Beginner**: [`Graph`], [`cmd`], [`node`], [`pool`] — the high-level graph API
- **Intermediate**: [`driver`] — smart-pointer Vulkan wrappers (resources, pipelines, device)
- **Expert**: [`driver::ash`] exposes raw Vulkan bindings, and [`driver::sync`] provides
  synchronization types and barrier helpers.

For installation, guides, and examples see the [Guide Book](https://attackgoat.github.io/vk-graph).

For optional DLSS Ray Reconstruction and NRD denoising adapters, see the independently maintained
[nvidia-rs integrations](https://github.com/attackgoat/nvidia#renderer-integrations).

*/

#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

#[cfg(test)]
extern crate self as vk_graph;

pub mod cmd;
pub mod driver;
pub mod node;
pub mod pool;
pub mod resource;
pub mod stream;
pub mod submission;

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
pub(crate) mod test_support;

mod fixture;
mod lazy_str;

pub use self::lazy_str::LazyStr;

#[doc(hidden)]
pub use self::fixture::Fixture;

use {
    self::{
        cmd::{AttachmentIndex, Binding, Command, SubresourceAccess, ViewInfo},
        node::{
            AccelerationStructureLeaseNode, AccelerationStructureNode,
            AccelerationStructureSetNode, AnyAccelerationStructureNode, AnyBufferNode,
            AnyImageNode, AnyMicromapNode, BufferLeaseNode, BufferNode, ImageLeaseNode, ImageNode,
            ImageSetNode, MicromapLeaseNode, MicromapNode, SwapchainImageNode,
        },
        resource::{
            AccelerationStructureSet, ImageSet, ResourceSetAccessType, ResourceSetIndex,
            ResourceSetMap,
        },
    },
    crate::{
        cmd::{ClearColorValue, CommandRef},
        driver::{
            DescriptorBindingMap,
            accel_struct::AccelerationStructureInfo,
            buffer::BufferInfo,
            compute::ComputePipeline,
            descriptor_set::DescriptorSet,
            format_aspect_mask,
            graphics::{DepthStencilInfo, GraphicsPipeline},
            image::{ImageInfo, ImageViewInfo, SampleCount},
            micromap::{Micromap, MicromapInfo},
            ray_tracing::RayTracingPipeline,
            render_pass::ResolveMode,
            shader::PipelineDescriptorInfo,
            sync::AccessType,
        },
        driver::{
            accel_struct::AccelerationStructure, buffer::Buffer, image::Image,
            swapchain::SwapchainImage,
        },
        pool::Lease,
        submission::Submission,
    },
    ash::vk,
    smallvec::SmallVec,
    std::{
        cell::RefCell,
        cmp::Ord,
        collections::{BTreeMap, HashMap},
        fmt::{Debug, Formatter},
        mem,
        ops::{Deref, DerefMut, Range},
        sync::{
            Arc,
            atomic::{AtomicU8, Ordering},
        },
    },
};

#[cfg(feature = "checked")]
use self::resource::{
    PhysicalAccelerationStructureId, PhysicalImageId, PhysicalMicromapId, ResourceSet,
};

#[cfg(feature = "checked")]
use std::collections::HashSet;

#[cfg(feature = "checked")]
use std::sync::atomic::AtomicU64;

type CommandFn = Arc<dyn for<'a> Fn(CommandRef<'a>) + Send + Sync>;
type CommandFnOnce = Box<dyn FnOnce(CommandRef) + Send>;
type NodeAccesses = SmallVec<[SubresourceAccess; 1]>;
type NodeIndex = usize;

#[derive(Debug)]
struct AtomicCommandExecution(AtomicU8);

impl AtomicCommandExecution {
    const PENDING: u8 = 0xf0;
    const EXECUTED: u8 = 0xf1;
    const ABANDONED: u8 = 0xf2;
    const SUBMITTED: u8 = 0xf3;
    const SUBMITTED_ABANDONED: u8 = 0xf4;

    fn new_pending() -> Arc<Self> {
        Arc::new(Self(AtomicU8::new(Self::PENDING)))
    }

    fn compare_pending_exchange_abandoned(&self) {
        let _ = self
            .0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |state| match state {
                Self::PENDING => Some(Self::ABANDONED),
                Self::SUBMITTED => Some(Self::SUBMITTED_ABANDONED),
                _ => None,
            });
    }

    fn signal_submitted(&self) {
        let _ = self.0.compare_exchange(
            Self::PENDING,
            Self::SUBMITTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    fn compare_pending_exchange_executed(&self) {
        let _ = self
            .0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                matches!(state, Self::PENDING | Self::SUBMITTED).then_some(Self::EXECUTED)
            });
    }

    fn load(&self) -> u8 {
        self.0.load(Ordering::Acquire)
    }
}

impl Drop for AtomicCommandExecution {
    fn drop(&mut self) {
        self.compare_pending_exchange_abandoned();
    }
}

/// Tracks whether a graph command has completed device execution.
#[derive(Clone, Debug)]
pub struct CommandExecution(Arc<AtomicCommandExecution>);

impl CommandExecution {
    /// Returns `true` after a successful Vulkan queue submission of this command.
    /// This milestone is sticky, including if completion is later abandoned. It does not
    /// imply fence completion or replace queue ordering and resource barriers. Never waits.
    /// Returns `Ok(false)` while unsubmitted, or [`CommandExecutionAbandoned`] if discarded
    /// before submission. A failed submit attempt leaves a retained recording unsubmitted.
    pub fn has_submitted(&self) -> Result<bool, CommandExecutionAbandoned> {
        match self.0.load() {
            AtomicCommandExecution::PENDING => Ok(false),
            AtomicCommandExecution::ABANDONED => Err(CommandExecutionAbandoned),
            _ => Ok(true),
        }
    }

    /// Returns `true` when the tracked command has completed device execution.
    ///
    /// Returns [`CommandExecutionAbandoned`] if the graph command can no longer execute, such as
    /// when the graph, submission, or queued work was dropped before successful completion.
    pub fn has_executed(&self) -> Result<bool, CommandExecutionAbandoned> {
        match self.0.load() {
            AtomicCommandExecution::PENDING | AtomicCommandExecution::SUBMITTED => Ok(false),
            AtomicCommandExecution::EXECUTED => Ok(true),
            _ => Err(CommandExecutionAbandoned),
        }
    }
}

/// Error returned when a tracked command execution can no longer complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CommandExecutionAbandoned;

impl From<CommandExecutionAbandoned> for crate::driver::DriverError {
    fn from(_: CommandExecutionAbandoned) -> Self {
        Self::InvalidData
    }
}

#[derive(Debug, Default)]
enum CommandExecutions {
    #[default]
    None,
    One(Arc<AtomicCommandExecution>),
    Many(Arc<[Arc<AtomicCommandExecution>]>),
}

impl Clone for CommandExecutions {
    fn clone(&self) -> Self {
        Self::None
    }
}

impl CommandExecutions {
    fn extend(&mut self, other: Self) {
        match (mem::take(self), other) {
            (Self::None, rhs) => *self = rhs,
            (lhs, Self::None) => *self = lhs,
            (Self::One(lhs), Self::One(rhs)) => *self = Self::Many(Arc::from([lhs, rhs])),
            (Self::One(lhs), Self::Many(rhs)) => {
                let mut states = Vec::with_capacity(rhs.len() + 1);
                states.push(lhs);
                states.extend(rhs.iter().cloned());
                *self = Self::Many(Arc::from(states));
            }
            (Self::Many(lhs), Self::One(rhs)) => {
                let mut states = Vec::with_capacity(lhs.len() + 1);
                states.extend(lhs.iter().cloned());
                states.push(rhs);
                *self = Self::Many(Arc::from(states));
            }
            (Self::Many(lhs), Self::Many(rhs)) => {
                let mut states = Vec::with_capacity(lhs.len() + rhs.len());
                states.extend(lhs.iter().cloned());
                states.extend(rhs.iter().cloned());
                *self = Self::Many(Arc::from(states));
            }
        }
    }

    fn for_each(&self, mut f: impl FnMut(&AtomicCommandExecution)) {
        match self {
            Self::None => {}
            Self::One(state) => f(state),
            Self::Many(states) => {
                for state in states.iter() {
                    f(state);
                }
            }
        }
    }

    fn signal_abandoned(&self) {
        self.for_each(AtomicCommandExecution::compare_pending_exchange_abandoned);
    }

    fn signal_executed(&self) {
        self.for_each(AtomicCommandExecution::compare_pending_exchange_executed);
    }

    fn signal_submitted(&self) {
        self.for_each(AtomicCommandExecution::signal_submitted);
    }

    fn track(&mut self) -> CommandExecution {
        let tracker = AtomicCommandExecution::new_pending();
        let cmd_exec = CommandExecution(tracker.clone());
        self.extend(Self::One(tracker));

        cmd_exec
    }
}

#[derive(Debug)]
enum AnyResource {
    AccelerationStructure(Arc<AccelerationStructure>),
    AccelerationStructureArg(AccelerationStructureInfo),
    AccelerationStructureLease(Arc<Lease<AccelerationStructure>>),
    Buffer(Arc<Buffer>),
    BufferArg(BufferInfo),
    BufferLease(Arc<Lease<Buffer>>),
    Image(Arc<Image>),
    ImageArg(ImageInfo),
    ImageLease(Arc<Lease<Image>>),
    Micromap(Arc<Micromap>),
    MicromapArg(MicromapInfo),
    MicromapLease(Arc<Lease<Micromap>>),
    SwapchainImage(Box<SwapchainImage>),
}

impl AnyResource {
    fn as_accel_struct(&self) -> Option<&AccelerationStructure> {
        Some(match self {
            Self::AccelerationStructure(resource) => resource,
            Self::AccelerationStructureLease(resource) => resource,
            _ => return None,
        })
    }

    fn as_buffer(&self) -> Option<&Buffer> {
        Some(match self {
            Self::Buffer(resource) => resource,
            Self::BufferLease(resource) => resource,
            _ => return None,
        })
    }

    fn as_image(&self) -> Option<&Image> {
        Some(match self {
            Self::Image(resource) => resource,
            Self::ImageLease(resource) => resource,
            Self::SwapchainImage(resource) => resource,
            _ => return None,
        })
    }

    fn as_micromap(&self) -> Option<&Micromap> {
        Some(match self {
            Self::Micromap(resource) => resource,
            Self::MicromapLease(resource) => resource,
            _ => return None,
        })
    }

    fn expect_accel_struct(&self) -> &AccelerationStructure {
        self.as_accel_struct()
            .expect("missing acceleration structure resource")
    }

    pub(crate) fn expect_accel_struct_info(
        &self,
    ) -> crate::driver::accel_struct::AccelerationStructureInfo {
        match self {
            Self::AccelerationStructure(resource) => resource.info,
            Self::AccelerationStructureArg(info) => *info,
            Self::AccelerationStructureLease(resource) => resource.info,
            _ => panic!("missing acceleration structure resource"),
        }
    }

    #[inline]
    fn expect_buffer(&self) -> &Buffer {
        self.as_buffer().expect("missing buffer resource")
    }

    pub(crate) fn expect_buffer_info(&self) -> crate::driver::buffer::BufferInfo {
        match self {
            Self::Buffer(resource) => resource.info,
            Self::BufferArg(info) => *info,
            Self::BufferLease(resource) => resource.info,
            _ => panic!("missing buffer resource"),
        }
    }

    #[inline]
    fn expect_image(&self) -> &Image {
        self.as_image().expect("missing image resource")
    }

    pub(crate) fn expect_image_info(&self) -> ImageInfo {
        match self {
            Self::Image(resource) => resource.info,
            Self::ImageArg(info) => *info,
            Self::ImageLease(resource) => resource.info,
            Self::SwapchainImage(resource) => resource.info,
            _ => panic!("missing image resource"),
        }
    }

    fn expect_micromap(&self) -> &Micromap {
        self.as_micromap().expect("missing micromap resource")
    }

    pub(crate) fn expect_micromap_info(&self) -> MicromapInfo {
        match self {
            Self::Micromap(resource) => resource.info,
            Self::MicromapArg(info) => *info,
            Self::MicromapLease(resource) => resource.info,
            _ => panic!("missing micromap resource"),
        }
    }
}

impl Clone for AnyResource {
    fn clone(&self) -> Self {
        match self {
            Self::AccelerationStructure(resource) => {
                Self::AccelerationStructure(Arc::clone(resource))
            }
            Self::AccelerationStructureArg(info) => Self::AccelerationStructureArg(*info),
            Self::AccelerationStructureLease(resource) => {
                Self::AccelerationStructureLease(Arc::clone(resource))
            }
            Self::Buffer(resource) => Self::Buffer(Arc::clone(resource)),
            Self::BufferArg(info) => Self::BufferArg(*info),
            Self::BufferLease(resource) => Self::BufferLease(Arc::clone(resource)),
            Self::Image(resource) => Self::Image(Arc::clone(resource)),
            Self::ImageArg(info) => Self::ImageArg(*info),
            Self::ImageLease(resource) => Self::ImageLease(Arc::clone(resource)),
            Self::Micromap(resource) => Self::Micromap(Arc::clone(resource)),
            Self::MicromapArg(info) => Self::MicromapArg(*info),
            Self::MicromapLease(resource) => Self::MicromapLease(Arc::clone(resource)),
            Self::SwapchainImage(resource) => {
                Self::SwapchainImage(Box::new(unsafe { resource.to_detached() }))
            }
        }
    }
}

macro_rules! any_resource_from_arc {
    ($name:ident) => {
        paste::paste! {
            impl From<Arc<$name>> for AnyResource {
                fn from(resource: Arc<$name>) -> Self {
                    Self::$name(resource)
                }
            }

            impl From<Arc<Lease<$name>>> for AnyResource {
                fn from(resource: Arc<Lease<$name>>) -> Self {
                    Self::[<$name Lease>](resource)
                }
            }
        }
    };
}

any_resource_from_arc!(AccelerationStructure);
any_resource_from_arc!(Buffer);
any_resource_from_arc!(Image);
any_resource_from_arc!(Micromap);

#[derive(Clone, Copy, Debug)]
struct Attachment {
    array_layer_count: u32,
    aspect_mask: vk::ImageAspectFlags,
    base_array_layer: u32,
    base_mip_level: u32,
    format: vk::Format,
    mip_level_count: u32,
    sample_count: SampleCount,
    target: NodeIndex,
}

impl Attachment {
    fn new(image_view_info: ImageViewInfo, sample_count: SampleCount, target: NodeIndex) -> Self {
        Self {
            array_layer_count: image_view_info.array_layer_count,
            aspect_mask: image_view_info.aspect_mask,
            base_array_layer: image_view_info.base_array_layer,
            base_mip_level: image_view_info.base_mip_level,
            format: image_view_info.format,
            mip_level_count: image_view_info.mip_level_count,
            sample_count,
            target,
        }
    }

    #[cfg(feature = "checked")]
    fn are_compatible(lhs: Option<Self>, rhs: Option<Self>) -> bool {
        // Two attachment references are compatible if they have matching format and sample
        // count, or are both VK_ATTACHMENT_UNUSED or the pointer that would contain the
        // reference is NULL
        let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
            return true;
        };

        Self::are_identical(lhs, rhs)
    }

    fn are_identical(lhs: Self, rhs: Self) -> bool {
        lhs.array_layer_count == rhs.array_layer_count
            && lhs.base_array_layer == rhs.base_array_layer
            && lhs.base_mip_level == rhs.base_mip_level
            && lhs.format == rhs.format
            && lhs.mip_level_count == rhs.mip_level_count
            && lhs.sample_count == rhs.sample_count
            && lhs.target == rhs.target
    }

    fn image_view_info(self, image_info: ImageInfo) -> ImageViewInfo {
        image_info
            .into_builder()
            .array_layer_count(self.array_layer_count)
            .mip_level_count(self.mip_level_count)
            .format(self.format)
            .into_image_view()
            .aspect_mask(self.aspect_mask)
            .base_array_layer(self.base_array_layer)
            .base_mip_level(self.base_mip_level)
            .build()
    }

    fn remap_nodes(&mut self, node_map: &[NodeIndex]) {
        self.target = node_map[self.target];
    }
}

#[derive(Clone, Copy, Debug)]
struct ColorAttachment {
    attachment: Attachment,
    load: LoadOp<[f32; 4]>,
    store: StoreOp,
    resolve: Option<ColorResolve>,
    is_input: bool,
    is_attachment: bool,
}

#[derive(Clone, Copy, Debug)]
struct ColorResolve {
    attachment: Attachment,
    src_attachment_idx: AttachmentIndex,
}

#[derive(Clone, Debug)]
struct CommandData {
    execs: Vec<Execution>,

    #[cfg(debug_assertions)]
    name: Option<String>,

    stream_scope_id: Option<u64>,
    tracking: CommandExecutions,
}

impl CommandData {
    fn descriptor_pool_sizes(
        &self,
    ) -> impl Iterator<Item = (bool, &HashMap<vk::DescriptorType, u32>)> {
        self.execs.iter().flat_map(|exec| {
            exec.pipeline.iter().flat_map(move |pipeline| {
                let descriptor_info = pipeline.descriptor_info();
                descriptor_info
                    .layouts
                    .iter()
                    .filter(move |(set, _)| !exec.descriptor_sets.contains_key(set))
                    .map(move |(set, layout)| {
                        (
                            layout.info().update_after_bind(),
                            &descriptor_info.pool_sizes[set],
                        )
                    })
            })
        })
    }

    fn expect_first_exec(&self) -> &Execution {
        self.execs.first().expect("missing command execution")
    }

    /// # Panics
    ///
    /// Panics if the execution list is empty (a command always has at least one execution).
    fn expect_last_exec(&self) -> &Execution {
        self.execs.last().expect("missing command execution")
    }

    /// # Panics
    ///
    /// Panics if the execution list is empty (a command always has at least one execution).
    fn expect_last_exec_mut(&mut self) -> &mut Execution {
        self.execs.last_mut().expect("missing command execution")
    }

    fn expect_last_pipeline(&self) -> &ExecutionPipeline {
        self.expect_last_exec()
            .pipeline
            .as_ref()
            .expect("missing command pipeline")
    }

    fn name(&self) -> &str {
        const DEFAULT: &str = "command";

        #[cfg(debug_assertions)]
        {
            self.name.as_deref().unwrap_or(DEFAULT)
        }

        #[cfg(not(debug_assertions))]
        {
            DEFAULT
        }
    }

    fn nodes(&self) -> impl Iterator<Item = NodeIndex> + '_ {
        self.execs
            .iter()
            .flat_map(|exec| exec.accesses.nodes().iter().copied())
    }

    fn remap_nodes(&mut self, node_map: &[NodeIndex]) {
        for exec in &mut self.execs {
            exec.remap_nodes(node_map);
        }
    }

    fn remap_resource_sets(&mut self, resource_set_map: &[ResourceSetIndex]) {
        for exec in &mut self.execs {
            exec.remap_resource_sets(resource_set_map);
        }
    }

    fn resource_set_indices(&self) -> impl Iterator<Item = ResourceSetIndex> + '_ {
        self.execs
            .iter()
            .flat_map(|exec| &exec.resource_set_accesses)
            .map(|access| access.resource_set_idx)
    }
}

impl Drop for CommandData {
    fn drop(&mut self) {
        self.tracking.signal_abandoned();
    }
}

enum CommandFunction {
    Once(CommandFnOnce),
    Reusable(CommandFn),
}

impl CommandFunction {
    #[cfg(feature = "checked")]
    fn is_reusable(&self) -> bool {
        matches!(self, Self::Reusable(_))
    }

    fn record(self, cmd: CommandRef<'_>) -> Option<Self> {
        match self {
            Self::Once(func) => {
                func(cmd);
                None
            }
            Self::Reusable(func) => {
                func(cmd);
                Some(Self::Reusable(func))
            }
        }
    }
}

impl Clone for CommandFunction {
    fn clone(&self) -> Self {
        match self {
            Self::Once(_) => panic!("one-shot command callback cannot be cloned"),
            Self::Reusable(func) => Self::Reusable(Arc::clone(func)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DepthStencilAttachment {
    attachment: Attachment,
    load: LoadOp<vk::ClearDepthStencilValue>,
    store: StoreOp,
    resolve: Option<DepthStencilResolve>,
    is_attachment: bool,
}

#[derive(Clone, Copy, Debug)]
struct DepthStencilResolve {
    attachment: Attachment,
    dst_attachment_idx: AttachmentIndex,
    depth_mode: Option<ResolveMode>,
    stencil_mode: Option<ResolveMode>,
}

#[derive(Clone, Default)]
struct Execution {
    accesses: ExecutionAccess,
    attachments: ExecutionAttachmentMap,
    bindings: BTreeMap<Binding, (NodeIndex, ViewInfo)>,
    descriptor_sets: BTreeMap<u32, DescriptorSet>,
    resource_set_accesses: SmallVec<[ResourceSetAccess; 1]>,

    correlated_view_mask: u32,
    depth_stencil: Option<DepthStencilInfo>,
    render_area: Option<vk::Rect2D>,
    view_mask: u32,

    func: Option<CommandFunction>,
    node_map: Option<Arc<[NodeIndex]>>,
    pipeline: Option<ExecutionPipeline>,
    resource_set_map: Option<Arc<[ResourceSetIndex]>>,
    stream_values: Option<Arc<stream::StreamValues>>,

    #[cfg(feature = "checked")]
    stream_graph_id: Option<GraphId>,
}

impl Execution {
    fn push_resource_set_access(&mut self, access: ResourceSetAccess) {
        if self.resource_set_accesses.contains(&access) {
            return;
        }

        self.resource_set_accesses.push(access);
    }

    fn remap_nodes(&mut self, node_map: &[NodeIndex]) {
        let original_node_map = self.node_map.as_ref().map_or_else(
            || Arc::from(node_map),
            |previous| {
                previous
                    .iter()
                    .map(|&node_idx| node_map[node_idx])
                    .collect()
            },
        );
        self.accesses.remap_nodes(node_map);
        self.attachments.remap_nodes(node_map);

        self.bindings = mem::take(&mut self.bindings)
            .into_iter()
            .map(|(binding, (node_idx, view))| (binding, (node_map[node_idx], view)))
            .collect();
        self.node_map = Some(original_node_map);
    }

    fn remap_resource_sets(&mut self, resource_set_map: &[ResourceSetIndex]) {
        let original_resource_set_map = self.resource_set_map.as_ref().map_or_else(
            || Arc::from(resource_set_map),
            |previous| {
                previous
                    .iter()
                    .map(|&index| resource_set_map[index.as_usize()])
                    .collect()
            },
        );
        for access in &mut self.resource_set_accesses {
            access.resource_set_idx = resource_set_map[access.resource_set_idx.as_usize()];
        }

        self.resource_set_map = Some(original_resource_set_map);
    }
}

impl Debug for Execution {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        // The only field missing is func which cannot easily be implemented because it is a
        // FnOnce
        f.debug_struct("Execution")
            .field("accesses", &self.accesses)
            .field("attachments", &self.attachments)
            .field("bindings", &self.bindings)
            .field("descriptor_sets", &self.descriptor_sets)
            .field("resource_set_accesses", &self.resource_set_accesses)
            .field("correlated_view_mask", &self.correlated_view_mask)
            .field("depth_stencil", &self.depth_stencil)
            .field("render_area", &self.render_area)
            .field("view_mask", &self.view_mask)
            .field("pipeline", &self.pipeline)
            .finish()
    }
}

/// Scheduling only needs the node IDs. Keep the subresource declarations in matching slots
/// so scanning the IDs never has to load a range or follow a spilled access list.
#[derive(Clone, Default)]
struct ExecutionAccess {
    nodes: ExecutionNodes,
    ranges: ExecutionRanges,
}

impl ExecutionAccess {
    fn contains(&self, node_idx: NodeIndex) -> bool {
        self.nodes.position(node_idx).is_some()
    }

    fn extend(
        &mut self,
        node_idx: NodeIndex,
        accesses: impl IntoIterator<Item = SubresourceAccess>,
    ) {
        let ExecutionRanges::Building(ranges) = &mut self.ranges else {
            panic!("execution accesses are frozen")
        };

        let idx = self.nodes.get_or_insert(node_idx);
        if idx == ranges.len() {
            ranges.push(NodeAccesses::new());
        }

        ranges[idx].extend(accesses);
    }

    fn freeze(&mut self) {
        let ExecutionRanges::Building(ranges) = &mut self.ranges else {
            return;
        };

        // Frozen streams can outlive the builder. Release spare capacity in wide access lists.
        for accesses in ranges.iter_mut() {
            accesses.shrink_to_fit();
        }

        if let ExecutionNodes::Indexed { nodes, .. } = &mut self.nodes {
            nodes.shrink_to_fit();
        }

        self.ranges = ExecutionRanges::Frozen(mem::take(ranges).into_boxed_slice());
    }

    fn get_mut(&mut self, node_idx: &NodeIndex) -> Option<&mut [SubresourceAccess]> {
        let ExecutionRanges::Building(ranges) = &mut self.ranges else {
            panic!("execution accesses are frozen")
        };

        let idx = self.nodes.position(*node_idx)?;
        Some(&mut ranges[idx])
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = (NodeIndex, &[SubresourceAccess])> {
        let ranges: &[NodeAccesses] = match &self.ranges {
            ExecutionRanges::Building(ranges) => ranges,
            ExecutionRanges::Frozen(ranges) => ranges,
        };
        debug_assert_eq!(self.nodes().len(), ranges.len());
        self.nodes()
            .iter()
            .copied()
            .zip(ranges.iter().map(SmallVec::as_slice))
    }

    fn nodes(&self) -> &[NodeIndex] {
        match &self.nodes {
            ExecutionNodes::Inline { nodes, len } => &nodes[..*len],
            ExecutionNodes::Indexed { nodes, .. } => nodes,
        }
    }

    fn push(&mut self, node_idx: NodeIndex, access: SubresourceAccess) {
        self.extend(node_idx, std::iter::once(access));
    }

    fn remap_nodes(&mut self, node_map: &[NodeIndex]) {
        // Aliases keep their original slots and range order, even when IDs become equal.
        let nodes: &mut [NodeIndex] = match &mut self.nodes {
            ExecutionNodes::Inline { nodes, len } => &mut nodes[..*len],
            ExecutionNodes::Indexed { nodes, .. } => nodes,
        };
        for node in nodes {
            *node = node_map[*node];
        }

        if let ExecutionNodes::Indexed { nodes, lookup } = &mut self.nodes {
            lookup.clear();
            lookup.extend(nodes.iter().copied().zip(0..));
        }
    }
}

impl Debug for ExecutionAccess {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[derive(Clone, Debug, Default)]
struct ExecutionAttachmentMap {
    color: Vec<Option<ColorAttachment>>,
    depth_stencil: Option<DepthStencilAttachment>,
}

impl ExecutionAttachmentMap {
    fn color_attachment(&self, attachment_idx: AttachmentIndex) -> Option<&ColorAttachment> {
        self.color
            .get(attachment_idx as usize)
            .and_then(|slot| slot.as_ref())
    }

    fn color_attachment_mut(
        &mut self,
        attachment_idx: AttachmentIndex,
    ) -> Option<&mut ColorAttachment> {
        self.color
            .get_mut(attachment_idx as usize)
            .and_then(|slot| slot.as_mut())
    }

    fn color_attachments(&self) -> impl Iterator<Item = (AttachmentIndex, &ColorAttachment)> + '_ {
        self.color
            .iter()
            .enumerate()
            .filter_map(|(attachment_idx, slot)| {
                Some((attachment_idx as AttachmentIndex, slot.as_ref()?))
            })
    }

    fn depth_stencil_attachment(&self) -> Option<&DepthStencilAttachment> {
        self.depth_stencil.as_ref()
    }

    fn depth_stencil_attachment_mut(&mut self) -> Option<&mut DepthStencilAttachment> {
        self.depth_stencil.as_mut()
    }

    fn remap_nodes(&mut self, node_map: &[NodeIndex]) {
        for attachment in self.color.iter_mut().flatten() {
            attachment.attachment.remap_nodes(node_map);

            if let Some(resolve) = &mut attachment.resolve {
                resolve.attachment.remap_nodes(node_map);
            }
        }

        if let Some(attachment) = &mut self.depth_stencil {
            attachment.attachment.remap_nodes(node_map);

            if let Some(resolve) = &mut attachment.resolve {
                resolve.attachment.remap_nodes(node_map);
            }
        }
    }

    fn set_color_attachment(
        &mut self,
        attachment_idx: AttachmentIndex,
        attachment: ColorAttachment,
    ) {
        let attachment_idx = attachment_idx as usize;

        if self.color.len() <= attachment_idx {
            self.color.resize(attachment_idx + 1, None);
        }

        #[cfg(feature = "checked")]
        {
            let existing_attachment = self.color[attachment_idx]
                .as_ref()
                .map(|&color| color.attachment);

            assert!(
                Attachment::are_compatible(existing_attachment, Some(attachment.attachment)),
                "incompatible with existing attachment"
            );
        }

        self.color[attachment_idx] = Some(attachment);
    }

    fn set_depth_stencil_attachment(&mut self, attachment: DepthStencilAttachment) {
        #[cfg(feature = "checked")]
        {
            let existing_attachment = self
                .depth_stencil
                .as_ref()
                .map(|&depth_stencil| depth_stencil.attachment);

            assert!(
                Attachment::are_compatible(existing_attachment, Some(attachment.attachment)),
                "incompatible with existing attachment"
            );
        }

        self.depth_stencil = Some(attachment);
    }
}

/// Eight IDs and a length fit in the space of the wide representation on 64-bit targets.
#[derive(Clone)]
enum ExecutionNodes {
    Indexed {
        lookup: HashMap<NodeIndex, usize>,
        nodes: Vec<NodeIndex>,
    },
    Inline {
        len: usize,
        nodes: [NodeIndex; 8],
    },
}

impl ExecutionNodes {
    fn get_or_insert(&mut self, node_idx: NodeIndex) -> usize {
        match self {
            Self::Inline { nodes, len } => {
                // Like the indexed lookup, use the last declaration after an aliased remap.
                if let Some(idx) = nodes[..*len].iter().rposition(|&node| node == node_idx) {
                    return idx;
                }

                let idx = *len;
                if idx < nodes.len() {
                    nodes[idx] = node_idx;
                    *len += 1;
                    return idx;
                }

                let mut ids = Vec::with_capacity(nodes.len() * 2);
                ids.extend_from_slice(nodes);
                ids.push(node_idx);
                *self = Self::Indexed {
                    lookup: ids.iter().copied().zip(0..).collect(),
                    nodes: ids,
                };
                idx
            }
            Self::Indexed { nodes, lookup } => *lookup.entry(node_idx).or_insert_with(|| {
                let idx = nodes.len();
                nodes.push(node_idx);
                idx
            }),
        }
    }

    fn position(&self, node_idx: NodeIndex) -> Option<usize> {
        match self {
            Self::Inline { nodes, len } => nodes[..*len].iter().rposition(|&node| node == node_idx),
            Self::Indexed { lookup, .. } => lookup.get(&node_idx).copied(),
        }
    }
}

impl Default for ExecutionNodes {
    fn default() -> Self {
        Self::Inline {
            nodes: Default::default(),
            len: 0,
        }
    }
}

#[derive(Clone, Debug)]
enum ExecutionPipeline {
    Compute(ComputePipeline),
    Graphics(GraphicsPipeline),
    RayTracing(RayTracingPipeline),
}

impl ExecutionPipeline {
    fn as_graphics(&self) -> Option<&GraphicsPipeline> {
        if let Self::Graphics(pipeline) = self {
            Some(pipeline)
        } else {
            None
        }
    }

    fn bind_point(&self) -> vk::PipelineBindPoint {
        match self {
            ExecutionPipeline::Compute(_) => vk::PipelineBindPoint::COMPUTE,
            ExecutionPipeline::Graphics(_) => vk::PipelineBindPoint::GRAPHICS,
            ExecutionPipeline::RayTracing(_) => vk::PipelineBindPoint::RAY_TRACING_KHR,
        }
    }

    fn descriptor_bindings(&self) -> &DescriptorBindingMap {
        match self {
            ExecutionPipeline::Compute(pipeline) => &pipeline.inner.descriptor_bindings,
            ExecutionPipeline::Graphics(pipeline) => &pipeline.inner.descriptor_bindings,
            ExecutionPipeline::RayTracing(pipeline) => &pipeline.inner.descriptor_bindings,
        }
    }

    fn descriptor_info(&self) -> &PipelineDescriptorInfo {
        match self {
            ExecutionPipeline::Compute(pipeline) => &pipeline.inner.descriptor_info,
            ExecutionPipeline::Graphics(pipeline) => &pipeline.inner.descriptor_info,
            ExecutionPipeline::RayTracing(pipeline) => &pipeline.inner.descriptor_info,
        }
    }

    fn expect_compute(&self) -> &ComputePipeline {
        if let Self::Compute(pipeline) = self {
            pipeline
        } else {
            panic!("missing compute pipeline")
        }
    }

    fn expect_graphics(&self) -> &GraphicsPipeline {
        self.as_graphics().expect("missing graphics pipeline")
    }

    fn expect_ray_tracing(&self) -> &RayTracingPipeline {
        if let Self::RayTracing(pipeline) = self {
            pipeline
        } else {
            panic!("missing ray tracing pipeline")
        }
    }

    fn layout(&self) -> vk::PipelineLayout {
        match self {
            ExecutionPipeline::Compute(pipeline) => pipeline.inner.layout,
            ExecutionPipeline::Graphics(pipeline) => pipeline.inner.layout,
            ExecutionPipeline::RayTracing(pipeline) => pipeline.inner.layout,
        }
    }
}

#[derive(Clone)]
enum ExecutionRanges {
    Building(Vec<NodeAccesses>),
    Frozen(Box<[NodeAccesses]>),
}

impl Default for ExecutionRanges {
    fn default() -> Self {
        Self::Building(Vec::new())
    }
}

/// A composable graph of Vulkan command buffer operations.
///
/// `Graph` instances are intended for one-time use.
///
/// The design of this code originated with a combination of
/// [`PassBuilder`](https://github.com/EmbarkStudios/kajiya/blob/main/crates/lib/kajiya-rg/src/pass_builder.rs)
/// and
/// [`graph.cpp`](https://github.com/Themaister/Granite/blob/master/renderer/graph.cpp).
#[derive(Debug, Default)]
pub struct Graph {
    cmds: Vec<CommandData>,
    resource_sets: ResourceSetMap,
    resources: ResourceMap,
    timestamp_queries: Option<Vec<Option<TimestampQueryData>>>,

    #[cfg(feature = "checked")]
    graph_id: GraphId,

    #[cfg(feature = "checked")]
    prepared_stream_acceleration_structure_accesses: HashSet<PhysicalAccelerationStructureId>,

    #[cfg(feature = "checked")]
    prepared_stream_image_accesses: HashSet<PhysicalImageId>,

    #[cfg(feature = "checked")]
    prepared_stream_micromap_accesses: HashSet<PhysicalMicromapId>,
}

impl Graph {
    /// Constructs a default `Graph`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty graph builder.
    pub fn builder() -> GraphBuilder {
        GraphBuilder::new()
    }

    pub(crate) fn assert_node_owner<N>(&self, _resource_node: &N)
    where
        N: Node,
    {
        #[cfg(feature = "checked")]
        _resource_node.assert_owner(self.graph_id);
    }

    #[cfg(feature = "checked")]
    fn assert_resource_set_members_are_not_accessed_directly(&self) {
        let mut accessed_resource_sets = HashSet::with_capacity(self.resource_sets.len());
        let mut member_acceleration_structures =
            HashMap::<PhysicalAccelerationStructureId, usize>::new();
        let mut member_images = HashMap::<PhysicalImageId, usize>::new();

        for access in self
            .cmds
            .iter()
            .flat_map(|cmd| &cmd.execs)
            .flat_map(|exec| &exec.resource_set_accesses)
        {
            if !accessed_resource_sets.insert(access.resource_set_idx) {
                continue;
            }

            match self.resource_sets.get(access.resource_set_idx) {
                ResourceSet::AccelerationStructure(resource_set) => {
                    member_acceleration_structures
                        .reserve(resource_set.physical_acceleration_structure_count());
                    for member in resource_set.unique_members() {
                        let acceleration_structure = member.acceleration_structure();
                        let physical_id =
                            PhysicalAccelerationStructureId::of(acceleration_structure);
                        let resource_addr = acceleration_structure as *const _ as usize;

                        if let Some(previous_addr) =
                            member_acceleration_structures.insert(physical_id, resource_addr)
                        {
                            assert!(
                                previous_addr == resource_addr,
                                "acceleration structure sets contain incompatible resource aliases"
                            );
                        }
                    }
                }
                ResourceSet::Image(resource_set) => {
                    member_images.reserve(resource_set.physical_image_count());
                    for member in resource_set.unique_members() {
                        let image = member.image();
                        let image_id = PhysicalImageId::of(image);
                        let image_addr = member.addr();

                        if let Some(previous_addr) = member_images.insert(image_id, image_addr) {
                            assert!(
                                previous_addr == image_addr,
                                "image sets contain incompatible image aliases"
                            );
                        }
                    }
                }
            }
        }

        if member_acceleration_structures.is_empty() && member_images.is_empty() {
            return;
        }

        for physical_id in &self.prepared_stream_acceleration_structure_accesses {
            assert!(
                !member_acceleration_structures.contains_key(physical_id),
                "acceleration structure set member cannot also be accessed directly"
            );
        }

        for physical_id in &self.prepared_stream_image_accesses {
            assert!(
                !member_images.contains_key(physical_id),
                "image set member cannot also be accessed directly"
            );
        }

        for (node_idx, _) in self
            .cmds
            .iter()
            .flat_map(|cmd| &cmd.execs)
            .flat_map(|exec| exec.accesses.iter())
        {
            if let Some(acceleration_structure) = self.resources[node_idx].as_accel_struct() {
                assert!(
                    !member_acceleration_structures
                        .contains_key(&PhysicalAccelerationStructureId::of(acceleration_structure)),
                    "acceleration structure set member cannot also be accessed directly"
                );
            }
            if let Some(image) = self.resources[node_idx].as_image() {
                assert!(
                    !member_images.contains_key(&PhysicalImageId::of(image)),
                    "image set member cannot also be accessed directly"
                );
            }
        }
    }

    /// Allocates and begins writing a new command.
    pub fn begin_cmd(&mut self) -> Command<'_> {
        Command::new(self)
    }

    /// Binds a Vulkan resource or persistent resource set to this graph.
    ///
    /// Individual resources are inserted into the graph's resource map. Persistent set members
    /// remain in a separate table and are represented by one aggregate graph-local handle.
    pub fn bind_resource<R>(&mut self, resource: R) -> R::Node
    where
        R: Resource,
    {
        resource.bind_graph(self)
    }

    pub(crate) fn bind_stream_arg_resource(&mut self, resource: AnyResource) -> NodeIndex {
        self.resources.bind(resource)
    }

    /// Copies an image, potentially performing format conversion.
    ///
    /// Records a [`vkCmdBlitImage`] operation covering the full extent of the source and
    /// destination images.
    ///
    /// [`vkCmdBlitImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdBlitImage.html
    pub fn blit_image(
        &mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        filter: vk::Filter,
    ) -> &mut Self {
        let src = src.into();
        let src_info = self.resources[src.index()].expect_image_info();

        let dst = dst.into();
        let dst_info = self.resources[dst.index()].expect_image_info();

        self.begin_cmd()
            .debug_name("blit image")
            .blit_image(
                src,
                dst,
                filter,
                [vk::ImageBlit {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: format_aspect_mask(src_info.format),
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offsets: [
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: src_info.width as _,
                            y: src_info.height as _,
                            z: src_info.depth as _,
                        },
                    ],
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: format_aspect_mask(dst_info.format),
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offsets: [
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: dst_info.width as _,
                            y: dst_info.height as _,
                            z: dst_info.depth as _,
                        },
                    ],
                }],
            )
            .end_cmd()
    }

    /// Copies regions of an image, potentially performing format conversion.
    ///
    /// Records a [`vkCmdBlitImage`] operation. The caller supplies the Vulkan blit regions and
    /// filter exactly as they will be passed to Vulkan.
    ///
    /// [`vkCmdBlitImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdBlitImage.html
    #[profiling::function]
    #[doc(hidden)]
    #[deprecated(note = "use Graph::begin_cmd().blit_image(...).end_cmd() for explicit regions")]
    pub fn blit_image_region(
        &mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        filter: vk::Filter,
        regions: impl AsRef<[vk::ImageBlit]> + 'static + Send,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("blit image")
            .blit_image(src, dst, filter, regions)
            .end_cmd()
    }

    /// Clears a color image.
    ///
    /// Records a [`vkCmdClearColorImage`] operation for the full image subresource range described
    /// by the image's [`ImageInfo`].
    ///
    /// [`vkCmdClearColorImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdClearColorImage.html
    #[profiling::function]
    pub fn clear_color_image(
        &mut self,
        image: impl Into<AnyImageNode>,
        color: impl Into<ClearColorValue>,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("clear color")
            .clear_color_image(image, color)
            .end_cmd()
    }

    /// Clears a depth/stencil image.
    ///
    /// Records a [`vkCmdClearDepthStencilImage`] operation for the full image subresource range
    /// described by the image's [`ImageInfo`].
    ///
    /// [`vkCmdClearDepthStencilImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdClearDepthStencilImage.html
    #[profiling::function]
    pub fn clear_depth_stencil_image(
        &mut self,
        image: impl Into<AnyImageNode>,
        depth: f32,
        stencil: u32,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("clear depth/stencil")
            .clear_depth_stencil_image(image, depth, stencil)
            .end_cmd()
    }

    /// Copies data between buffers.
    ///
    /// Records a [`vkCmdCopyBuffer`] operation covering the common size of the source and
    /// destination buffers.
    ///
    /// [`vkCmdCopyBuffer`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyBuffer.html
    pub fn copy_buffer(
        &mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyBufferNode>,
    ) -> &mut Self {
        let src = src.into();
        let dst = dst.into();
        let src_info = self.resources[src.index()].expect_buffer_info();
        let dst_info = self.resources[dst.index()].expect_buffer_info();

        self.begin_cmd()
            .debug_name("copy buffer")
            .copy_buffer(
                src,
                dst,
                [vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: src_info.size.min(dst_info.size),
                }],
            )
            .end_cmd()
    }

    /// Copies data between buffer regions.
    ///
    /// Records a [`vkCmdCopyBuffer`] operation. The caller supplies the Vulkan copy regions exactly
    /// as they will be passed to Vulkan.
    ///
    /// [`vkCmdCopyBuffer`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyBuffer.html
    #[profiling::function]
    #[doc(hidden)]
    #[deprecated(note = "use Graph::begin_cmd().copy_buffer(...).end_cmd() for explicit regions")]
    pub fn copy_buffer_region(
        &mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyBufferNode>,
        regions: impl AsRef<[vk::BufferCopy]> + 'static + Send,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("copy buffer")
            .copy_buffer(src, dst, regions)
            .end_cmd()
    }

    /// Copies data from a buffer into an image.
    ///
    /// Records a [`vkCmdCopyBufferToImage`] operation covering the full destination image.
    ///
    /// [`vkCmdCopyBufferToImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyBufferToImage.html
    pub fn copy_buffer_to_image(
        &mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyImageNode>,
    ) -> &mut Self {
        let dst = dst.into();
        let dst_info = self.resources[dst.index()].expect_image_info();

        self.begin_cmd()
            .debug_name("copy buffer to image")
            .copy_buffer_to_image(
                src,
                dst,
                [vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: dst_info.width,
                    buffer_image_height: dst_info.height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: format_aspect_mask(dst_info.format),
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: Default::default(),
                    image_extent: vk::Extent3D {
                        depth: dst_info.depth,
                        height: dst_info.height,
                        width: dst_info.width,
                    },
                }],
            )
            .end_cmd()
    }

    /// Copies data from a buffer into image regions.
    ///
    /// Records a [`vkCmdCopyBufferToImage`] operation. The caller supplies the Vulkan copy regions
    /// exactly as they will be passed to Vulkan.
    ///
    /// [`vkCmdCopyBufferToImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyBufferToImage.html
    #[profiling::function]
    #[doc(hidden)]
    #[deprecated(
        note = "use Graph::begin_cmd().copy_buffer_to_image(...).end_cmd() for explicit regions"
    )]
    pub fn copy_buffer_to_image_region(
        &mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyImageNode>,
        regions: impl AsRef<[vk::BufferImageCopy]> + 'static + Send,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("copy buffer to image")
            .copy_buffer_to_image(src, dst, regions)
            .end_cmd()
    }

    /// Copies all layers of a source image to a destination image.
    ///
    /// Records a [`vkCmdCopyImage`] operation covering the common extent of the source and
    /// destination images.
    ///
    /// [`vkCmdCopyImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyImage.html
    pub fn copy_image(
        &mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
    ) -> &mut Self {
        let src = src.into();
        let src_info = self.resources[src.index()].expect_image_info();

        let dst = dst.into();
        let dst_info = self.resources[dst.index()].expect_image_info();

        self.begin_cmd()
            .debug_name("copy image")
            .copy_image(
                src,
                dst,
                [vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: format_aspect_mask(src_info.format),
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: src_info.array_layer_count,
                    },
                    src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: format_aspect_mask(dst_info.format),
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: src_info.array_layer_count,
                    },
                    dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    extent: vk::Extent3D {
                        depth: src_info.depth.clamp(1, dst_info.depth),
                        height: src_info.height.clamp(1, dst_info.height),
                        width: src_info.width.min(dst_info.width),
                    },
                }],
            )
            .end_cmd()
    }

    /// Copies data between image regions.
    ///
    /// Records a [`vkCmdCopyImage`] operation. The caller supplies the Vulkan copy regions exactly
    /// as they will be passed to Vulkan.
    ///
    /// [`vkCmdCopyImage`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyImage.html
    #[profiling::function]
    #[doc(hidden)]
    #[deprecated(note = "use Graph::begin_cmd().copy_image(...).end_cmd() for explicit regions")]
    pub fn copy_image_region(
        &mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        regions: impl AsRef<[vk::ImageCopy]> + 'static + Send,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("copy image")
            .copy_image(src, dst, regions)
            .end_cmd()
    }

    /// Copies image data into a buffer.
    ///
    /// Records a [`vkCmdCopyImageToBuffer`] operation covering the full source image.
    ///
    /// [`vkCmdCopyImageToBuffer`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyImageToBuffer.html
    pub fn copy_image_to_buffer(
        &mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyBufferNode>,
    ) -> &mut Self {
        let src = src.into();
        let dst = dst.into();

        let src_info = self.resources[src.index()].expect_image_info();

        self.begin_cmd()
            .debug_name("copy image to buffer")
            .copy_image_to_buffer(
                src,
                dst,
                [vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: src_info.width,
                    buffer_image_height: src_info.height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: format_aspect_mask(src_info.format),
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: Default::default(),
                    image_extent: vk::Extent3D {
                        depth: src_info.depth,
                        height: src_info.height,
                        width: src_info.width,
                    },
                }],
            )
            .end_cmd()
    }

    /// Copies image region data into a buffer.
    ///
    /// Records a [`vkCmdCopyImageToBuffer`] operation. The caller supplies the Vulkan copy regions
    /// exactly as they will be passed to Vulkan.
    ///
    /// [`vkCmdCopyImageToBuffer`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdCopyImageToBuffer.html
    #[profiling::function]
    #[doc(hidden)]
    #[deprecated(
        note = "use Graph::begin_cmd().copy_image_to_buffer(...).end_cmd() for explicit regions"
    )]
    pub fn copy_image_to_buffer_region(
        &mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyBufferNode>,
        regions: impl AsRef<[vk::BufferImageCopy]> + 'static + Send,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("copy image to buffer")
            .copy_image_to_buffer(src, dst, regions)
            .end_cmd()
    }

    /// Fills a region of a buffer with a fixed value.
    ///
    /// Records a [`vkCmdFillBuffer`] operation.
    ///
    /// [`vkCmdFillBuffer`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdFillBuffer.html
    pub fn fill_buffer(
        &mut self,
        buffer: impl Into<AnyBufferNode>,
        region: Range<vk::DeviceSize>,
        data: u32,
    ) -> &mut Self {
        self.begin_cmd()
            .debug_name("fill buffer")
            .fill_buffer(buffer, region, data)
            .end_cmd()
    }

    /// Finalizes the graph and provides an object with functions for submitting the resulting
    /// commands.
    ///
    /// # Panics
    ///
    /// With the `checked` feature enabled, panics if a member of an accessed resource set is also
    /// accessed through an ordinary node or if accessed sets contain incompatible wrappers for the
    /// same native resource.
    #[profiling::function]
    pub fn finalize(mut self) -> Submission {
        fn finish_cmd(cmd: &mut CommandData) -> bool {
            // A command may end with declarations that never received a callback.
            if cmd.expect_last_exec().func.is_none() {
                cmd.execs.pop();
            }

            for exec in &mut cmd.execs {
                exec.accesses.freeze();
            }

            !cmd.execs.is_empty()
        }

        if let Some(timestamp_queries) = &mut self.timestamp_queries {
            thread_local! {
                static QUERY_REMAP: RefCell<Vec<usize>> = Default::default();
            }

            QUERY_REMAP.with_borrow_mut(|remap| {
                remap.clear();
                remap.reserve(self.cmds.len() + 1);
                let mut new_cmd_idx = 0;
                self.cmds.retain_mut(|cmd| {
                    remap.push(new_cmd_idx);
                    let keep = finish_cmd(cmd);
                    new_cmd_idx += usize::from(keep);
                    keep
                });
                remap.push(new_cmd_idx);
                for query in timestamp_queries.iter_mut().flatten() {
                    query.command_idx = remap[query.command_idx];
                }
            });
        } else {
            self.cmds.retain_mut(finish_cmd);
        }

        #[cfg(feature = "checked")]
        self.assert_resource_set_members_are_not_accessed_directly();

        if let Some(timestamp_queries) = &self.timestamp_queries {
            stat::sample_timestamp_queries_len(timestamp_queries.iter().flatten().count());
        }

        Submission::new(self)
    }

    /// Returns the index of the first command which accesses a given node.
    #[profiling::function]
    fn first_node_access_pass_index(&self, resource_node: impl Node) -> Option<usize> {
        self.assert_node_owner(&resource_node);

        let node_idx = resource_node.index();

        for (pass_idx, pass) in self.cmds.iter().enumerate() {
            for exec in pass.execs.iter() {
                if exec.accesses.contains(node_idx) {
                    return Some(pass_idx);
                }
            }
        }

        None
    }

    #[cfg(feature = "checked")]
    pub(crate) fn graph_id(&self) -> GraphId {
        self.graph_id
    }

    /// Converts this graph into a builder.
    pub fn into_builder(self) -> GraphBuilder {
        GraphBuilder { graph: self }
    }

    /// Returns a borrow of the Vulkan resource represented by `resource_node`.
    ///
    /// The exact return type depends on the node type:
    ///
    /// - Concrete nodes such as [`BufferNode`] and [`ImageNode`] return the exact stored handle
    ///   type, such as
    ///   `&Arc<Buffer>` or `&Arc<Image>`.
    /// - Erased nodes such as [`AnyBufferNode`] and [`AnyImageNode`] return a borrow of the
    ///   underlying resource,
    ///   such as `&Buffer` or `&Image`.
    /// - Persistent resource-set nodes return their corresponding [`AccelerationStructureSet`] or
    ///   [`ImageSet`].
    ///
    /// This distinction lets erased node enums unify owned, leased, and swapchain-backed resources
    /// behind a single resource view.
    ///
    /// Node ownership is validated here when the `checked` feature is enabled. With `checked`
    /// disabled, callers must ensure `resource_node` came from this graph.
    pub fn resource<N>(&self, resource_node: N) -> &N::Resource
    where
        N: ResourceNode,
    {
        #[cfg(feature = "checked")]
        resource_node.assert_owner(self.graph_id);

        resource_node.borrow(&self.resources, &self.resource_sets)
    }

    /// Records a [`vkCmdUpdateBuffer`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdUpdateBuffer.html)
    /// command.
    ///
    /// Vulkan requires `data` to be at most `65536` bytes.
    ///
    /// These constraints are validated by the Vulkan Validation Layer (VVL) when it is active.
    /// When the `checked` feature is enabled, `vk-graph` also validates the data size and bounds
    /// before recording the command.
    #[profiling::function]
    pub fn update_buffer(
        &mut self,
        buffer: impl Into<AnyBufferNode>,
        offset: vk::DeviceSize,
        data: impl AsRef<[u8]> + 'static + Send,
    ) -> &mut Self {
        debug_assert!(data.as_ref().len() <= 64 * 1024);

        let buffer = buffer.into();
        let data_end = offset + data.as_ref().len() as vk::DeviceSize;

        #[cfg(feature = "checked")]
        {
            assert!(
                data.as_ref().len() <= 64 * 1024,
                "data length ({}) exceeds vkCmdUpdateBuffer limit (65536)",
                data.as_ref().len()
            );

            let buffer_info = self.resources[buffer.index()].expect_buffer_info();

            assert!(
                data_end <= buffer_info.size,
                "data range end ({data_end}) exceeds buffer size ({})",
                buffer_info.size
            );
        }

        let data = Arc::<[u8]>::from(data.as_ref());

        self.begin_cmd()
            .debug_name("update buffer")
            .subresource_access(buffer, offset..data_end, AccessType::TransferWrite)
            .record_stream(move |cmd| {
                let buffer = cmd.resource(buffer);

                unsafe {
                    cmd.device
                        .cmd_update_buffer(cmd.handle, buffer.handle, offset, &data);
                }
            })
            .end_cmd()
    }

    /// Records a [`vkCmdWriteTimestamp`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdWriteTimestamp.html) query point.
    ///
    /// Timestamp results report durations from the start of submission command recording. They do
    /// not expose absolute device timestamps or constrain scheduling beyond existing command
    /// dependencies.
    ///
    /// Timestamp query points are only written when graph work is recorded and submitted. A graph
    /// or record selection that contains only timestamps and no commands completes without writing
    /// timestamp queries; those query durations remain `None`.
    ///
    /// For timestamps inside a command, use [`cmd::Command::write_timestamp`] or
    /// [`cmd::PipelineCommand::write_timestamp`].
    pub fn write_timestamp(&mut self) -> TimestampQuery {
        self.write_timestamp_at(self.cmds.len(), 0, TimestampQueryPlacement::BeforeExec)
    }

    pub(crate) fn write_timestamp_at(
        &mut self,
        command_idx: usize,
        exec_idx: usize,
        placement: TimestampQueryPlacement,
    ) -> TimestampQuery {
        let timestamp_queries = self.timestamp_queries.get_or_insert_with(|| {
            Vec::with_capacity(stat::thread_local_timestamp_queries_capacity_hint())
        });
        let query = TimestampQuery {
            index: timestamp_queries.len() as u32,
            #[cfg(feature = "checked")]
            graph_id: self.graph_id,
        };

        timestamp_queries.push(Some(TimestampQueryData {
            command_idx,
            exec_idx,
            placement,
            pool_query: None,
            query,
        }));

        query
    }
}

/// Builder for incrementally constructing a [`Graph`].
pub struct GraphBuilder {
    graph: Graph,
}

impl GraphBuilder {
    /// Creates an empty graph builder.
    pub fn new() -> Self {
        Self {
            graph: Graph::new(),
        }
    }

    /// Binds a Vulkan resource or persistent resource set to this graph.
    pub fn bind_resource<R>(&mut self, resource: R) -> R::Node
    where
        R: Resource,
    {
        self.graph.bind_resource(resource)
    }

    /// Copies an image, potentially performing format conversion.
    pub fn blit_image(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        filter: vk::Filter,
    ) -> Self {
        self.graph.blit_image(src, dst, filter);

        self
    }

    /// Builds the graph.
    pub fn build(self) -> Graph {
        self.graph
    }

    /// Clears a color image.
    pub fn clear_color_image(
        mut self,
        image: impl Into<AnyImageNode>,
        color: impl Into<ClearColorValue>,
    ) -> Self {
        self.graph.clear_color_image(image, color);

        self
    }

    /// Clears a depth/stencil image.
    pub fn clear_depth_stencil_image(
        mut self,
        image: impl Into<AnyImageNode>,
        depth: f32,
        stencil: u32,
    ) -> Self {
        self.graph.clear_depth_stencil_image(image, depth, stencil);

        self
    }

    /// Copies data between buffers.
    pub fn copy_buffer(
        mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyBufferNode>,
    ) -> Self {
        self.graph.copy_buffer(src, dst);

        self
    }

    /// Copies data from a buffer into an image.
    pub fn copy_buffer_to_image(
        mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyImageNode>,
    ) -> Self {
        self.graph.copy_buffer_to_image(src, dst);

        self
    }

    /// Copies all layers of a source image to a destination image.
    pub fn copy_image(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
    ) -> Self {
        self.graph.copy_image(src, dst);

        self
    }

    /// Copies image data into a buffer.
    pub fn copy_image_to_buffer(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyBufferNode>,
    ) -> Self {
        self.graph.copy_image_to_buffer(src, dst);

        self
    }

    /// Fills a region of a buffer with a fixed value.
    pub fn fill_buffer(
        mut self,
        buffer: impl Into<AnyBufferNode>,
        region: Range<vk::DeviceSize>,
        data: u32,
    ) -> Self {
        self.graph.fill_buffer(buffer, region, data);

        self
    }

    /// Records a [`vkCmdUpdateBuffer`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdUpdateBuffer.html) command.
    pub fn update_buffer(
        mut self,
        buffer: impl Into<AnyBufferNode>,
        offset: vk::DeviceSize,
        data: impl AsRef<[u8]> + 'static + Send,
    ) -> Self {
        self.graph.update_buffer(buffer, offset, data);

        self
    }
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "checked")]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct GraphId(u64);

#[cfg(feature = "checked")]
impl GraphId {
    fn next() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);

        Self(
            NEXT_ID
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("graph identity overflow"),
        )
    }
}

#[cfg(feature = "checked")]
impl Default for GraphId {
    fn default() -> Self {
        Self::next()
    }
}

/// Specifies the state of a color or combined depth and stencil attachment image during graphics
/// render pass framebuffer load operations.
///
/// Use this to specify the desired contents of any image before use in a pipeline command buffer.
#[derive(Clone, Copy, Debug)]
pub enum LoadOp<T> {
    /// Clears the attachment.
    ///
    /// `T` will be [ClearColorValue] for color images or [vk::ClearDepthStencilValue] for
    /// combined depth and stencil images.
    Clear(T),

    /// The attachment will become undefined and reads will produce garbage data.
    DontCare,

    /// The attachment will be preserved in memory.
    Load,
}

/// A Vulkan resource which has been bound to a [`Graph`].
///
/// See [`Graph::bind_resource`].
///
/// This trait is sealed and cannot be implemented outside of `vk-graph`.
#[allow(private_bounds)]
pub trait Node: private::NodeSealed {
    /// The Vulkan buffer, image, or acceleration structure type.
    type Resource;

    /// Synchronization state snapshot returned for this node's resource type.
    type SyncInfo;

    #[doc(hidden)]
    fn index(&self) -> usize;
}

mod private {
    use super::{AnyResource, Node, NodeIndex, ResourceNode, ResourceSetIndex, ResourceSetMap};

    #[cfg(feature = "checked")]
    use super::GraphId;

    /// Prevents external implementations of [`Node`] and provides crate-private node internals.
    pub(crate) trait NodeSealed: Sized {
        fn borrow(self, resources: &[AnyResource]) -> &<Self as Node>::Resource
        where
            Self: Node;

        fn borrow_at(self, resources: &[AnyResource], index: usize) -> &<Self as Node>::Resource
        where
            Self: Node,
        {
            debug_assert_eq!(self.index(), index);
            self.borrow(resources)
        }

        #[cfg(feature = "checked")]
        fn assert_owner(&self, _graph_id: GraphId) {}
    }

    #[derive(Clone, Copy)]
    pub(crate) enum ResourceNodeIndex {
        Resource(NodeIndex),
        ResourceSet(ResourceSetIndex),
    }

    pub(crate) trait ResourceNodeSealed: Sized {
        #[cfg(feature = "checked")]
        fn assert_owner(&self, graph_id: GraphId);

        fn borrow<'a>(
            self,
            resources: &'a [AnyResource],
            resource_sets: &'a ResourceSetMap,
        ) -> &'a <Self as ResourceNode>::Resource
        where
            Self: ResourceNode,
        {
            let index = self.resource_node_index();

            self.borrow_at(resources, resource_sets, index)
        }

        fn borrow_at<'a>(
            self,
            resources: &'a [AnyResource],
            resource_sets: &'a ResourceSetMap,
            index: ResourceNodeIndex,
        ) -> &'a <Self as ResourceNode>::Resource
        where
            Self: ResourceNode;

        fn resource_node_index(&self) -> ResourceNodeIndex;
    }

    impl<T> ResourceNodeSealed for T
    where
        T: Node,
    {
        #[cfg(feature = "checked")]
        fn assert_owner(&self, graph_id: GraphId) {
            <Self as NodeSealed>::assert_owner(self, graph_id);
        }

        fn borrow_at<'a>(
            self,
            resources: &'a [AnyResource],
            _resource_sets: &'a ResourceSetMap,
            index: ResourceNodeIndex,
        ) -> &'a <Self as ResourceNode>::Resource {
            let ResourceNodeIndex::Resource(index) = index else {
                unreachable!("resource node type mismatch")
            };

            <Self as NodeSealed>::borrow_at(self, resources, index)
        }

        fn resource_node_index(&self) -> ResourceNodeIndex {
            ResourceNodeIndex::Resource(self.index())
        }
    }

    /// Prevents external implementations of [`Resource`](super::Resource).
    pub(crate) trait ResourceSealed {}
}

/// A Vulkan resource or persistent resource set which may be bound to a [`Graph`].
///
/// See [`Graph::bind_resource`] and
/// [`Command::bind_resource`](crate::cmd::Command::bind_resource).
///
/// This trait is sealed and cannot be implemented outside of `vk-graph`.
#[allow(private_bounds)]
pub trait Resource: private::ResourceSealed {
    /// The graph-local handle type.
    type Node;

    #[doc(hidden)]
    fn bind_graph(self, _: &mut Graph) -> Self::Node;
}

impl private::ResourceSealed for &AccelerationStructureSet {}

impl Resource for &AccelerationStructureSet {
    type Node = AccelerationStructureSetNode;

    fn bind_graph(self, graph: &mut Graph) -> Self::Node {
        Self::Node::new(
            graph.resource_sets.bind_acceleration_structure(self),
            #[cfg(feature = "checked")]
            graph.graph_id,
        )
    }
}

impl private::ResourceSealed for &ImageSet {}

impl Resource for &ImageSet {
    type Node = ImageSetNode;

    fn bind_graph(self, graph: &mut Graph) -> Self::Node {
        Self::Node::new(
            graph.resource_sets.bind_image(self),
            #[cfg(feature = "checked")]
            graph.graph_id,
        )
    }
}

impl private::ResourceSealed for SwapchainImage {}

impl Resource for SwapchainImage {
    type Node = SwapchainImageNode;

    fn bind_graph(self, graph: &mut Graph) -> Self::Node {
        let node = Self::Node::new(
            graph.resources.len(),
            #[cfg(feature = "checked")]
            graph.graph_id,
        );

        //trace!("Node {}: {:?}", res.idx, &self);

        let resource = AnyResource::SwapchainImage(Box::new(self));
        graph.resources.bind(resource);

        node
    }
}

macro_rules! resource {
    ($name:ident) => {
        paste::paste! {
            impl private::ResourceSealed for $name {}
            impl private::ResourceSealed for Arc<$name> {}
            impl<'a> private::ResourceSealed for &'a Arc<$name> {}
            impl private::ResourceSealed for Lease<$name> {}
            impl private::ResourceSealed for Arc<Lease<$name>> {}
            impl<'a> private::ResourceSealed for &'a Arc<Lease<$name>> {}

            impl Resource for $name {
                type Node = [<$name Node>];

                fn bind_graph(self, graph: &mut Graph) -> Self::Node {
                    // Bind a new owned resource, such as Image or Buffer.

                    // We will return a new node
                    Arc::new(self).bind_graph(graph)
                }
            }

            impl Resource for Arc<$name> {
                type Node = [<$name Node>];

                fn bind_graph(self, graph: &mut Graph) -> Self::Node {
                    // Bind an existing shared resource, such as Arc<Image> or Arc<Buffer>.

                    // We will return an existing node, if possible
                    Self::Node::new(
                        graph.resources.bind_shared(self),
                        #[cfg(feature = "checked")]
                        graph.graph_id,
                    )
                }
            }

            impl<'a> Resource for &'a Arc<$name> {
                type Node = [<$name Node>];

                fn bind_graph(self, graph: &mut Graph) -> Self::Node {
                    // Bind a borrowed shared resource, such as &Arc<Image> or &Arc<Buffer>.

                    Arc::clone(self).bind_graph(graph)
                }
            }

            impl Resource for Lease<$name> {
                type Node = [<$name LeaseNode>];

                fn bind_graph(self, graph: &mut Graph) -> Self::Node {
                    // Bind a new pooled resource, such as Lease<Image> or Lease<Buffer>.

                    // We will return a new node
                    Arc::new(self).bind_graph(graph)
                }
            }

            impl Resource  for Arc<Lease<$name>> {
                type Node = [<$name LeaseNode>];

                fn bind_graph(self, graph: &mut Graph) -> Self::Node {
                    // Bind an existing shared pooled resource, such as Arc<Lease<Image>> or
                    // Arc<Lease<Buffer>>.

                    // We will return an existing node, if possible
                    Self::Node::new(
                        graph.resources.bind_shared(self),
                        #[cfg(feature = "checked")]
                        graph.graph_id,
                    )
                }
            }

            impl<'a> Resource for &'a Arc<Lease<$name>> {
                type Node = [<$name LeaseNode>];

                fn bind_graph(self, graph: &mut Graph) -> Self::Node {
                    // Bind a borrowed shared pooled resource, such as &Arc<Lease<Image>> or
                    // &Arc<Lease<Buffer>>.

                    Arc::clone(self).bind_graph(graph)
                }
            }
        }
    };
}

resource!(AccelerationStructure);
resource!(Buffer);
resource!(Image);
resource!(Micromap);

#[derive(Debug, Default)]
struct ResourceMap {
    addr_index: HashMap<usize, NodeIndex>,
    resources: Vec<AnyResource>,
}

impl ResourceMap {
    pub(crate) fn from_resources(resources: Vec<AnyResource>) -> Self {
        Self {
            addr_index: HashMap::new(),
            resources,
        }
    }

    fn bind(&mut self, resource: AnyResource) -> NodeIndex {
        let node_idx = self.resources.len();
        self.resources.push(resource);

        node_idx
    }

    fn bind_shared<T>(&mut self, resource: Arc<T>) -> NodeIndex
    where
        Arc<T>: Into<AnyResource>,
    {
        let addr = Arc::as_ptr(&resource) as usize;

        *self.addr_index.entry(addr).or_insert_with(|| {
            let node_idx = self.resources.len();
            self.resources.push(resource.into());

            node_idx
        })
    }
}

impl Deref for ResourceMap {
    type Target = [AnyResource];

    fn deref(&self) -> &Self::Target {
        &self.resources
    }
}

impl DerefMut for ResourceMap {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.resources
    }
}

/// A graph-local handle whose bound resource can be borrowed from a [`Graph`].
///
/// This includes Vulkan resource nodes and persistent resource-set nodes. The trait is
/// sealed and cannot be implemented outside of `vk-graph`.
#[allow(private_bounds)]
pub trait ResourceNode: private::ResourceNodeSealed {
    /// The resource returned by [`Graph::resource`].
    type Resource;
}

impl<T> ResourceNode for T
where
    T: Node,
{
    type Resource = <T as Node>::Resource;
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ResourceSetAccess {
    resource_set_idx: ResourceSetIndex,
    access_type: ResourceSetAccessType,
}

impl ResourceSetAccess {
    const fn acquisition_index(self, resource_set_count: usize) -> usize {
        self.access_type.acquisition_offset() * resource_set_count
            + self.resource_set_idx.as_usize()
    }
}

/// Specifies the state of a color or combined depth and stencil attachment image after graphics
/// render pass framebuffer store operations.
///
/// Use this to specify the desired contents of any image after use in a pipeline command buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StoreOp {
    /// The attachment will become undefined and reads will produce garbage data.
    DontCare,

    /// The attachment will be preserved in memory.
    Store,
}

/// Identifies a timestamp query written by [`Graph::write_timestamp`],
/// [`cmd::Command::write_timestamp`], or [`cmd::PipelineCommand::write_timestamp`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TimestampQuery {
    index: u32,

    #[cfg(feature = "checked")]
    graph_id: GraphId,
}

impl TimestampQuery {
    pub(crate) fn index(self) -> u32 {
        self.index
    }

    #[cfg(feature = "checked")]
    pub(crate) fn graph_id(self) -> GraphId {
        self.graph_id
    }
}

#[derive(Clone, Copy, Debug)]
struct TimestampQueryData {
    command_idx: usize,
    exec_idx: usize,
    placement: TimestampQueryPlacement,
    pool_query: Option<u32>,
    query: TimestampQuery,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum TimestampQueryPlacement {
    BeforeExec,
    AfterExec,
}

#[doc(hidden)]
pub mod stat {
    use std::cell::RefCell;

    const WINDOW_SIZE: usize = 3;

    thread_local! {
        static TIMESTAMP_QUERIES_CAPACITY: RefCell<([usize; WINDOW_SIZE], usize)> = const {
            RefCell::new(([16; WINDOW_SIZE], 0))
        };
    }

    pub(crate) fn sample_timestamp_queries_len(len: usize) {
        TIMESTAMP_QUERIES_CAPACITY.with_borrow_mut(|(capacities, index)| {
            capacities[*index] = len;
            *index += 1;
            *index %= WINDOW_SIZE;
        });
    }

    pub fn set_thread_local_timestamp_queries_capacity_hint(capacity: usize) {
        TIMESTAMP_QUERIES_CAPACITY.with_borrow_mut(|(capacities, _)| {
            for val in capacities.iter_mut() {
                *val = capacity;
            }
        });
    }

    pub(crate) fn thread_local_timestamp_queries_capacity_hint() -> usize {
        TIMESTAMP_QUERIES_CAPACITY
            .with_borrow(|(capacities, _)| capacities.iter().sum::<usize>() / WINDOW_SIZE)
    }
}

#[cfg(test)]
mod test {
    use {
        super::{
            AnyResource, CommandExecutionAbandoned, CommandExecutions, Graph, Node, ResourceMap,
        },
        crate::{
            driver::{
                DriverError,
                accel_struct::{AccelerationStructure, AccelerationStructureInfo},
                buffer::{Buffer, BufferInfo},
                image::{Image, ImageInfo},
                swapchain::SwapchainImage,
            },
            pool::{Pool, hash::HashPool},
            test_support::TestDevice,
        },
        ash::vk,
        std::sync::Arc,
    };

    #[test]
    fn freezing_stream_accesses_again_preserves_declarations_and_remapping() {
        use {
            super::ExecutionAccess,
            crate::{
                cmd::{SubresourceAccess, SubresourceRange},
                driver::sync::AccessType,
            },
        };

        let mut accesses = ExecutionAccess::default();
        for access in [AccessType::VertexBuffer, AccessType::IndirectBuffer] {
            accesses.push(
                3,
                SubresourceAccess {
                    access,
                    subresource: SubresourceRange::Buffer((0..64).into()),
                },
            );
        }
        for _ in 0..3 {
            accesses.freeze();
            assert!(accesses.contains(3));
            assert_eq!(accesses.iter().len(), 1);
            let (node, ranges) = accesses.iter().next().unwrap();
            assert_eq!(node, 3);
            assert_eq!(ranges.len(), 2);
            assert_eq!(ranges[0].access, AccessType::VertexBuffer);
            assert_eq!(ranges[1].access, AccessType::IndirectBuffer);
            assert!(
                matches!(ranges[0].subresource, SubresourceRange::Buffer(range)
                if range.start == 0 && range.end == 64)
            );
        }

        let mut rebound = accesses.clone();
        rebound.remap_nodes(&[0, 1, 2, 9]);
        rebound.freeze();
        assert!(accesses.contains(3));
        assert!(rebound.contains(9));
        assert!(!rebound.contains(3));
        assert_eq!(rebound.iter().next().unwrap().1.len(), 2);
    }

    #[test]
    fn freezing_mixed_access_counts_preserves_node_and_range_order() {
        use super::{
            ExecutionAccess, SubresourceAccess, cmd::SubresourceRange, driver::sync::AccessType,
        };

        let declarations = [(2, 1), (0, 0), (3, 8), (1, 2)];
        let mut accesses = ExecutionAccess::default();
        for (node, count) in declarations {
            accesses.extend(
                node,
                (0..count as u64).map(|start| SubresourceAccess {
                    access: AccessType::TransferRead,
                    subresource: SubresourceRange::Buffer((start..start + 1).into()),
                }),
            );
        }

        accesses.freeze();
        assert_eq!(accesses.iter().len(), declarations.len());
        for ((node, ranges), (expected_node, count)) in accesses.iter().zip(declarations) {
            assert_eq!(node, expected_node);
            assert!(accesses.contains(node));
            assert_eq!(ranges.len(), count);
            for (index, access) in ranges.iter().enumerate() {
                assert_eq!(access.access, AccessType::TransferRead);
                assert!(matches!(access.subresource, SubresourceRange::Buffer(range)
                    if range.start == index as u64 && range.end == index as u64 + 1));
            }
        }
    }

    #[test]
    fn command_execution_starts_pending() {
        let mut graph = Graph::new();
        let mut cmd = graph.begin_cmd();
        let execution = cmd.track_execution();

        assert_eq!(execution.has_executed(), Ok(false));
        assert_eq!(execution.has_submitted(), Ok(false));
    }

    #[test]
    fn command_execution_is_abandoned_when_graph_drops() {
        let execution = {
            let mut graph = Graph::new();
            let mut cmd = graph.begin_cmd();

            cmd.track_execution()
        };

        assert_eq!(execution.has_executed(), Err(CommandExecutionAbandoned));
        assert_eq!(execution.has_submitted(), Err(CommandExecutionAbandoned));
    }

    #[test]
    fn command_execution_submission_is_sticky_without_claiming_completion() {
        let mut executions = CommandExecutions::default();
        let execution = executions.track();
        executions.signal_submitted();
        assert_eq!(execution.has_submitted(), Ok(true));
        assert_eq!(execution.has_executed(), Ok(false));
        executions.signal_abandoned();
        assert_eq!(execution.has_submitted(), Ok(true));
        assert_eq!(execution.has_executed(), Err(CommandExecutionAbandoned));
    }

    #[test]
    fn command_execution_submission_then_completion() {
        let mut executions = CommandExecutions::default();
        let execution = executions.track();
        executions.signal_submitted();
        executions.signal_executed();
        executions.signal_abandoned();
        assert_eq!(execution.has_submitted(), Ok(true));
        assert_eq!(execution.has_executed(), Ok(true));
    }

    #[test]
    #[cfg(feature = "checked")]
    fn graph_identity_is_stable_and_unique() {
        let graph = Graph::new();
        assert_eq!(graph.graph_id(), graph.graph_id());
        assert_ne!(graph.graph_id(), Graph::new().graph_id());
    }

    #[test]
    fn command_executions_track_multiple_handles() {
        let mut executions = CommandExecutions::default();
        let first = executions.track();
        let second = executions.track();

        executions.signal_executed();

        assert_eq!(first.has_executed(), Ok(true));
        assert_eq!(second.has_executed(), Ok(true));
    }

    #[test]
    fn command_executions_extend_preserves_both_sides() {
        let mut lhs = CommandExecutions::default();
        let first = lhs.track();
        let mut rhs = CommandExecutions::default();
        let second = rhs.track();

        lhs.extend(rhs);
        lhs.signal_executed();

        assert_eq!(first.has_executed(), Ok(true));
        assert_eq!(second.has_executed(), Ok(true));
    }

    #[test]
    fn command_execution_stays_executed_after_tracker_drops() {
        let execution = {
            let mut executions = CommandExecutions::default();
            let execution = executions.track();

            executions.signal_executed();

            execution
        };

        assert_eq!(execution.has_executed(), Ok(true));
    }

    #[test]
    fn command_execution_abandoned_converts_to_driver_error() {
        let error = DriverError::from(CommandExecutionAbandoned);

        assert!(matches!(error, DriverError::InvalidData));
    }

    #[test]
    fn wide_accesses_keep_slots_across_promotion_and_aliased_stream_remaps() {
        use super::{
            ExecutionAccess, SubresourceAccess, cmd::SubresourceRange, driver::sync::AccessType,
        };

        let mut accesses = ExecutionAccess::default();
        let order = [12, 1, 9, 3, 5, 7, 4, 2, 11, 6];
        for node in order.into_iter().chain([12, 11]) {
            accesses.push(
                node,
                SubresourceAccess {
                    access: AccessType::TransferRead,
                    subresource: SubresourceRange::Buffer((0..node as u64).into()),
                },
            );
        }
        accesses.get_mut(&12).unwrap()[1].access = AccessType::TransferWrite;
        accesses.freeze();

        let mut rebound = accesses.clone();
        let map = (0..=12).map(|node| 20 + node % 3).collect::<Vec<_>>();
        rebound.remap_nodes(&map);
        rebound.freeze();
        assert_eq!(accesses.nodes(), order);
        assert!(rebound.contains(20) && rebound.contains(21) && rebound.contains(22));
        assert!(!rebound.contains(12));
        assert_eq!(rebound.iter().len(), order.len());
        for ((node, ranges), original) in rebound.iter().zip(order) {
            assert_eq!(node, map[original]);
            assert_eq!(
                ranges.len(),
                if matches!(original, 11 | 12) { 2 } else { 1 }
            );
            assert!(
                matches!(ranges[0].subresource, SubresourceRange::Buffer(r) if r.end == original as u64)
            );
        }
        assert_eq!(
            rebound.iter().next().unwrap().1[1].access,
            AccessType::TransferWrite
        );
    }

    mod integration {
        use super::*;

        mod resource_map {
            use super::*;

            #[test]
            #[ignore = "requires Vulkan device"]
            fn bind_assigns_a_new_node_index_every_time() -> Result<(), DriverError> {
                let device = TestDevice::new()?;
                let buffer = Arc::new(Buffer::create(
                    &device,
                    BufferInfo::device_mem(4, vk::BufferUsageFlags::STORAGE_BUFFER),
                )?);
                let image = Arc::new(Image::create(
                    &device,
                    ImageInfo::image_2d(
                        1,
                        1,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::ImageUsageFlags::SAMPLED,
                    ),
                )?);
                let mut resources = ResourceMap::default();

                assert_eq!(resources.bind(AnyResource::from(buffer)), 0);
                assert_eq!(resources.bind(AnyResource::from(image)), 1);
                assert_eq!(resources.len(), 2);

                Ok(())
            }

            #[test]
            #[ignore = "requires Vulkan device"]
            fn bind_shared_reuses_the_existing_node_index_for_the_same_address()
            -> Result<(), DriverError> {
                let device = TestDevice::new()?;
                let buffer = Arc::new(Buffer::create(
                    &device,
                    BufferInfo::device_mem(4, vk::BufferUsageFlags::STORAGE_BUFFER),
                )?);
                let mut resources = ResourceMap::default();

                assert_eq!(resources.bind_shared(Arc::clone(&buffer)), 0);
                assert_eq!(resources.bind_shared(buffer), 0);
                assert_eq!(resources.len(), 1);

                Ok(())
            }

            #[test]
            #[ignore = "requires Vulkan device"]
            fn bind_shared_creates_distinct_node_indices_for_different_addresses()
            -> Result<(), DriverError> {
                let device = TestDevice::new()?;
                let buffer = Arc::new(Buffer::create(
                    &device,
                    BufferInfo::device_mem(4, vk::BufferUsageFlags::STORAGE_BUFFER),
                )?);
                let image = Arc::new(Image::create(
                    &device,
                    ImageInfo::image_2d(
                        1,
                        1,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::ImageUsageFlags::SAMPLED,
                    ),
                )?);
                let mut resources = ResourceMap::default();

                assert_eq!(resources.bind_shared(buffer), 0);
                assert_eq!(resources.bind_shared(image), 1);
                assert_eq!(resources.len(), 2);

                Ok(())
            }

            #[test]
            #[ignore = "requires Vulkan device"]
            fn graph_bind_fuzzes_all_resource_paths() -> Result<(), DriverError> {
                #[derive(Clone, Copy)]
                enum ResourceKind {
                    OwnedBuffer,
                    SharedBuffer,
                    OwnedBufferLease,
                    SharedBufferLease,
                    OwnedImage,
                    SharedImage,
                    OwnedImageLease,
                    SharedImageLease,
                    SwapchainImage,
                    OwnedAccelerationStructure,
                    SharedAccelerationStructure,
                    OwnedAccelerationStructureLease,
                    SharedAccelerationStructureLease,
                }

                struct SharedNodes<T> {
                    values: Vec<(Arc<T>, usize)>,
                }

                impl<T> Default for SharedNodes<T> {
                    fn default() -> Self {
                        Self { values: Vec::new() }
                    }
                }

                impl<T> SharedNodes<T> {
                    fn get(&self, idx: usize) -> Option<(Arc<T>, usize)> {
                        self.values
                            .get(idx)
                            .map(|(resource, node_idx)| (Arc::clone(resource), *node_idx))
                    }

                    fn push(&mut self, resource: Arc<T>, node_idx: usize) {
                        self.values.push((resource, node_idx));
                    }

                    fn len(&self) -> usize {
                        self.values.len()
                    }
                }

                fn next_rand(state: &mut u64) -> u64 {
                    *state ^= *state << 13;
                    *state ^= *state >> 7;
                    *state ^= *state << 17;
                    *state
                }

                let device = TestDevice::new()?;
                let mut pool = HashPool::new(&device);
                let mut graph = Graph::new();

                let mut rand_state = 0x5eed_u64;
                let mut shared_buffers = SharedNodes::<Buffer>::default();
                let mut shared_buffer_leases = SharedNodes::<crate::pool::Lease<Buffer>>::default();
                let mut shared_images = SharedNodes::<Image>::default();
                let mut shared_image_leases = SharedNodes::<crate::pool::Lease<Image>>::default();
                let mut shared_accels = SharedNodes::<AccelerationStructure>::default();
                let mut shared_accel_leases =
                    SharedNodes::<crate::pool::Lease<AccelerationStructure>>::default();
                let accel_supported = device.physical.vk_khr_acceleration_structure.is_some();

                let mut resource_kinds = vec![
                    ResourceKind::OwnedBuffer,
                    ResourceKind::SharedBuffer,
                    ResourceKind::OwnedBufferLease,
                    ResourceKind::SharedBufferLease,
                    ResourceKind::OwnedImage,
                    ResourceKind::SharedImage,
                    ResourceKind::OwnedImageLease,
                    ResourceKind::SharedImageLease,
                    ResourceKind::SwapchainImage,
                ];

                if accel_supported {
                    resource_kinds.push(ResourceKind::OwnedAccelerationStructure);
                    resource_kinds.push(ResourceKind::SharedAccelerationStructure);
                    resource_kinds.push(ResourceKind::OwnedAccelerationStructureLease);
                    resource_kinds.push(ResourceKind::SharedAccelerationStructureLease);
                }

                for step in 0..64 {
                    let kind = resource_kinds
                        [(next_rand(&mut rand_state) as usize) % resource_kinds.len()];
                    let expect_new = match kind {
                        ResourceKind::OwnedBuffer
                        | ResourceKind::OwnedBufferLease
                        | ResourceKind::OwnedImage
                        | ResourceKind::OwnedImageLease
                        | ResourceKind::SwapchainImage
                        | ResourceKind::OwnedAccelerationStructure
                        | ResourceKind::OwnedAccelerationStructureLease => true,
                        ResourceKind::SharedBuffer => {
                            shared_buffers.len() == 0 || next_rand(&mut rand_state) & 1 == 0
                        }
                        ResourceKind::SharedBufferLease => {
                            shared_buffer_leases.len() == 0 || next_rand(&mut rand_state) & 1 == 0
                        }
                        ResourceKind::SharedImage => {
                            shared_images.len() == 0 || next_rand(&mut rand_state) & 1 == 0
                        }
                        ResourceKind::SharedImageLease => {
                            shared_image_leases.len() == 0 || next_rand(&mut rand_state) & 1 == 0
                        }
                        ResourceKind::SharedAccelerationStructure => {
                            shared_accels.len() == 0 || next_rand(&mut rand_state) & 1 == 0
                        }
                        ResourceKind::SharedAccelerationStructureLease => {
                            shared_accel_leases.len() == 0 || next_rand(&mut rand_state) & 1 == 0
                        }
                    };

                    let expected_node_idx = graph.resources.len();

                    let node_idx = match kind {
                        ResourceKind::OwnedBuffer => graph
                            .bind_resource(Buffer::create(
                                &device,
                                BufferInfo::device_mem(
                                    16 + step,
                                    vk::BufferUsageFlags::STORAGE_BUFFER,
                                ),
                            )?)
                            .index(),
                        ResourceKind::SharedBuffer if expect_new => {
                            let resource = Arc::new(Buffer::create(
                                &device,
                                BufferInfo::device_mem(
                                    16 + step,
                                    vk::BufferUsageFlags::STORAGE_BUFFER,
                                ),
                            )?);
                            let node_idx = graph.bind_resource(Arc::clone(&resource)).index();
                            shared_buffers.push(resource, node_idx);
                            node_idx
                        }
                        ResourceKind::SharedBuffer => {
                            let reuse_idx =
                                (next_rand(&mut rand_state) as usize) % shared_buffers.len();
                            let (resource, node_idx) = shared_buffers.get(reuse_idx).unwrap();
                            assert_eq!(graph.bind_resource(resource).index(), node_idx);
                            node_idx
                        }
                        ResourceKind::OwnedBufferLease => graph
                            .bind_resource(pool.resource(BufferInfo::device_mem(
                                32 + step,
                                vk::BufferUsageFlags::STORAGE_BUFFER,
                            ))?)
                            .index(),
                        ResourceKind::SharedBufferLease if expect_new => {
                            let resource = Arc::new(pool.resource(BufferInfo::device_mem(
                                32 + step,
                                vk::BufferUsageFlags::STORAGE_BUFFER,
                            ))?);
                            let node_idx = graph.bind_resource(Arc::clone(&resource)).index();
                            shared_buffer_leases.push(resource, node_idx);
                            node_idx
                        }
                        ResourceKind::SharedBufferLease => {
                            let reuse_idx =
                                (next_rand(&mut rand_state) as usize) % shared_buffer_leases.len();
                            let (resource, node_idx) = shared_buffer_leases.get(reuse_idx).unwrap();
                            assert_eq!(graph.bind_resource(resource).index(), node_idx);
                            node_idx
                        }
                        ResourceKind::OwnedImage => graph
                            .bind_resource(Image::create(
                                &device,
                                ImageInfo::image_2d(
                                    1,
                                    1,
                                    vk::Format::R8G8B8A8_UNORM,
                                    vk::ImageUsageFlags::SAMPLED,
                                ),
                            )?)
                            .index(),
                        ResourceKind::SharedImage if expect_new => {
                            let resource = Arc::new(Image::create(
                                &device,
                                ImageInfo::image_2d(
                                    1,
                                    1,
                                    vk::Format::R8G8B8A8_UNORM,
                                    vk::ImageUsageFlags::SAMPLED,
                                ),
                            )?);
                            let node_idx = graph.bind_resource(Arc::clone(&resource)).index();
                            shared_images.push(resource, node_idx);
                            node_idx
                        }
                        ResourceKind::SharedImage => {
                            let reuse_idx =
                                (next_rand(&mut rand_state) as usize) % shared_images.len();
                            let (resource, node_idx) = shared_images.get(reuse_idx).unwrap();
                            assert_eq!(graph.bind_resource(resource).index(), node_idx);
                            node_idx
                        }
                        ResourceKind::OwnedImageLease => graph
                            .bind_resource(pool.resource(ImageInfo::image_2d(
                                1,
                                1,
                                vk::Format::R8G8B8A8_UNORM,
                                vk::ImageUsageFlags::SAMPLED,
                            ))?)
                            .index(),
                        ResourceKind::SharedImageLease if expect_new => {
                            let resource = Arc::new(pool.resource(ImageInfo::image_2d(
                                1,
                                1,
                                vk::Format::R8G8B8A8_UNORM,
                                vk::ImageUsageFlags::SAMPLED,
                            ))?);
                            let node_idx = graph.bind_resource(Arc::clone(&resource)).index();
                            shared_image_leases.push(resource, node_idx);
                            node_idx
                        }
                        ResourceKind::SharedImageLease => {
                            let reuse_idx =
                                (next_rand(&mut rand_state) as usize) % shared_image_leases.len();
                            let (resource, node_idx) = shared_image_leases.get(reuse_idx).unwrap();
                            assert_eq!(graph.bind_resource(resource).index(), node_idx);
                            node_idx
                        }
                        ResourceKind::SwapchainImage => graph
                            .bind_resource(SwapchainImage::from_raw(
                                &device,
                                vk::Image::null(),
                                ImageInfo::image_2d(
                                    1,
                                    1,
                                    vk::Format::R8G8B8A8_UNORM,
                                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                                ),
                                step as u32,
                            ))
                            .index(),
                        ResourceKind::OwnedAccelerationStructure => graph
                            .bind_resource(AccelerationStructure::create(
                                &device,
                                AccelerationStructureInfo::blas(256 + step),
                            )?)
                            .index(),
                        ResourceKind::SharedAccelerationStructure if expect_new => {
                            let resource = Arc::new(AccelerationStructure::create(
                                &device,
                                AccelerationStructureInfo::blas(256 + step),
                            )?);
                            let node_idx = graph.bind_resource(Arc::clone(&resource)).index();
                            shared_accels.push(resource, node_idx);
                            node_idx
                        }
                        ResourceKind::SharedAccelerationStructure => {
                            let reuse_idx =
                                (next_rand(&mut rand_state) as usize) % shared_accels.len();
                            let (resource, node_idx) = shared_accels.get(reuse_idx).unwrap();
                            assert_eq!(graph.bind_resource(resource).index(), node_idx);
                            node_idx
                        }
                        ResourceKind::OwnedAccelerationStructureLease => graph
                            .bind_resource(
                                pool.resource(AccelerationStructureInfo::blas(512 + step))?,
                            )
                            .index(),
                        ResourceKind::SharedAccelerationStructureLease if expect_new => {
                            let resource = Arc::new(
                                pool.resource(AccelerationStructureInfo::blas(512 + step))?,
                            );
                            let node_idx = graph.bind_resource(Arc::clone(&resource)).index();
                            shared_accel_leases.push(resource, node_idx);
                            node_idx
                        }
                        ResourceKind::SharedAccelerationStructureLease => {
                            let reuse_idx =
                                (next_rand(&mut rand_state) as usize) % shared_accel_leases.len();
                            let (resource, node_idx) = shared_accel_leases.get(reuse_idx).unwrap();
                            assert_eq!(graph.bind_resource(resource).index(), node_idx);
                            node_idx
                        }
                    };

                    if expect_new {
                        assert_eq!(node_idx, expected_node_idx);
                        assert_eq!(graph.resources.len(), expected_node_idx + 1);
                    } else {
                        assert!(node_idx < expected_node_idx);
                        assert_eq!(graph.resources.len(), expected_node_idx);
                    }
                }

                Ok(())
            }
        }
    }
}
