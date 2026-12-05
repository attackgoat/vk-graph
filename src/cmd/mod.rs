//! Strongly-typed [`Graph`] commands.
//!
//! ## Lifecycle
//!
//! Commands follow a builder-style chain:
//!
//! 1. [`Graph::begin_cmd`] opens a [`Command`].
//! 2. Declare resource accesses with [`Command::resource_access`] or bind a shader pipeline
//!    with [`Command::bind_pipeline`], returning a [`PipelineCommand`].
//! 3. With a pipeline, declare shader bindings with [`PipelineCommand::shader_resource_access`].
//! 4. Record work with [`record_cmd`](Command::record_cmd) — available on both
//!    [`Command`] and [`PipelineCommand`].
//! 5. The command auto-closes when dropped or when [`Graph::finalize`] is called.
//!
//! A single command can call `record_cmd` multiple times — each call creates a separate
//! "execution" within that command. Executions within a command stay in the specified
//! order, but the graph system may re-order entire commands or merge them during
//! submission for optimal scheduling.

mod cmd_ref;
mod compute;
mod graphics;
mod pipeline;
mod ray_tracing;

pub use {
    self::{
        cmd_ref::{
            AccelerationStructureBuildGeometryInfo, CommandRef, CopyMicromapInfo,
            DeserializeMicromapInfo, MicromapBuildInfo, MicromapCopyMode, MicromapQueryType,
            SerializeMicromapInfo, WriteMicromapsPropertiesInfo,
        },
        compute::ComputeCommandRef,
        graphics::{ClearColorValue, GraphicsCommandRef},
        pipeline::{Pipeline, PipelineCommand},
        ray_tracing::RayTracingCommandRef,
    },
    super::{LoadOp, StoreOp},
};

use {
    super::{
        AccelerationStructureLeaseNode, AccelerationStructureNode, AccelerationStructureSetNode,
        AnyAccelerationStructureNode, AnyBufferNode, AnyImageNode, AnyMicromapNode, AnyResource,
        BufferLeaseNode, BufferNode, CommandData, CommandExecution, CommandFunction, Execution,
        Graph, ImageLeaseNode, ImageNode, ImageSetNode, MicromapLeaseNode, MicromapNode, Node,
        Resource, ResourceNode, ResourceSetAccess, SwapchainImageNode, TimestampQuery,
        TimestampQueryPlacement,
    },
    crate::{
        NodeIndex,
        driver::{
            buffer::BufferSubresourceRange, format_texel_block_extent, format_texel_block_size,
            image::ImageViewInfo, image_subresource_range_from_layers, sync::AccessType,
        },
        resource::{
            AccelerationStructureAccessType, ImageAccessType, ResourceSetAccessType,
            ResourceSetIndex,
        },
        stream::{AccelerationStructureArg, BufferArg, ImageArg, MicromapArg},
    },
    ash::vk,
    std::{ops::Range, sync::Arc},
};

/// Alias for the index of a framebuffer attachment.
pub(crate) type AttachmentIndex = u32;

/// Alias for the binding index of a shader descriptor.
pub(crate) type BindingIndex = u32;

/// Alias for the binding offset of a shader descriptor array element.
pub(crate) type BindingOffset = u32;

/// Alias for the descriptor set index of a shader descriptor.
pub(crate) type DescriptorSetIndex = u32;

/// A general-purpose Vulkan command which may contain acceleration structure operations, transfers,
/// or shader pipelines.
///
/// There are four main uses of a [`Command`]:
///
/// 1. Bind resources ([`Self::bind_resource`])
/// 1. Declare resource accesses ([`Self::resource_access`])
/// 1. Record general-purpose command buffers or acceleration structure operations
///    ([`Self::record_cmd`])
/// 1. Bind shader pipelines ([`Self::bind_pipeline`])
///
/// When bound, a shader pipeline consumes the `Command` and returns a [`PipelineCommand`] which
/// provides command recording functions specific to each pipeline type.
pub struct Command<'a> {
    pub(super) cmd_idx: usize,
    pub(super) exec_idx: usize,
    pub(super) graph: &'a mut Graph,
}

/// Builder for incrementally constructing a [`Command`].
pub struct CommandBuilder<'a> {
    cmd: Command<'a>,
}

impl<'a> CommandBuilder<'a> {
    /// Begins a new command in `graph`.
    pub fn new(graph: &'a mut Graph) -> Self {
        Self {
            cmd: graph.begin_cmd(),
        }
    }

    /// Builds the command without pushing it to the graph.
    pub fn build(self) -> Command<'a> {
        self.cmd
    }

    /// Pushes the command onto its graph and returns the graph.
    pub fn push_cmd(self) -> &'a mut Graph {
        self.cmd.end_cmd()
    }

    /// Blits image regions.
    #[allow(deprecated)]
    pub fn blit_image(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        filter: vk::Filter,
        regions: impl AsRef<[vk::ImageBlit]> + 'static + Send,
    ) -> Self {
        self.cmd = self.cmd.blit_image(src, dst, filter, regions);
        self
    }

    /// Clears a color image.
    #[allow(deprecated)]
    pub fn clear_color_image(
        mut self,
        image: impl Into<AnyImageNode>,
        color: impl Into<ClearColorValue>,
    ) -> Self {
        self.cmd = self.cmd.clear_color_image(image, color);
        self
    }

    /// Clears a depth/stencil image.
    #[allow(deprecated)]
    pub fn clear_depth_stencil_image(
        mut self,
        image: impl Into<AnyImageNode>,
        depth: f32,
        stencil: u32,
    ) -> Self {
        self.cmd = self.cmd.clear_depth_stencil_image(image, depth, stencil);
        self
    }

    /// Copies data between buffer regions.
    #[allow(deprecated)]
    pub fn copy_buffer(
        mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyBufferNode>,
        regions: impl AsRef<[vk::BufferCopy]> + 'static + Send,
    ) -> Self {
        self.cmd = self.cmd.copy_buffer(src, dst, regions);
        self
    }

    /// Copies data from a buffer into image regions.
    #[allow(deprecated)]
    pub fn copy_buffer_to_image(
        mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyImageNode>,
        regions: impl AsRef<[vk::BufferImageCopy]> + 'static + Send,
    ) -> Self {
        self.cmd = self.cmd.copy_buffer_to_image(src, dst, regions);
        self
    }

    /// Copies data between image regions.
    #[allow(deprecated)]
    pub fn copy_image(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        regions: impl AsRef<[vk::ImageCopy]> + 'static + Send,
    ) -> Self {
        self.cmd = self.cmd.copy_image(src, dst, regions);
        self
    }

    /// Copies image region data into a buffer.
    #[allow(deprecated)]
    pub fn copy_image_to_buffer(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyBufferNode>,
        regions: impl AsRef<[vk::BufferImageCopy]> + 'static + Send,
    ) -> Self {
        self.cmd = self.cmd.copy_image_to_buffer(src, dst, regions);
        self
    }

    /// Fills a region of a buffer with a fixed value.
    #[allow(deprecated)]
    pub fn fill_buffer(
        mut self,
        buffer: impl Into<AnyBufferNode>,
        region: Range<vk::DeviceSize>,
        data: u32,
    ) -> Self {
        self.cmd = self.cmd.fill_buffer(buffer, region, data);
        self
    }

    /// Records a [`vkCmdUpdateBuffer`](https://registry.khronos.org/vulkan/specs/latest/man/html/vkCmdUpdateBuffer.html) command.
    pub fn update_buffer(
        mut self,
        buffer: impl Into<AnyBufferNode>,
        offset: vk::DeviceSize,
        data: impl AsRef<[u8]> + 'static + Send,
    ) -> Self {
        self.cmd = self.cmd.update_buffer(buffer, offset, data);
        self
    }
}

#[allow(private_bounds)]
impl<'a> Command<'a> {
    pub(super) fn new(graph: &'a mut Graph) -> Self {
        let cmd_idx = graph.cmds.len();
        graph.cmds.push(CommandData {
            execs: vec![Default::default()], // We start off with a default execution!
            #[cfg(debug_assertions)]
            name: None,
            stream_scope_id: None,
            tracking: Default::default(),
        });

        Self {
            cmd_idx,
            exec_idx: 0,
            graph,
        }
    }

    /// Begins a command builder in `graph`.
    pub fn builder(graph: &'a mut Graph) -> CommandBuilder<'a> {
        CommandBuilder::new(graph)
    }

    /// Converts this command into a builder.
    pub fn into_builder(self) -> CommandBuilder<'a> {
        CommandBuilder { cmd: self }
    }

    /// Returns a handle that tracks whether this graph command has completed device execution.
    ///
    /// This may be called multiple times. Each returned handle independently observes the same
    /// command execution.
    pub fn track_execution(&mut self) -> CommandExecution {
        self.cmd_mut().tracking.track()
    }

    /// Records a timestamp query point at the current position in this command.
    ///
    /// A timestamp written before any command work is recorded at the start of this command. After
    /// command work is recorded, timestamps are recorded after the most recently added execution.
    ///
    /// See [`Graph::write_timestamp`] for graph-boundary timestamps.
    pub fn write_timestamp(&mut self) -> TimestampQuery {
        let (exec_idx, placement) = if self.exec_idx == 0 {
            (0, TimestampQueryPlacement::BeforeExec)
        } else {
            (self.exec_idx - 1, TimestampQueryPlacement::AfterExec)
        };

        self.graph
            .write_timestamp_at(self.cmd_idx, exec_idx, placement)
    }

    fn cmd(&self) -> &CommandData {
        &self.graph.cmds[self.cmd_idx]
    }

    fn cmd_mut(&mut self) -> &mut CommandData {
        &mut self.graph.cmds[self.cmd_idx]
    }

    /// Binds a Vulkan resource or persistent resource set to the graph associated with this
    /// command.
    ///
    /// Bound nodes may be used in commands for pipeline and shader operations.
    pub fn bind_resource<R>(&mut self, resource: R) -> R::Node
    where
        R: Resource,
    {
        self.graph.bind_resource(resource)
    }

    /// Binds a shader pipeline to the current command, allowing for strongly typed access to the
    /// related functions.
    ///
    /// | `P` | `P::Command` |
    /// | --- | --- |
    /// | [`ComputePipeline`](crate::driver::compute::ComputePipeline) | [`PipelineCommand<'_, ComputePipeline>`] |
    /// | [`GraphicsPipeline`](crate::driver::graphics::GraphicsPipeline) | [`PipelineCommand<'_, GraphicsPipeline>`] |
    /// | [`RayTracingPipeline`](crate::driver::ray_tracing::RayTracingPipeline) | [`PipelineCommand<'_, RayTracingPipeline>`] |
    pub fn bind_pipeline<P>(self, pipeline: P) -> P::Command
    where
        P: Pipeline<'a>,
    {
        pipeline.bind_cmd(self)
    }

    /// Sets a debugging name, but only in debug builds.
    pub fn debug_name(mut self, name: impl Into<String>) -> Self {
        self.set_debug_name(name);
        self
    }

    /// Finalize the recording of this command and return to the `Graph` where you may record
    /// additional commands.
    pub fn end_cmd(self) -> &'a mut Graph {
        // If nothing was done in this command we can just ignore it.
        if self.exec_idx == 0 {
            self.graph.cmds.pop();
        }

        self.graph
    }

    fn push_exec(&mut self, func: impl FnOnce(CommandRef) + Send + 'static) {
        let cmd = self.cmd_mut();
        let exec = {
            let last_exec = cmd.expect_last_exec_mut();
            last_exec.func = Some(CommandFunction::Once(Box::new(func)));

            Execution {
                descriptor_sets: last_exec.descriptor_sets.clone(),
                pipeline: last_exec.pipeline.clone(),
                ..Default::default()
            }
        };

        cmd.execs.push(exec);
        self.exec_idx += 1;
    }

    pub(crate) fn push_resource_set_access(
        &mut self,
        resource_set_idx: ResourceSetIndex,
        access_type: ResourceSetAccessType,
    ) {
        self.cmd_mut()
            .expect_last_exec_mut()
            .push_resource_set_access(ResourceSetAccess {
                resource_set_idx,
                access_type,
            });
    }

    pub(crate) fn push_reusable_exec(
        &mut self,
        func: impl for<'r> Fn(CommandRef<'r>) + Send + Sync + 'static,
    ) {
        let cmd = self.cmd_mut();
        let exec = {
            let last_exec = cmd.expect_last_exec_mut();
            last_exec.func = Some(CommandFunction::Reusable(Arc::new(func)));

            Execution {
                descriptor_sets: last_exec.descriptor_sets.clone(),
                pipeline: last_exec.pipeline.clone(),
                ..Default::default()
            }
        };

        cmd.execs.push(exec);
        self.exec_idx += 1;
    }

    fn push_subresource_access(
        &mut self,
        resource_node: impl Node,
        subresource: SubresourceRange,
        access: AccessType,
    ) {
        self.graph.assert_node_owner(&resource_node);

        let node_idx = resource_node.index();

        self.push_subresource_access_index(node_idx, subresource, access);
    }

    pub(crate) fn push_subresource_access_index(
        &mut self,
        node_idx: NodeIndex,
        subresource: SubresourceRange,
        access: AccessType,
    ) {
        debug_assert!(self.graph.resources.get(node_idx).is_some());

        self.cmd_mut().expect_last_exec_mut().accesses.push(
            node_idx,
            SubresourceAccess {
                access,
                subresource,
            },
        );
    }

    pub(crate) fn extend_subresource_accesses_index(
        &mut self,
        node_idx: NodeIndex,
        accesses: &[SubresourceAccess],
    ) {
        debug_assert!(self.graph.resources.get(node_idx).is_some());
        self.cmd_mut()
            .expect_last_exec_mut()
            .accesses
            .extend(node_idx, accesses.iter().copied());
    }

    /// Begin recording general-purpose work for this graph command.
    ///
    /// This is the entry point for building and updating an
    /// [`AccelerationStructure`](crate::driver::accel_struct::AccelerationStructure) instance.
    ///
    /// The provided closure allows you to run any Vulkan code, or interoperate with other Vulkan
    /// code and interfaces.
    pub fn record_cmd(mut self, func: impl FnOnce(CommandRef<'_>) + Send + 'static) -> Self {
        self.record_cmd_mut(func);
        self
    }

    /// Mutable-borrow form of [`Self::record_cmd`].
    pub fn record_cmd_mut(&mut self, func: impl FnOnce(CommandRef<'_>) + Send + 'static) {
        self.push_exec(move |cmd| {
            func(cmd);
        });
    }

    /// Blits image regions.
    pub fn blit_image(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        filter: vk::Filter,
        regions: impl AsRef<[vk::ImageBlit]> + 'static + Send,
    ) -> Self {
        let src = src.into();
        let dst = dst.into();
        let regions = Arc::<[vk::ImageBlit]>::from(regions.as_ref());

        for region in regions.as_ref() {
            self.set_subresource_access(
                src,
                image_subresource_range_from_layers(region.src_subresource),
                AccessType::TransferRead,
            );
            self.set_subresource_access(
                dst,
                image_subresource_range_from_layers(region.dst_subresource),
                AccessType::TransferWrite,
            );
        }

        self.record_stream_mut(move |cmd| {
            let src_image = cmd.resource(src).handle;
            let dst_image = cmd.resource(dst).handle;

            unsafe {
                cmd.device.cmd_blit_image(
                    cmd.handle,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regions.as_ref(),
                    filter,
                );
            }
        });
        self
    }

    /// Clears a color image.
    pub fn clear_color_image(
        mut self,
        image: impl Into<AnyImageNode>,
        color: impl Into<ClearColorValue>,
    ) -> Self {
        let color = color.into().into();
        let image = image.into();
        let image_view = self.graph.resources[image.index()]
            .expect_image_info()
            .into();

        self.set_subresource_access(image, image_view, AccessType::TransferWrite);
        self.record_stream_mut(move |cmd| {
            let image = cmd.resource(image);

            unsafe {
                cmd.device.cmd_clear_color_image(
                    cmd.handle,
                    image.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &color,
                    &[image_view],
                );
            }
        });
        self
    }

    /// Clears a depth/stencil image.
    pub fn clear_depth_stencil_image(
        mut self,
        image: impl Into<AnyImageNode>,
        depth: f32,
        stencil: u32,
    ) -> Self {
        let image = image.into();
        let image_view = self.graph.resources[image.index()]
            .expect_image_info()
            .into();

        self.set_subresource_access(image, image_view, AccessType::TransferWrite);
        self.record_stream_mut(move |cmd| {
            let image = cmd.resource(image);

            unsafe {
                cmd.device.cmd_clear_depth_stencil_image(
                    cmd.handle,
                    image.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearDepthStencilValue { depth, stencil },
                    &[image_view],
                );
            }
        });
        self
    }

    /// Copies data between buffer regions.
    pub fn copy_buffer(
        mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyBufferNode>,
        regions: impl AsRef<[vk::BufferCopy]> + 'static + Send,
    ) -> Self {
        let src = src.into();
        let dst = dst.into();
        let regions = Arc::<[vk::BufferCopy]>::from(regions.as_ref());

        #[cfg(feature = "checked")]
        let src_size = self.graph.resources[src.index()].expect_buffer_info().size;

        #[cfg(feature = "checked")]
        let dst_size = self.graph.resources[dst.index()].expect_buffer_info().size;

        // Stream arguments are resolved at invocation, and distinct slots can refer to the
        // same concrete buffer after stream insertion.
        let merge_src_reads = regions.len() > 1 && {
            self.graph.assert_node_owner(&src);
            self.graph.assert_node_owner(&dst);

            let src = self
                .graph
                .resources
                .get(src.index())
                .and_then(AnyResource::as_buffer);
            let dst = self
                .graph
                .resources
                .get(dst.index())
                .and_then(AnyResource::as_buffer);
            src.zip(dst)
                .is_some_and(|(src, dst)| src.handle != dst.handle)
        };

        for group in buffer_copy_read_groups(&regions, merge_src_reads) {
            #[cfg(feature = "checked")]
            for region in group {
                assert!(
                    region.src_offset + region.size <= src_size,
                    "source range end ({}) exceeds source size ({src_size})",
                    region.src_offset + region.size
                );
                assert!(
                    region.dst_offset + region.size <= dst_size,
                    "destination range end ({}) exceeds destination size ({dst_size})",
                    region.dst_offset + region.size
                );
            }

            let first = &group[0];
            let last = group.last().unwrap();
            self.set_subresource_access(
                src,
                first.src_offset..last.src_offset + last.size,
                AccessType::TransferRead,
            );

            for region in group {
                self.set_subresource_access(
                    dst,
                    region.dst_offset..region.dst_offset + region.size,
                    AccessType::TransferWrite,
                );
            }
        }

        self.record_stream_mut(move |cmd| {
            let src = cmd.resource(src);
            let dst = cmd.resource(dst);

            unsafe {
                cmd.device
                    .cmd_copy_buffer(cmd.handle, src.handle, dst.handle, &regions);
            }
        });
        self
    }

    /// Copies data from a buffer into image regions.
    pub fn copy_buffer_to_image(
        mut self,
        src: impl Into<AnyBufferNode>,
        dst: impl Into<AnyImageNode>,
        regions: impl AsRef<[vk::BufferImageCopy]> + 'static + Send,
    ) -> Self {
        let src = src.into();
        let dst = dst.into();
        let dst_info = self.graph.resources[dst.index()].expect_image_info();
        let regions = Arc::<[vk::BufferImageCopy]>::from(regions.as_ref());

        for region in regions.iter() {
            self.set_subresource_access(
                src,
                buffer_image_copy_range(dst_info.format, region),
                AccessType::TransferRead,
            );
            self.set_subresource_access(
                dst,
                image_subresource_range_from_layers(region.image_subresource),
                AccessType::TransferWrite,
            );
        }

        self.record_stream_mut(move |cmd| {
            let src = cmd.resource(src);
            let dst = cmd.resource(dst);

            unsafe {
                cmd.device.cmd_copy_buffer_to_image(
                    cmd.handle,
                    src.handle,
                    dst.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
            }
        });
        self
    }

    /// Copies data between image regions.
    pub fn copy_image(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyImageNode>,
        regions: impl AsRef<[vk::ImageCopy]> + 'static + Send,
    ) -> Self {
        let src = src.into();
        let dst = dst.into();
        let regions = Arc::<[vk::ImageCopy]>::from(regions.as_ref());

        for region in regions.iter() {
            self.set_subresource_access(
                src,
                image_subresource_range_from_layers(region.src_subresource),
                AccessType::TransferRead,
            );
            self.set_subresource_access(
                dst,
                image_subresource_range_from_layers(region.dst_subresource),
                AccessType::TransferWrite,
            );
        }

        self.record_stream_mut(move |cmd| {
            let src = cmd.resource(src);
            let dst = cmd.resource(dst);

            unsafe {
                cmd.device.cmd_copy_image(
                    cmd.handle,
                    src.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
            }
        });
        self
    }

    /// Copies image region data into a buffer.
    pub fn copy_image_to_buffer(
        mut self,
        src: impl Into<AnyImageNode>,
        dst: impl Into<AnyBufferNode>,
        regions: impl AsRef<[vk::BufferImageCopy]> + 'static + Send,
    ) -> Self {
        let src = src.into();
        let src_info = self.graph.resources[src.index()].expect_image_info();
        let dst = dst.into();
        let regions = Arc::<[vk::BufferImageCopy]>::from(regions.as_ref());

        for region in regions.iter() {
            self.set_subresource_access(
                src,
                image_subresource_range_from_layers(region.image_subresource),
                AccessType::TransferRead,
            );
            self.set_subresource_access(
                dst,
                buffer_image_copy_range(src_info.format, region),
                AccessType::TransferWrite,
            );
        }

        self.record_stream_mut(move |cmd| {
            let src = cmd.resource(src);
            let dst = cmd.resource(dst);

            unsafe {
                cmd.device.cmd_copy_image_to_buffer(
                    cmd.handle,
                    src.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst.handle,
                    &regions,
                );
            }
        });
        self
    }

    /// Fills a region of a buffer with a fixed value.
    pub fn fill_buffer(
        mut self,
        buffer: impl Into<AnyBufferNode>,
        region: Range<vk::DeviceSize>,
        data: u32,
    ) -> Self {
        let buffer = buffer.into();

        self.set_subresource_access(buffer, region.clone(), AccessType::TransferWrite);
        self.record_stream_mut(move |cmd| {
            let buffer = cmd.resource(buffer);

            unsafe {
                cmd.device.cmd_fill_buffer(
                    cmd.handle,
                    buffer.handle,
                    region.start,
                    region.end - region.start,
                    data,
                );
            }
        });
        self
    }

    pub(crate) fn record_stream(
        mut self,
        func: impl for<'r> Fn(CommandRef<'r>) + Send + Sync + 'static,
    ) -> Self {
        self.record_stream_mut(func);
        self
    }

    pub(crate) fn record_stream_mut(
        &mut self,
        func: impl for<'r> Fn(CommandRef<'r>) + Send + Sync + 'static,
    ) {
        self.push_reusable_exec(func);
    }

    /// Returns a borrow of the original Vulkan resource (buffer, image or acceleration structure)
    /// which the given bound resource node represents.
    pub fn resource<N>(&self, resource_node: N) -> &N::Resource
    where
        N: ResourceNode,
    {
        self.graph.resource(resource_node)
    }

    /// Informs the command that recorded work will read or write `resource_node`
    /// using `access`.
    ///
    /// An access function must be called for `resource_node` before it is used within a recording
    /// function. The accepted access type is determined by the node.
    pub fn resource_access<N>(mut self, resource_node: N, access: N::Access) -> Self
    where
        N: ResourceAccess,
    {
        self.set_resource_access(resource_node, access);
        self
    }

    /// Mutable-borrow form of [`Self::debug_name`].
    pub fn set_debug_name(&mut self, name: impl Into<String>) -> &mut Self {
        #[cfg(debug_assertions)]
        {
            self.cmd_mut().name = Some(name.into());
        }

        #[cfg(not(debug_assertions))]
        {
            let _ = name;
        }

        self
    }

    /// Mutable-borrow form of [`Self::resource_access`].
    pub fn set_resource_access<N>(&mut self, resource_node: N, access: N::Access)
    where
        N: ResourceAccess,
    {
        resource_node.set_resource_access(self, access);
    }

    pub(crate) fn set_stream_scope_id(&mut self, stream_scope_id: u64) {
        self.cmd_mut().stream_scope_id = Some(stream_scope_id);
    }

    /// Mutable-borrow form of [`Self::subresource_access`].
    pub fn set_subresource_access<N>(
        &mut self,
        resource_node: N,
        subresource: impl Into<N::Range>,
        access: AccessType,
    ) where
        N: Node + Subresource,
        SubresourceRange: From<N::Range>,
    {
        let subresource = subresource.into();
        let subresource = SubresourceRange::from(subresource);

        self.push_subresource_access(resource_node, subresource, access);
    }

    /// Informs the command that recorded work will read or write the `subresource` of
    /// `resource_node` using `access`.
    ///
    /// An access function must be called for `resource_node` before it is used within a recording
    /// function.
    pub fn subresource_access<N>(
        mut self,
        resource_node: N,
        subresource: impl Into<N::Range>,
        access: AccessType,
    ) -> Self
    where
        N: Node + Subresource,
        SubresourceRange: From<N::Range>,
    {
        self.set_subresource_access(resource_node, subresource, access);
        self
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
        mut self,
        buffer: impl Into<AnyBufferNode>,
        offset: vk::DeviceSize,
        data: impl AsRef<[u8]> + 'static + Send,
    ) -> Self {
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

            let buffer_info = self.graph.resources[buffer.index()].expect_buffer_info();

            assert!(
                data_end <= buffer_info.size,
                "data range end ({data_end}) exceeds buffer size ({})",
                buffer_info.size
            );
        }

        let data = Arc::<[u8]>::from(data.as_ref());

        self.set_subresource_access(buffer, offset..data_end, AccessType::TransferWrite);
        self.record_stream_mut(move |cmd| {
            let buffer = cmd.resource(buffer);

            unsafe {
                cmd.device
                    .cmd_update_buffer(cmd.handle, buffer.handle, offset, &data);
            }
        });
        self
    }
}

/// Describes the SPIR-V binding index, and optionally a specific descriptor set
/// and array index.
///
/// Generally you might pass a function a descriptor using a simple integer:
///
/// ```rust
/// # fn my_func(_: usize, _: ()) {}
/// # let image = ();
/// let descriptor = 42;
/// my_func(descriptor, image);
/// ```
///
/// But also:
///
/// - `(0, 42)` for descriptor set `0` and binding index `42`
/// - `(42, [8])` for the same binding, but the 8th element
/// - `(0, 42, [8])` same as the previous example
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Binding {
    /// The value of the descriptor binding decoration applied to the variable.
    pub binding: u32,

    /// An array-element offset applied to this descriptor.
    pub offset: u32,

    /// An optional descriptor set index value.
    pub set: u32,
}

impl Binding {
    pub(super) fn into_tuple(self) -> (DescriptorSetIndex, BindingIndex, BindingOffset) {
        (self.set, self.binding, self.offset)
    }
}

impl From<BindingIndex> for Binding {
    fn from(binding: BindingIndex) -> Self {
        Self {
            binding,
            offset: 0,
            set: 0,
        }
    }
}

impl From<(DescriptorSetIndex, BindingIndex)> for Binding {
    fn from((set, binding): (DescriptorSetIndex, BindingIndex)) -> Self {
        Self {
            binding,
            offset: 0,
            set,
        }
    }
}

impl From<(BindingIndex, [BindingOffset; 1])> for Binding {
    fn from((binding, [offset]): (BindingIndex, [BindingOffset; 1])) -> Self {
        Self {
            binding,
            offset,
            set: 0,
        }
    }
}

impl From<(DescriptorSetIndex, BindingIndex, [BindingOffset; 1])> for Binding {
    fn from(
        (set, binding, [offset]): (DescriptorSetIndex, BindingIndex, [BindingOffset; 1]),
    ) -> Self {
        Self {
            binding,
            offset,
            set,
        }
    }
}

/// The whole-object subresource range of a micromap.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MicromapSubresourceRange;

/// A node that can declare a whole-resource command access.
///
/// Ordinary resource nodes use [`AccessType`]. Resource-set nodes use their corresponding
/// resource-set access type.
///
/// This trait is sealed and cannot be implemented outside of `vk-graph`.
#[allow(private_bounds)]
pub trait ResourceAccess: private::ResourceAccessSealed {
    /// The access profile accepted by this node.
    type Access;

    #[doc(hidden)]
    fn set_resource_access(self, cmd: &mut Command<'_>, access: Self::Access);
}

impl<N> ResourceAccess for N
where
    N: Node + Subresource,
    SubresourceRange: From<N::Range>,
{
    type Access = AccessType;

    fn set_resource_access(self, cmd: &mut Command<'_>, access: AccessType) {
        let whole_resource = self.range(&cmd.graph.resources);
        let subresource = SubresourceRange::from(whole_resource);

        cmd.push_subresource_access(self, subresource, access);
    }
}

impl ResourceAccess for AccelerationStructureSetNode {
    type Access = AccelerationStructureAccessType;

    fn set_resource_access(self, cmd: &mut Command<'_>, access: AccelerationStructureAccessType) {
        #[cfg(feature = "checked")]
        self.assert_owner(cmd.graph.graph_id);

        cmd.push_resource_set_access(
            self.index(),
            ResourceSetAccessType::AccelerationStructure(access),
        );
    }
}

impl ResourceAccess for ImageSetNode {
    type Access = ImageAccessType;

    fn set_resource_access(self, cmd: &mut Command<'_>, access: ImageAccessType) {
        #[cfg(feature = "checked")]
        self.assert_owner(cmd.graph.graph_id);

        cmd.push_resource_set_access(self.index(), ResourceSetAccessType::Image(access));
    }
}

/// Allows for a resource to be reinterpreted as differently formatted data.
#[allow(private_bounds)]
pub trait Subresource: private::SubresourceSealed {
    /// The information about the subresource when bound directly to shader descriptors.
    type Info;

    /// The information about the subresource when used indirectly by any part of a graph.
    type Range;
}

macro_rules! view_accel_struct {
    ($name:ty) => {
        impl Subresource for $name {
            type Info = Self::Range;
            type Range = ();
        }

        impl private::SubresourceSealed for $name {
            fn info(&self, _: &[AnyResource]) -> <Self as Subresource>::Info
            where
                Self: Node + Subresource,
            {
            }

            fn range(&self, resources: &[AnyResource]) -> <Self as Subresource>::Range
            where
                Self: Node + Subresource,
            {
                resources[self.index()].expect_accel_struct_info();
            }
        }
    };
}

view_accel_struct!(AnyAccelerationStructureNode);
view_accel_struct!(AccelerationStructureArg);
view_accel_struct!(AccelerationStructureLeaseNode);
view_accel_struct!(AccelerationStructureNode);

macro_rules! view_buffer {
    ($name:ty) => {
        impl Subresource for $name {
            type Info = Self::Range;
            type Range = BufferSubresourceRange;
        }

        impl private::SubresourceSealed for $name {
            fn info(&self, resources: &[AnyResource]) -> <Self as Subresource>::Info
            where
                Self: Node + Subresource,
            {
                self.range(resources)
            }

            fn range(&self, resources: &[AnyResource]) -> <Self as Subresource>::Range
            where
                Self: Node + Subresource,
            {
                let idx = self.index();

                resources[idx].expect_buffer_info().into()
            }
        }
    };
}

view_buffer!(AnyBufferNode);
view_buffer!(BufferArg);
view_buffer!(BufferLeaseNode);
view_buffer!(BufferNode);

macro_rules! view_image {
    ($name:ty) => {
        impl Subresource for $name {
            type Info = ImageViewInfo;
            type Range = vk::ImageSubresourceRange;
        }

        impl private::SubresourceSealed for $name {
            fn info(&self, resources: &[AnyResource]) -> <Self as Subresource>::Info
            where
                Self: Node + Subresource,
            {
                let idx = self.index();

                resources[idx].expect_image_info().into()
            }

            fn range(&self, resources: &[AnyResource]) -> <Self as Subresource>::Range
            where
                Self: Node + Subresource,
            {
                self.info(resources).into()
            }
        }
    };
}

view_image!(AnyImageNode);
view_image!(ImageArg);
view_image!(ImageLeaseNode);
view_image!(ImageNode);
view_image!(SwapchainImageNode);

macro_rules! view_micromap {
    ($name:ty) => {
        impl Subresource for $name {
            type Info = MicromapSubresourceRange;
            type Range = MicromapSubresourceRange;
        }

        impl private::SubresourceSealed for $name {
            fn info(&self, resources: &[AnyResource]) -> <Self as Subresource>::Info
            where
                Self: Node + Subresource,
            {
                self.range(resources)
            }

            fn range(&self, resources: &[AnyResource]) -> <Self as Subresource>::Range
            where
                Self: Node + Subresource,
            {
                resources[self.index()].expect_micromap_info();

                MicromapSubresourceRange
            }
        }
    };
}

view_micromap!(AnyMicromapNode);
view_micromap!(MicromapArg);
view_micromap!(MicromapLeaseNode);
view_micromap!(MicromapNode);

#[derive(Clone, Copy, Debug)]
pub(crate) enum SubresourceRange {
    /// Acceleration structures are bound whole.
    AccelerationStructure,

    /// Images may be partially bound.
    Image(vk::ImageSubresourceRange),

    /// Buffers may be partially bound.
    Buffer(BufferSubresourceRange),

    /// Micromaps are bound whole.
    Micromap,
}

impl SubresourceRange {
    pub(super) fn as_image(&self) -> Option<&vk::ImageSubresourceRange> {
        if let Self::Image(subresource) = self {
            Some(subresource)
        } else {
            None
        }
    }

    pub(super) fn expect_image(&self) -> &vk::ImageSubresourceRange {
        self.as_image().expect("missing image subresource")
    }
}

impl From<BufferSubresourceRange> for SubresourceRange {
    fn from(subresource: BufferSubresourceRange) -> Self {
        Self::Buffer(subresource)
    }
}

impl From<()> for SubresourceRange {
    fn from(_: ()) -> Self {
        Self::AccelerationStructure
    }
}

impl From<ImageViewInfo> for SubresourceRange {
    fn from(subresource: ImageViewInfo) -> Self {
        Self::Image(subresource.into())
    }
}

impl From<MicromapSubresourceRange> for SubresourceRange {
    fn from(_: MicromapSubresourceRange) -> Self {
        Self::Micromap
    }
}

impl From<vk::ImageSubresourceRange> for SubresourceRange {
    fn from(subresource: vk::ImageSubresourceRange) -> Self {
        Self::Image(subresource)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SubresourceAccess {
    pub access: AccessType,
    pub subresource: SubresourceRange,
}

/// Describes the interpretation of a resource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ViewInfo {
    /// Acceleration structures are always whole resources.
    AccelerationStructure,

    /// Images may be interpreted as differently formatted images.
    Image(ImageViewInfo),

    /// Buffers may be interpreted as subregions of the same buffer.
    Buffer(BufferSubresourceRange),
}

impl ViewInfo {
    pub(crate) fn as_buffer(&self) -> Option<&BufferSubresourceRange> {
        match self {
            Self::Buffer(info) => Some(info),
            _ => None,
        }
    }

    pub(crate) fn as_image(&self) -> Option<&ImageViewInfo> {
        match self {
            Self::Image(info) => Some(info),
            _ => None,
        }
    }

    pub(crate) fn expect_buffer(&self) -> &BufferSubresourceRange {
        self.as_buffer().expect("missing buffer view info")
    }

    pub(crate) fn expect_image(&self) -> &ImageViewInfo {
        self.as_image().expect("missing image view info")
    }
}

impl From<()> for ViewInfo {
    fn from(_: ()) -> Self {
        Self::AccelerationStructure
    }
}

impl From<BufferSubresourceRange> for ViewInfo {
    fn from(info: BufferSubresourceRange) -> Self {
        Self::Buffer(info)
    }
}

impl From<ImageViewInfo> for ViewInfo {
    fn from(info: ImageViewInfo) -> Self {
        Self::Image(info)
    }
}

impl From<Range<vk::DeviceSize>> for ViewInfo {
    fn from(range: Range<vk::DeviceSize>) -> Self {
        Self::Buffer(BufferSubresourceRange {
            start: range.start,
            end: range.end,
        })
    }
}

fn buffer_copy_read_groups(
    regions: &[vk::BufferCopy],
    merge_src_reads: bool,
) -> impl Iterator<Item = &[vk::BufferCopy]> {
    regions.chunk_by(move |prev, next| {
        // The tracker treats WHOLE_SIZE as a sentinel, so only join nonempty ranges with exact ends.
        merge_src_reads
            && prev.size != 0
            && next.size != 0
            && prev.src_offset.checked_add(prev.size) == Some(next.src_offset)
            && next
                .src_offset
                .checked_add(next.size)
                .is_some_and(|end| end != vk::WHOLE_SIZE)
    })
}

fn buffer_image_copy_format(format: vk::Format, aspect: vk::ImageAspectFlags) -> vk::Format {
    match aspect {
        vk::ImageAspectFlags::DEPTH => match format {
            vk::Format::D16_UNORM_S8_UINT => vk::Format::D16_UNORM,
            vk::Format::D24_UNORM_S8_UINT => vk::Format::X8_D24_UNORM_PACK32,
            vk::Format::D32_SFLOAT_S8_UINT => vk::Format::D32_SFLOAT,
            _ => format,
        },
        vk::ImageAspectFlags::STENCIL => vk::Format::S8_UINT,
        vk::ImageAspectFlags::PLANE_0
        | vk::ImageAspectFlags::PLANE_1
        | vk::ImageAspectFlags::PLANE_2 => match format {
            vk::Format::G8_B8_R8_3PLANE_420_UNORM
            | vk::Format::G8_B8_R8_3PLANE_422_UNORM
            | vk::Format::G8_B8_R8_3PLANE_444_UNORM => vk::Format::R8_UNORM,
            vk::Format::G8_B8R8_2PLANE_420_UNORM
            | vk::Format::G8_B8R8_2PLANE_422_UNORM
            | vk::Format::G8_B8R8_2PLANE_444_UNORM => {
                if aspect == vk::ImageAspectFlags::PLANE_1 {
                    vk::Format::R8G8_UNORM
                } else {
                    vk::Format::R8_UNORM
                }
            }
            vk::Format::G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16 => {
                vk::Format::R10X6_UNORM_PACK16
            }
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16 => {
                if aspect == vk::ImageAspectFlags::PLANE_1 {
                    vk::Format::R10X6G10X6_UNORM_2PACK16
                } else {
                    vk::Format::R10X6_UNORM_PACK16
                }
            }
            vk::Format::G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16 => {
                vk::Format::R12X4_UNORM_PACK16
            }
            vk::Format::G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16 => {
                if aspect == vk::ImageAspectFlags::PLANE_1 {
                    vk::Format::R12X4G12X4_UNORM_2PACK16
                } else {
                    vk::Format::R12X4_UNORM_PACK16
                }
            }
            vk::Format::G16_B16_R16_3PLANE_420_UNORM
            | vk::Format::G16_B16_R16_3PLANE_422_UNORM
            | vk::Format::G16_B16_R16_3PLANE_444_UNORM => vk::Format::R16_UNORM,
            vk::Format::G16_B16R16_2PLANE_420_UNORM
            | vk::Format::G16_B16R16_2PLANE_422_UNORM
            | vk::Format::G16_B16R16_2PLANE_444_UNORM => {
                if aspect == vk::ImageAspectFlags::PLANE_1 {
                    vk::Format::R16G16_UNORM
                } else {
                    vk::Format::R16_UNORM
                }
            }
            _ => format,
        },
        _ => format,
    }
}

fn buffer_image_copy_range(
    format: vk::Format,
    region: &vk::BufferImageCopy,
) -> Range<vk::DeviceSize> {
    let format = buffer_image_copy_format(format, region.image_subresource.aspect_mask);
    let block_bytes = vk::DeviceSize::from(format_texel_block_size(format));
    let (block_width, block_height) = format_texel_block_extent(format);
    let extent = region.image_extent;

    let row_blocks = vk::DeviceSize::from(
        region
            .buffer_row_length
            .max(extent.width)
            .div_ceil(block_width),
    );
    let image_rows = vk::DeviceSize::from(
        region
            .buffer_image_height
            .max(extent.height)
            .div_ceil(block_height),
    );

    let copied_columns = vk::DeviceSize::from(extent.width.div_ceil(block_width));
    let copied_rows = vk::DeviceSize::from(extent.height.div_ceil(block_height));
    let slices = vk::DeviceSize::from(extent.depth)
        * vk::DeviceSize::from(region.image_subresource.layer_count);

    // Include padding between rows and slices, but stop at the last copied block.
    let data_size =
        ((slices - 1) * image_rows * row_blocks + (copied_rows - 1) * row_blocks + copied_columns)
            * block_bytes;

    region.buffer_offset..region.buffer_offset + data_size
}

mod private {
    use crate::{
        AnyResource, Node,
        node::{AccelerationStructureSetNode, ImageSetNode},
    };

    pub trait ResourceAccessSealed {}

    impl<N> ResourceAccessSealed for N
    where
        N: Node + super::Subresource,
        super::SubresourceRange: From<N::Range>,
    {
    }

    impl ResourceAccessSealed for AccelerationStructureSetNode {}
    impl ResourceAccessSealed for ImageSetNode {}

    pub(crate) trait SubresourceSealed: Sized {
        fn info(&self, resources: &[AnyResource]) -> <Self as super::Subresource>::Info
        where
            Self: Node + super::Subresource;

        fn range(&self, resources: &[AnyResource]) -> <Self as super::Subresource>::Range
        where
            Self: Node + super::Subresource;
    }
}

#[cfg(test)]
mod test {
    use {
        super::*,
        crate::{
            driver::{buffer::BufferInfo, image::ImageInfo},
            stream::CommandStream,
        },
    };

    #[test]
    fn copy_buffer_groups_only_consecutive_adjacent_reads() {
        let regions = [(8, 4), (12, 8), (20, 4), (32, 4), (28, 4), (30, 4), (34, 4)]
            .map(|(offset, size)| vk::BufferCopy::default().src_offset(offset).size(size));

        // The gap, reverse adjacency and overlap each end a group.
        let group_sizes = buffer_copy_read_groups(&regions, true).map(|group| group.len());
        assert!(group_sizes.eq([3, 1, 1, 2]));
    }

    #[test]
    fn copy_buffer_does_not_group_empty_sentinel_or_overflowing_reads() {
        let regions = [
            (0, 4),
            (4, 0),
            (4, 4),
            (vk::WHOLE_SIZE - 8, 4),
            (vk::WHOLE_SIZE - 4, 4),
            (vk::WHOLE_SIZE, 4),
            (3, 4),
        ]
        .map(|(offset, size)| vk::BufferCopy::default().src_offset(offset).size(size));

        let group_sizes = buffer_copy_read_groups(&regions, true).map(|group| group.len());
        assert!(group_sizes.eq([1; 7]));
    }

    #[test]
    fn copy_buffer_stream_arguments_keep_individual_accesses() {
        CommandStream::finalize(|stream| {
            let info = BufferInfo::device_mem(
                32,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            );
            let src = stream.arg(info);
            let dst = stream.arg(info);
            let regions = [
                vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(24)
                    .size(4),
                vk::BufferCopy::default()
                    .src_offset(4)
                    .dst_offset(16)
                    .size(4),
            ];
            stream
                .graph
                .begin_cmd()
                .copy_buffer(src, dst, regions)
                .copy_buffer(src, src, regions)
                .end_cmd();

            let accesses = |exec: &Execution| {
                exec.accesses
                    .iter()
                    .flat_map(|(index, accesses)| {
                        accesses.iter().map(move |access| {
                            let SubresourceRange::Buffer(range) = access.subresource else {
                                panic!("expected buffer copy range");
                            };
                            (index, access.access, Range::from(range))
                        })
                    })
                    .collect::<Vec<_>>()
            };
            let execs = &stream.graph.cmds[0].execs;
            let read_a = (src.index(), AccessType::TransferRead, 0..4);
            let read_b = (src.index(), AccessType::TransferRead, 4..8);
            assert_eq!(
                accesses(&execs[0]),
                [
                    read_a.clone(),
                    read_b.clone(),
                    (dst.index(), AccessType::TransferWrite, 24..28),
                    (dst.index(), AccessType::TransferWrite, 16..20),
                ]
            );
            assert_eq!(
                accesses(&execs[1]),
                [
                    read_a,
                    (src.index(), AccessType::TransferWrite, 24..28),
                    read_b,
                    (src.index(), AccessType::TransferWrite, 16..20),
                ]
            );
        });
    }

    fn assert_buffer_image_copy_accesses(
        info: ImageInfo,
        region: vk::BufferImageCopy,
        expected: Range<vk::DeviceSize>,
    ) {
        CommandStream::finalize(|stream| {
            let buffer = stream.arg(BufferInfo::host_mem(
                expected.end,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            ));
            let image = stream.arg(info);
            stream
                .graph
                .begin_cmd()
                .copy_buffer_to_image(buffer, image, [region])
                .end_cmd();
            stream
                .graph
                .begin_cmd()
                .copy_image_to_buffer(image, buffer, [region])
                .end_cmd();

            for (cmd, expected_access) in stream
                .graph
                .cmds
                .iter()
                .zip([AccessType::TransferRead, AccessType::TransferWrite])
            {
                let (_, accesses) = cmd
                    .expect_first_exec()
                    .accesses
                    .iter()
                    .find(|(node_idx, _)| *node_idx == buffer.index())
                    .expect("missing buffer copy access");
                assert_eq!(accesses.len(), 1);
                assert_eq!(accesses[0].access, expected_access);
                let SubresourceRange::Buffer(range) = accesses[0].subresource else {
                    panic!("expected buffer copy range");
                };
                assert_eq!(range, expected.clone().into());
            }
        });
    }

    fn image_info(width: u32, height: u32, format: vk::Format) -> ImageInfo {
        ImageInfo::image_2d(
            width,
            height,
            format,
            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
        )
    }

    fn region(width: u32, height: u32) -> vk::BufferImageCopy {
        vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
    }

    #[test]
    fn buffer_image_copies_resolve_tightly_packed_strides() {
        for row_length in [0, 1920] {
            for image_height in [0, 1080] {
                assert_buffer_image_copy_accesses(
                    image_info(1920, 1080, vk::Format::R8G8B8A8_UNORM),
                    region(1920, 1080)
                        .buffer_row_length(row_length)
                        .buffer_image_height(image_height),
                    0..1920 * 1080 * 4,
                );
            }
        }
    }

    #[test]
    fn buffer_image_copies_exclude_trailing_padding() {
        assert_buffer_image_copy_accesses(
            image_info(3, 2, vk::Format::R8G8B8A8_UNORM),
            region(3, 2)
                .buffer_offset(16)
                .buffer_row_length(5)
                .buffer_image_height(4),
            16..48,
        );
    }

    #[test]
    fn buffer_image_copies_include_all_array_layers() {
        let mut info = image_info(3, 2, vk::Format::R8G8B8A8_UNORM);
        info.array_layer_count = 3;
        let mut region = region(3, 2)
            .buffer_offset(16)
            .buffer_row_length(5)
            .buffer_image_height(4);
        region.image_subresource.layer_count = 3;
        assert_buffer_image_copy_accesses(info, region, 16..208);
    }

    #[test]
    fn buffer_image_copies_include_all_depth_slices() {
        let mut info = image_info(3, 2, vk::Format::R8G8B8A8_UNORM);
        info.image_type = vk::ImageType::TYPE_3D;
        info.depth = 3;
        let mut region = region(3, 2)
            .buffer_offset(16)
            .buffer_row_length(5)
            .buffer_image_height(4);
        region.image_extent.depth = 3;
        assert_buffer_image_copy_accesses(info, region, 16..208);
    }

    #[test]
    fn buffer_image_copies_round_up_partial_compressed_blocks() {
        for (format, size) in [
            (vk::Format::BC1_RGBA_UNORM_BLOCK, 32),
            (vk::Format::ASTC_5X4_UNORM_BLOCK, 64),
        ] {
            assert_buffer_image_copy_accesses(
                image_info(7, 5, format),
                region(7, 5).buffer_offset(16),
                16..16 + size,
            );
        }
    }

    #[test]
    fn buffer_image_copies_use_device_size_arithmetic() {
        assert_buffer_image_copy_accesses(
            image_info(32768, 32768, vk::Format::R8G8B8A8_UNORM),
            region(32768, 32768)
                .buffer_row_length(32768)
                .buffer_image_height(32768),
            0..1 << 32,
        );
    }

    #[test]
    fn buffer_image_copies_use_depth_stencil_aspect_sizes() {
        for (format, aspect, texel_bytes) in [
            (vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH, 2),
            (
                vk::Format::X8_D24_UNORM_PACK32,
                vk::ImageAspectFlags::DEPTH,
                4,
            ),
            (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, 4),
            (vk::Format::S8_UINT, vk::ImageAspectFlags::STENCIL, 1),
            (
                vk::Format::D16_UNORM_S8_UINT,
                vk::ImageAspectFlags::DEPTH,
                2,
            ),
            (
                vk::Format::D24_UNORM_S8_UINT,
                vk::ImageAspectFlags::DEPTH,
                4,
            ),
            (
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::ImageAspectFlags::DEPTH,
                4,
            ),
            (
                vk::Format::D16_UNORM_S8_UINT,
                vk::ImageAspectFlags::STENCIL,
                1,
            ),
            (
                vk::Format::D24_UNORM_S8_UINT,
                vk::ImageAspectFlags::STENCIL,
                1,
            ),
            (
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::ImageAspectFlags::STENCIL,
                1,
            ),
        ] {
            for (row_length, image_height, texels) in [(0, 0, 6), (5, 4, 8)] {
                let mut region = region(3, 2)
                    .buffer_offset(16)
                    .buffer_row_length(row_length)
                    .buffer_image_height(image_height);
                region.image_subresource.aspect_mask = aspect;
                assert_buffer_image_copy_accesses(
                    image_info(3, 2, format),
                    region,
                    16..16 + texels * texel_bytes,
                );
            }
        }
    }

    #[test]
    fn buffer_image_copies_use_three_plane_aspect_sizes() {
        for (formats, texel_bytes) in [
            (
                [
                    vk::Format::G8_B8_R8_3PLANE_420_UNORM,
                    vk::Format::G8_B8_R8_3PLANE_422_UNORM,
                    vk::Format::G8_B8_R8_3PLANE_444_UNORM,
                ],
                1,
            ),
            (
                [
                    vk::Format::G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16,
                    vk::Format::G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16,
                    vk::Format::G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16,
                ],
                2,
            ),
            (
                [
                    vk::Format::G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16,
                    vk::Format::G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16,
                    vk::Format::G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16,
                ],
                2,
            ),
            (
                [
                    vk::Format::G16_B16_R16_3PLANE_420_UNORM,
                    vk::Format::G16_B16_R16_3PLANE_422_UNORM,
                    vk::Format::G16_B16_R16_3PLANE_444_UNORM,
                ],
                2,
            ),
        ] {
            for format in formats {
                for aspect in [
                    vk::ImageAspectFlags::PLANE_0,
                    vk::ImageAspectFlags::PLANE_1,
                    vk::ImageAspectFlags::PLANE_2,
                ] {
                    for (row_length, image_height, texels) in [(0, 0, 6), (5, 4, 8)] {
                        let mut region = region(3, 2)
                            .buffer_offset(16)
                            .buffer_row_length(row_length)
                            .buffer_image_height(image_height);
                        region.image_subresource.aspect_mask = aspect;
                        assert_buffer_image_copy_accesses(
                            image_info(6, 4, format),
                            region,
                            16..16 + texels * texel_bytes,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn buffer_image_copies_use_two_plane_aspect_sizes() {
        for (formats, component_bytes) in [
            (
                [
                    vk::Format::G8_B8R8_2PLANE_420_UNORM,
                    vk::Format::G8_B8R8_2PLANE_422_UNORM,
                    vk::Format::G8_B8R8_2PLANE_444_UNORM,
                ],
                1,
            ),
            (
                [
                    vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
                    vk::Format::G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16,
                    vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
                ],
                2,
            ),
            (
                [
                    vk::Format::G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16,
                    vk::Format::G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16,
                    vk::Format::G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
                ],
                2,
            ),
            (
                [
                    vk::Format::G16_B16R16_2PLANE_420_UNORM,
                    vk::Format::G16_B16R16_2PLANE_422_UNORM,
                    vk::Format::G16_B16R16_2PLANE_444_UNORM,
                ],
                2,
            ),
        ] {
            for format in formats {
                for (aspect, components) in [
                    (vk::ImageAspectFlags::PLANE_0, 1),
                    (vk::ImageAspectFlags::PLANE_1, 2),
                ] {
                    for (row_length, image_height, texels) in [(0, 0, 6), (5, 4, 8)] {
                        let mut region = region(3, 2)
                            .buffer_offset(16)
                            .buffer_row_length(row_length)
                            .buffer_image_height(image_height);
                        region.image_subresource.aspect_mask = aspect;
                        assert_buffer_image_copy_accesses(
                            image_info(6, 4, format),
                            region,
                            16..16 + texels * component_bytes * components,
                        );
                    }
                }
            }
        }
    }
}
