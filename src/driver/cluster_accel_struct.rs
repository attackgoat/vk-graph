//! Device-address based builds for `VK_NV_cluster_acceleration_structure`.

use {
    super::{DriverError, device::Device},
    ash::vk,
};

/// Inputs for a cluster operation, with the Vulkan operation type derived from the variant.
#[derive(Clone, Copy, Debug)]
pub enum ClusterAccelerationStructureOperation<'a> {
    /// Build cluster BLASes from arrays of triangle-cluster addresses.
    BuildBottomLevels(vk::ClusterAccelerationStructureClustersBottomLevelInputNV<'a>),
    /// Build triangle clusters directly from geometry.
    BuildTriangleClusters(vk::ClusterAccelerationStructureTriangleClusterInputNV<'a>),
    /// Build reusable topology templates.
    BuildTriangleTemplates(vk::ClusterAccelerationStructureTriangleClusterInputNV<'a>),
    /// Build triangle clusters from templates and the current vertex positions.
    InstantiateTriangleTemplates(vk::ClusterAccelerationStructureTriangleClusterInputNV<'a>),
    /// Read a template's vertex indices. Requires extension revision 3.
    GetTemplateIndices(vk::ClusterAccelerationStructureTriangleClusterInputNV<'a>),
    /// Move or copy cluster data.
    Move(vk::ClusterAccelerationStructureMoveObjectsInputNV<'a>),
}

/// Device memory read or written when recording a cluster operation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClusterAccelerationStructureMemory {
    /// Optional indirection for these addresses.
    pub address_resolution: vk::ClusterAccelerationStructureAddressResolutionFlagsNV,
    /// Cluster destination addresses written by implicit builds or read by explicit builds.
    pub destination_addresses: vk::StridedDeviceAddressRegionKHR,
    /// Base of the destination storage in implicit mode.
    pub destination_base: vk::DeviceAddress,
    /// Optional output sizes (required in compute-sizes mode).
    pub destination_sizes: vk::StridedDeviceAddressRegionKHR,
    /// Temporary build storage.
    pub scratch: vk::DeviceAddress,
    /// Entries in the device-resident command list, in the format for the selected operation.
    pub source_infos: vk::StridedDeviceAddressRegionKHR,
    /// Address of the `u32` count of entries to execute, or zero to use the input count.
    pub source_count: vk::DeviceAddress,
}

/// Upper bounds shared by the size query and indirect command.
#[derive(Clone, Copy, Debug)]
pub struct ClusterAccelerationStructureInput<'a> {
    /// Maximum number of builds or moves in the indirect batch.
    pub count: u32,
    /// Flags for each build or move in the batch.
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    /// Controls whether addresses are supplied, addresses are generated, or only sizes are written.
    pub mode: vk::ClusterAccelerationStructureOpModeNV,
    /// The operation and its limits.
    pub operation: ClusterAccelerationStructureOperation<'a>,
}

impl ClusterAccelerationStructureInput<'_> {
    /// Query allocation sizes using the same input intended for recording.
    ///
    /// For implicit builds, `acceleration_structure_size` is the total destination storage.
    /// For explicit builds it is an upper bound per destination. `build_scratch_size`
    /// covers the entire batch in either mode.
    ///
    /// # Safety
    ///
    /// The input, including bounds, flags, and mode, must meet the validity requirements of
    /// `vkGetClusterAccelerationStructureBuildSizesNV` on this device.
    pub unsafe fn build_sizes(
        &self,
        device: &Device,
    ) -> Result<vk::AccelerationStructureBuildSizesInfoKHR<'static>, DriverError> {
        if !self.supported(device) {
            return Err(DriverError::Unsupported);
        }

        let ext = device.cluster_acceleration_structure_extension().unwrap();
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        self.with_vk(|input| unsafe {
            (ext.fp().get_cluster_acceleration_structure_build_sizes_nv)(
                device.handle(),
                &input,
                &mut sizes,
            );
        });

        Ok(sizes)
    }

    pub(crate) fn supported(&self, device: &Device) -> bool {
        let Some(properties) = ClusterAccelerationStructureProperties::enabled(device) else {
            return false;
        };

        (!matches!(
            self.operation,
            ClusterAccelerationStructureOperation::GetTemplateIndices(_)
        ) || properties.revision >= 3)
            && (!self.flags.contains(
                vk::BuildAccelerationStructureFlagsKHR::ALLOW_CLUSTER_OPACITY_MICROMAPS_NV,
            ) || properties.revision >= 4)
    }

    pub(crate) fn with_vk<T>(
        &self,
        f: impl FnOnce(vk::ClusterAccelerationStructureInputInfoNV<'_>) -> T,
    ) -> T {
        use {
            ClusterAccelerationStructureOperation as Op,
            vk::{
                ClusterAccelerationStructureOpInputNV as Input,
                ClusterAccelerationStructureOpTypeNV as Ty,
            },
        };

        let mut operation = self.operation;
        let (op_type, op_input) = match &mut operation {
            Op::BuildBottomLevels(input) => (
                Ty::BUILD_CLUSTERS_BOTTOM_LEVEL,
                Input {
                    p_clusters_bottom_level: input,
                },
            ),
            Op::BuildTriangleClusters(input) => (
                Ty::BUILD_TRIANGLE_CLUSTER,
                Input {
                    p_triangle_clusters: input,
                },
            ),
            Op::BuildTriangleTemplates(input) => (
                Ty::BUILD_TRIANGLE_CLUSTER_TEMPLATE,
                Input {
                    p_triangle_clusters: input,
                },
            ),
            Op::InstantiateTriangleTemplates(input) => (
                Ty::INSTANTIATE_TRIANGLE_CLUSTER,
                Input {
                    p_triangle_clusters: input,
                },
            ),
            Op::GetTemplateIndices(input) => (
                Ty::GET_CLUSTER_TEMPLATE_INDICES,
                Input {
                    p_triangle_clusters: input,
                },
            ),
            Op::Move(input) => (
                Ty::MOVE_OBJECTS,
                Input {
                    p_move_objects: input,
                },
            ),
        };

        f(vk::ClusterAccelerationStructureInputInfoNV::default()
            .max_acceleration_structure_count(self.count)
            .flags(self.flags)
            .op_type(op_type)
            .op_mode(self.mode)
            .op_input(op_input))
    }
}

/// Limits and byte alignments reported by `VK_NV_cluster_acceleration_structure`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClusterAccelerationStructureProperties {
    /// Extension revision advertised by the physical device.
    pub revision: u32,
    /// Maximum number of vertices in a triangle cluster.
    pub max_vertices_per_cluster: u32,
    /// Maximum number of triangles in a triangle cluster.
    pub max_triangles_per_cluster: u32,
    /// Required scratch alignment.
    pub scratch_alignment: u32,
    /// Required triangle-cluster storage alignment.
    pub cluster_alignment: u32,
    /// Required template storage alignment.
    pub template_alignment: u32,
    /// Required cluster BLAS storage alignment.
    pub bottom_level_alignment: u32,
    /// Required alignment of the optional template bounds.
    pub template_bounds_alignment: u32,
    /// Exclusive upper limit of a cluster's geometry indices.
    pub max_geometry_index: u32,
}

impl ClusterAccelerationStructureProperties {
    /// Returns the properties when the logical device enables cluster builds.
    pub fn enabled(device: &Device) -> Option<Self> {
        device.cluster_acceleration_structure_extension()?;
        device.physical.vk_nv_cluster_acceleration_structure
    }
}
