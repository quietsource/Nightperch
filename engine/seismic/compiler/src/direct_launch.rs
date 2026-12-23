//! Single-owner validation of direct native launches across Metal, CUDA, and
//! Vulkan.
//!
//! Every backend that issues direct launches constructs a
//! [`DirectLaunchContract`] from its device and pipeline/function limits and
//! validates each [`DirectLaunchRequest`] through [`DirectLaunchContract::validate`]
//! before encoding or submitting work. Indirect dispatches carry
//! [`LaunchGrid::Indirect`] so host-side grid dimensions can never be checked
//! for emptiness or device bounds when the grid lives in a GPU buffer.

use crate::errors::ExecutionError;

/// How a direct launch's 3D grid dimensions are supplied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchGrid {
    /// Host-supplied 3D workgroup / block counts.
    Direct([u64; 3]),
    /// GPU-supplied indirect dispatch buffer; grid counts are not known on the
    /// host and are neither tested for zero nor checked against host grid
    /// bounds.
    Indirect,
}

/// How a backend specifies and bounds workgroup / block geometry and shared
/// memory for direct native launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkgroupContract {
    /// Workgroup size and shared memory are fixed in the compiled pipeline
    /// (Vulkan).
    FixedInPipeline,
    /// Workgroup / block dimensions and shared memory are supplied by the host
    /// and validated against device and pipeline limits (Metal, CUDA).
    Dynamic {
        /// Maximum workgroup / block dimensions per axis.
        max_size: [u64; 3],
        /// Maximum total threads per workgroup / block (typically reflected
        /// from the compiled pipeline/function).
        max_threads: u64,
        /// Maximum total shared / threadgroup memory bytes (static + dynamic).
        max_shared_bytes: u64,
    },
}

/// Hardware and ABI limits for validating a direct native launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectLaunchContract {
    /// Maximum buffer argument-table slots (e.g. Metal's 31-slot table).
    /// `None` for backends without a fixed buffer slot table (CUDA, Vulkan).
    pub max_buffer_slots: Option<usize>,
    /// Maximum grid dimensions (workgroups / blocks) per axis for direct
    /// dispatches.
    pub max_grid: [u64; 3],
    /// Workgroup / block geometry and shared memory limits.
    pub workgroup: WorkgroupContract,
    /// Maximum kernel parameter / argument block bytes (Metal `setBytes`,
    /// CUDA kernel parameter space, Vulkan argument chunk).
    pub max_param_bytes: Option<u64>,
}

/// Per-launch geometry and resource requirements validated against a
/// [`DirectLaunchContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectLaunchRequest {
    /// Number of buffer argument-table slots consumed by this launch.
    pub buffer_slots: usize,
    /// Direct 3D grid counts, or [`LaunchGrid::Indirect`] for GPU-driven
    /// indirect dispatch.
    pub grid: LaunchGrid,
    /// Workgroup / block dimensions per axis, or `None` when fixed in the
    /// compiled pipeline (Vulkan).
    pub group: Option<[u64; 3]>,
    /// Static shared / threadgroup memory bytes declared by the
    /// pipeline/function.
    pub static_shared_bytes: u64,
    /// Dynamic shared / threadgroup memory bytes requested by this launch
    /// (already rounded to any backend alignment requirement).
    pub dynamic_shared_bytes: u64,
    /// Kernel parameter / argument block bytes passed to the launch.
    pub param_bytes: u64,
}

/// Outcome of validating a [`DirectLaunchRequest`] against a
/// [`DirectLaunchContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidatedLaunch {
    /// The launch does no device work (a direct grid axis or a workgroup axis
    /// is zero) and should be skipped without encoding or submitting.
    Empty,
    /// The launch is non-empty and satisfies every limit of the contract.
    Active {
        /// Validated 3D `u32` grid for [`LaunchGrid::Direct`], or `None` for
        /// [`LaunchGrid::Indirect`].
        grid: Option<[u32; 3]>,
        /// Validated 3D `u32` workgroup / block size when supplied on the
        /// host, or `None` when fixed in the compiled pipeline.
        group: Option<[u32; 3]>,
    },
}

impl DirectLaunchContract {
    /// Validate `request` against all configured limits of this contract.
    pub fn validate(&self, request: &DirectLaunchRequest) -> Result<ValidatedLaunch, ExecutionError> {
        let empty_grid = matches!(request.grid, LaunchGrid::Direct(grid) if grid.contains(&0));
        let dynamic_workgroup = match (self.workgroup, request.group) {
            (WorkgroupContract::FixedInPipeline, Some(_)) => {
                return Err(ExecutionError::SubmissionFailed(
                    "native launch supplies workgroup dimensions, but the contract fixes workgroup size in the pipeline".into(),
                ));
            }
            (WorkgroupContract::Dynamic { .. }, None) => {
                return Err(ExecutionError::SubmissionFailed(
                    "native launch omits workgroup dimensions, but the contract requires dynamic workgroup dimensions".into(),
                ));
            }
            (WorkgroupContract::FixedInPipeline, None) => {
                if request.static_shared_bytes != 0 || request.dynamic_shared_bytes != 0 {
                    return Err(ExecutionError::SubmissionFailed(
                        "native launch requests shared memory, but the contract fixes shared memory in the pipeline".into(),
                    ));
                }
                if empty_grid {
                    return Ok(ValidatedLaunch::Empty);
                }
                None
            }
            (
                WorkgroupContract::Dynamic {
                    max_size,
                    max_threads,
                    max_shared_bytes,
                },
                Some(axes),
            ) => {
                if empty_grid || axes.contains(&0) {
                    return Ok(ValidatedLaunch::Empty);
                }
                Some((axes, max_size, max_threads, max_shared_bytes))
            }
        };

        if let Some(limit) = self.max_buffer_slots {
            if request.buffer_slots > limit {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "native launch uses {} buffer slots, but the backend allows {limit}",
                    request.buffer_slots
                )));
            }
        }

        if let Some(limit) = self.max_param_bytes {
            if request.param_bytes > limit {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "native launch passes {} parameter bytes, but the backend allows {limit}",
                    request.param_bytes
                )));
            }
        }

        let grid = match request.grid {
            LaunchGrid::Indirect => None,
            LaunchGrid::Direct(axes) => {
                let mut validated = [0u32; 3];
                for axis in 0..3 {
                    if axes[axis] > self.max_grid[axis] {
                        return Err(ExecutionError::SubmissionFailed(format!(
                            "native launch requests {} groups on axis {axis}, but the device allows {}",
                            axes[axis], self.max_grid[axis]
                        )));
                    }
                    validated[axis] = u32::try_from(axes[axis]).map_err(|_| {
                        ExecutionError::SubmissionFailed(format!(
                            "native launch grid axis {axis} ({}) exceeds 32-bit driver ABI",
                            axes[axis]
                        ))
                    })?;
                }
                Some(validated)
            }
        };

        let group = match dynamic_workgroup {
            None => None,
            Some((axes, max_size, max_threads, max_shared_bytes)) => {
                let mut validated = [0u32; 3];
                for axis in 0..3 {
                    if axes[axis] > max_size[axis] {
                        return Err(ExecutionError::SubmissionFailed(format!(
                            "native launch requests {} threads on workgroup axis {axis}, but the device allows {}",
                            axes[axis], max_size[axis]
                        )));
                    }
                    validated[axis] = u32::try_from(axes[axis]).map_err(|_| {
                        ExecutionError::SubmissionFailed(format!(
                            "native launch workgroup axis {axis} ({}) exceeds 32-bit driver ABI",
                            axes[axis]
                        ))
                    })?;
                }
                let threads = axes
                    .iter()
                    .try_fold(1u64, |product, value| product.checked_mul(*value))
                    .ok_or_else(|| {
                        ExecutionError::SubmissionFailed(
                            "native workgroup thread count overflowed".into(),
                        )
                    })?;
                if threads > max_threads {
                    return Err(ExecutionError::SubmissionFailed(format!(
                        "native launch requests {threads} threads per workgroup, but the pipeline allows {max_threads}"
                    )));
                }
                let total_shared = request
                    .static_shared_bytes
                    .checked_add(request.dynamic_shared_bytes)
                    .ok_or_else(|| {
                        ExecutionError::SubmissionFailed(
                            "native shared memory size overflowed".into(),
                        )
                    })?;
                if total_shared > max_shared_bytes {
                    return Err(ExecutionError::SubmissionFailed(format!(
                        "native launch requests {total_shared} shared memory bytes ({} static + {} dynamic), but the device allows {max_shared_bytes}",
                        request.static_shared_bytes, request.dynamic_shared_bytes
                    )));
                }
                Some(validated)
            }
        };

        Ok(ValidatedLaunch::Active { grid, group })
    }
}
