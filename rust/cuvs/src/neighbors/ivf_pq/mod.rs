/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
//! IVF-PQ: an inverted-file index that product-quantizes the vectors. Like
//! IVF-Flat it partitions the dataset into `n_lists` clusters and scans the
//! `n_probes` closest at query time, but compresses each vector into `pq_dim`
//! codes of `pq_bits` bits — much smaller, slightly less accurate.
//!
//! Build an [`Index`] from a dataset, then [`search`](Index::search) it with
//! device-resident queries and output buffers. Tensors are borrowed through the
//! `AsDlTensor` / `AsDlTensorMut` traits; see the [`dlpack`](crate::dlpack)
//! module for the tensor model and `examples/cagra.rs` for the same build/search
//! workflow.

mod index;
mod params;

pub use index::Index;
pub use params::{IndexParams, SearchParams};

use crate::dlpack::DLPackError;
use crate::error::LibraryError;

/// Strategy for creating PQ codebooks.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum CodebookGen {
    /// One codebook per PQ subspace.
    PerSubspace,
    /// One codebook per IVF cluster.
    PerCluster,
}

impl From<CodebookGen> for ffi::cuvsIvfPqCodebookGen {
    fn from(v: CodebookGen) -> Self {
        match v {
            CodebookGen::PerSubspace => Self::CUVS_IVF_PQ_CODEBOOK_GEN_PER_SUBSPACE,
            CodebookGen::PerCluster => Self::CUVS_IVF_PQ_CODEBOOK_GEN_PER_CLUSTER,
        }
    }
}

impl From<ffi::cuvsIvfPqCodebookGen> for CodebookGen {
    fn from(v: ffi::cuvsIvfPqCodebookGen) -> Self {
        match v {
            ffi::cuvsIvfPqCodebookGen::CUVS_IVF_PQ_CODEBOOK_GEN_PER_SUBSPACE => Self::PerSubspace,
            ffi::cuvsIvfPqCodebookGen::CUVS_IVF_PQ_CODEBOOK_GEN_PER_CLUSTER => Self::PerCluster,
        }
    }
}

/// Memory layout of the IVF-PQ list data.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum ListLayout {
    /// Codes stored contiguously, one vector's codes after another.
    Flat,
    /// Codes interleaved for optimized search performance (the default).
    Interleaved,
}

impl From<ListLayout> for ffi::cuvsIvfPqListLayout {
    fn from(v: ListLayout) -> Self {
        match v {
            ListLayout::Flat => Self::CUVS_IVF_PQ_LIST_LAYOUT_FLAT,
            ListLayout::Interleaved => Self::CUVS_IVF_PQ_LIST_LAYOUT_INTERLEAVED,
        }
    }
}

impl From<ffi::cuvsIvfPqListLayout> for ListLayout {
    fn from(v: ffi::cuvsIvfPqListLayout) -> Self {
        match v {
            ffi::cuvsIvfPqListLayout::CUVS_IVF_PQ_LIST_LAYOUT_FLAT => Self::Flat,
            ffi::cuvsIvfPqListLayout::CUVS_IVF_PQ_LIST_LAYOUT_INTERLEAVED => Self::Interleaved,
        }
    }
}

/// The kernel that PQ-encodes the vectors in `transform`.
///
/// The alternatives to `Baseline` need a per-subspace codebook, `pq_bits == 8` and a GPU of
/// compute capability 8.0 or newer. `Simt` also needs `pq_len` in [1, 32]; `Tensor` and
/// `Tensor3` need `pq_len` to be one of 8, 16, 24 or 32. `build` fails if the index cannot use
/// the requested backend.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeBackend {
    /// The default: one sub-warp per vector, CUDA cores.
    Baseline,
    /// CUDA cores with the codebook of a subspace staged in shared memory. The codes are those of
    /// `Baseline`, except for exact distance ties.
    Simt,
    /// TF32 tensor cores, one pass. Fastest, but about 0.05% of the codes differ from `Baseline`,
    /// because the distances are computed with TF32 precision.
    Tensor,
    /// TF32 tensor cores with a three-pass split: close to FP32 accuracy, a bit slower than
    /// `Tensor`.
    Tensor3,
}

impl From<EncodeBackend> for ffi::cuvsIvfPqEncodeBackend {
    fn from(v: EncodeBackend) -> Self {
        match v {
            EncodeBackend::Baseline => Self::CUVS_IVF_PQ_ENCODE_BACKEND_BASELINE,
            EncodeBackend::Simt => Self::CUVS_IVF_PQ_ENCODE_BACKEND_SIMT,
            EncodeBackend::Tensor => Self::CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR,
            EncodeBackend::Tensor3 => Self::CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR3,
        }
    }
}

impl From<ffi::cuvsIvfPqEncodeBackend> for EncodeBackend {
    fn from(v: ffi::cuvsIvfPqEncodeBackend) -> Self {
        match v {
            ffi::cuvsIvfPqEncodeBackend::CUVS_IVF_PQ_ENCODE_BACKEND_BASELINE => Self::Baseline,
            ffi::cuvsIvfPqEncodeBackend::CUVS_IVF_PQ_ENCODE_BACKEND_SIMT => Self::Simt,
            ffi::cuvsIvfPqEncodeBackend::CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR => Self::Tensor,
            ffi::cuvsIvfPqEncodeBackend::CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR3 => Self::Tensor3,
        }
    }
}

/// Lookup-table dtype used during IVF-PQ search.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum LutDType {
    /// 32-bit floating-point lookup tables.
    F32,
    /// 16-bit floating-point lookup tables.
    F16,
    /// 8-bit unsigned lookup tables.
    U8,
}

impl From<LutDType> for ffi::cudaDataType_t {
    fn from(v: LutDType) -> Self {
        match v {
            LutDType::F32 => Self::CUDA_R_32F,
            LutDType::F16 => Self::CUDA_R_16F,
            LutDType::U8 => Self::CUDA_R_8U,
        }
    }
}

/// Accumulator dtype used for internal IVF-PQ distance computation.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum InternalDistanceDType {
    /// 32-bit floating-point accumulators.
    F32,
    /// 16-bit floating-point accumulators.
    F16,
}

impl From<InternalDistanceDType> for ffi::cudaDataType_t {
    fn from(v: InternalDistanceDType) -> Self {
        match v {
            InternalDistanceDType::F32 => Self::CUDA_R_32F,
            InternalDistanceDType::F16 => Self::CUDA_R_16F,
        }
    }
}

/// Error type for IVF-PQ operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IvfPqError {
    /// The cuVS C library reported a failure.
    #[error(transparent)]
    Library(#[from] LibraryError),
    /// Tensor conversion into DLPack metadata failed.
    #[error(transparent)]
    DLPack(#[from] DLPackError),
    /// A parameter value failed validation.
    #[error("invalid parameter: {0}")]
    Validation(String),
}
