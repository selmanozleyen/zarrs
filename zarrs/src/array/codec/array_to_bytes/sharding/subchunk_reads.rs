//! Group reads while retaining compact axes for orthogonal selections.
use std::num::NonZeroU64;
use std::sync::Arc;

use super::{
    ChunkGridTraits, ChunkShape, CodecError, Indexer, RegularBoundedChunkGrid, SubchunkIndices,
    group_indices_by_subchunk, ravel_indices,
};
use crate::array::{ArrayBytes, ArrayBytesTarget, DataType, FillValue, OrthogonalIndexer};
use zarrs_codec::{
    copy_fill_value_into, copy_fill_value_into_elements, decode_into_array_bytes_target,
    decode_into_array_bytes_target_elements,
};

pub(super) enum SubchunkRead {
    Elements(SubchunkIndices),
    Orthogonal {
        shape: ChunkShape,
        local: OrthogonalIndexer,
        output: OrthogonalIndexer,
        output_shape: Arc<[u64]>,
    },
}

impl SubchunkRead {
    pub(super) fn subchunk_shape(&self) -> &[NonZeroU64] {
        match self {
            Self::Elements(group) => &group.subchunk_shape,
            Self::Orthogonal { shape, .. } => shape,
        }
    }

    pub(super) fn local_indexer(&self) -> &dyn Indexer {
        match self {
            Self::Elements(group) => group,
            Self::Orthogonal { local, .. } => local,
        }
    }

    pub(super) fn into_output_positions(self) -> Positions {
        match self {
            Self::Elements(group) => Positions::Elements(group.positions),
            Self::Orthogonal {
                output,
                output_shape,
                ..
            } => Positions::Orthogonal(output, output_shape),
        }
    }
}

#[derive(Clone)]
pub(super) enum Positions {
    Elements(Vec<usize>),
    Orthogonal(OrthogonalIndexer, Arc<[u64]>),
}

impl Positions {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Elements(v) => v.len(),
            Self::Orthogonal(output, _) => usize::try_from(output.len()).unwrap(),
        }
    }

    pub(super) fn iter_output_runs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        match self {
            Self::Elements(v) => itertools::Either::Left(v.iter().map(|&i| (i, 1))),
            Self::Orthogonal(output, shape) => itertools::Either::Right(
                output
                    .iter_contiguous_linearised_indices(shape)
                    .expect("positions within output")
                    .map(|(i, n)| (usize::try_from(i).unwrap(), usize::try_from(n).unwrap())),
            ),
        }
    }

    pub(super) fn write_to_target(
        &self,
        data_type: &DataType,
        fill_value: &FillValue,
        bytes: Option<&ArrayBytes<'_>>,
        target: &mut ArrayBytesTarget<'_>,
    ) -> Result<(), CodecError> {
        if let Self::Orthogonal(output, shape) = self
            && let Some(subset) = output.as_array_subset()
            && let Some(view) = target.reshaped(shape)
        {
            // SAFETY: this is the only subview of the exclusively borrowed target.
            // It is dropped before the next group is written.
            let mut part = unsafe { view.subdivide(subset.to_array_subset()) }?;
            return match bytes {
                Some(bytes) => decode_into_array_bytes_target(data_type, bytes, &mut part),
                None => copy_fill_value_into(data_type, fill_value, &mut part),
            };
        }
        // Only a scattered output or incompatible layout requires explicit positions.
        let mut scattered;
        let positions = match self {
            Self::Elements(v) => v,
            Self::Orthogonal(..) => {
                scattered = Vec::with_capacity(self.len());
                scattered.extend(self.iter_output_runs().flat_map(|(i, n)| i..i + n));
                &scattered
            }
        };
        match bytes {
            Some(bytes) => {
                decode_into_array_bytes_target_elements(data_type, bytes, positions, target)
            }
            None => copy_fill_value_into_elements(data_type, fill_value, positions, target),
        }
    }
}

pub(super) fn group_reads_by_subchunk(
    grid: &RegularBoundedChunkGrid,
    subchunk_shape: &[NonZeroU64],
    indexer: &dyn Indexer,
) -> Result<impl ExactSizeIterator<Item = (u64, SubchunkRead)>, CodecError> {
    let Some(orthogonal) = indexer.as_orthogonal_indexer() else {
        return Ok(itertools::Either::Left(
            group_indices_by_subchunk(grid, subchunk_shape, indexer)?
                .into_iter()
                .map(|(i, group)| (i, SubchunkRead::Elements(group))),
        ));
    };
    let output_shape: Arc<[u64]> = orthogonal.output_shape().into();
    if orthogonal.len() != indexer.len() {
        return Err("orthogonal selection length differs from indexer".into());
    }
    let parts = grid.split_orthogonal_by_chunk(orthogonal)?;
    Ok(itertools::Either::Right(parts.map(
        move |(coord, local, output)| {
            let i = ravel_indices(&coord, grid.grid_shape()).expect("chunk in grid");
            let shape = grid
                .chunk_shape(&coord)
                .expect("matching dimensionality")
                .expect("chunk in grid");
            (
                i,
                SubchunkRead::Orthogonal {
                    shape,
                    local,
                    output,
                    output_shape: output_shape.clone(),
                },
            )
        },
    )))
}
