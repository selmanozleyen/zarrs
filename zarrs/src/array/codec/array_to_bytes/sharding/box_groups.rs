//! Box lists of a shard (see [`Indexer::as_array_subsets`]), grouped by subchunk.
//!
//! The pieces of every box in one subchunk are decoded together, as one box list of that
//! subchunk, and then copied run by run into their boxes of the output.

use std::collections::BTreeMap;
use std::sync::Arc;

use zarrs_codec::{
    ArrayBytes, ArrayBytesTarget, CodecError, InvalidNumberOfElementsError, copy_fill_value_into,
};

use super::shard_index_out_of_bounds;
use crate::array::chunk_grid::RegularBoundedChunkGrid;
use crate::array::iterators::ContiguousLinearisedIndices;
use crate::array::{
    ArrayShape, ArraySubset, ArraySubsetTraits, ChunkGridTraits, ChunkShape, DataType, FillValue,
    Indexer, ravel_indices,
};

/// A box of a box list, and where its elements start in the output.
struct BoxOutput {
    shape: ArrayShape,
    offset: u64,
}

/// A piece of a box that lies in one subchunk, relative to the start of its box.
struct BoxPiece {
    box_index: usize,
    in_box: ArraySubset,
}

/// The pieces of a box list in one subchunk, in box order.
pub(super) struct SubchunkBoxes {
    /// The index of the subchunk in the shard index.
    pub(super) subchunk_index: usize,
    /// The shape of the subchunk, clipped to the shard shape.
    pub(super) subchunk_shape: ChunkShape,
    /// The pieces relative to the subchunk, in the order of `pieces`: the indexer of the
    /// subchunk's decode. One piece is an [`ArraySubset`], so it takes the subset paths.
    pub(super) indexer: Arc<dyn Indexer>,
    pieces: Vec<BoxPiece>,
}

impl SubchunkBoxes {
    /// Copy `decoded`, the elements of the pieces in order, into the boxes of `box_targets`, or
    /// the fill value if [`None`].
    fn copy_into(
        &self,
        decoded: Option<&ArrayBytes>,
        box_targets: &[ArrayBytesTarget<'_>],
        data_type: &DataType,
        fill_value: &FillValue,
    ) -> Result<(), CodecError> {
        let num_elements = self.indexer.len();
        if let Some(decoded) = decoded {
            decoded.validate(num_elements, data_type)?;
        }
        let mut start = 0;
        for piece in &self.pieces {
            // SAFETY: the pieces of a box are in distinct subchunks, so disjoint, and the boxes'
            // output segments are disjoint (boxes may overlap in the shard, e.g. a repeated
            // index, but not in the output).
            let mut target =
                unsafe { box_targets[piece.box_index].subdivide(piece.in_box.clone()) }?;
            if let Some(decoded) = decoded {
                let end = start + target.num_elements();
                let run = ContiguousLinearisedIndices::new(&[start..end], &[num_elements])?;
                decoded.extract_runs_into(&run, &mut target)?;
                start = end;
            } else {
                copy_fill_value_into(data_type, fill_value, &mut target)?;
            }
        }
        Ok(())
    }
}

/// A box list indexer of a shard, grouped by subchunk.
pub(super) struct BoxGroups {
    boxes: Vec<BoxOutput>,
    /// The subchunks the boxes meet, in shard index order.
    pub(super) groups: Vec<SubchunkBoxes>,
    /// The number of elements of the box list.
    pub(super) len: u64,
}

impl BoxGroups {
    /// Group the boxes of a box list of `len` elements by subchunk.
    ///
    /// # Errors
    /// Returns an error if a box is out of bounds of the shard, or the boxes do not have `len`
    /// elements: the boxes of a custom indexer are not trusted.
    pub(super) fn new(
        subchunk_grid: &RegularBoundedChunkGrid,
        boxes: &[&dyn ArraySubsetTraits],
        len: u64,
    ) -> Result<Self, CodecError> {
        let out_of_bounds = || CodecError::Other("indexer box out of bounds of shard".to_string());
        let mut groups: BTreeMap<u64, (ChunkShape, Vec<ArraySubset>, Vec<BoxPiece>)> =
            BTreeMap::new();
        let mut outputs = Vec::with_capacity(boxes.len());
        let mut offset = 0u64;
        for (box_index, &subset) in boxes.iter().enumerate() {
            subset.validate(subchunk_grid.array_shape())?;
            let num_elements = subset.num_elements();
            outputs.push(BoxOutput {
                shape: subset.shape().into_owned(),
                offset,
            });
            offset = offset
                .checked_add(num_elements)
                .ok_or_else(|| CodecError::Other("box list length overflows u64".to_string()))?;
            if num_elements == 0 {
                continue;
            }
            let start = subset.start();
            let chunks = subchunk_grid
                .chunks_in_array_subset(subset)?
                .ok_or_else(out_of_bounds)?;
            for chunk_indices in &chunks.indices() {
                let chunk_subset = subchunk_grid
                    .subset(&chunk_indices)?
                    .ok_or_else(out_of_bounds)?;
                let overlap = subset.overlap(&chunk_subset)?;
                let subchunk_index = ravel_indices(&chunk_indices, subchunk_grid.grid_shape())
                    .ok_or_else(out_of_bounds)?;
                let (_, local, pieces) = match groups.entry(subchunk_index) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => entry.insert((
                        chunk_subset.chunk_shape().ok_or_else(out_of_bounds)?,
                        Vec::new(),
                        Vec::new(),
                    )),
                };
                local.push(overlap.relative_to(chunk_subset.start())?);
                pieces.push(BoxPiece {
                    box_index,
                    in_box: overlap.relative_to(&start)?,
                });
            }
        }
        if offset != len {
            return Err(InvalidNumberOfElementsError::new(offset, len).into());
        }
        let groups = groups
            .into_iter()
            .map(|(subchunk_index, (subchunk_shape, mut local, pieces))| {
                let indexer: Arc<dyn Indexer> = match local.len() {
                    1 => Arc::new(local.pop().expect("one piece")),
                    _ => Arc::new(local),
                };
                Ok(SubchunkBoxes {
                    subchunk_index: usize::try_from(subchunk_index)
                        .map_err(|_| shard_index_out_of_bounds())?,
                    subchunk_shape,
                    indexer,
                    pieces,
                })
            })
            .collect::<Result<_, CodecError>>()?;
        Ok(Self {
            boxes: outputs,
            groups,
            len,
        })
    }

    /// Copy the decoded box list of each group (the fill value for [`None`]) into `output`, a
    /// target of the box list with the shape `[len]`.
    pub(super) fn copy_into(
        &self,
        decoded: &[Option<ArrayBytes<'_>>],
        output: &mut ArrayBytesTarget<'_>,
        data_type: &DataType,
        fill_value: &FillValue,
    ) -> Result<(), CodecError> {
        // Every group is copied or filled, so `output` is initialised once this returns `Ok`.
        if decoded.len() != self.groups.len() {
            return Err(CodecError::Other(format!(
                "expected {} decoded subchunks, got {}",
                self.groups.len(),
                decoded.len()
            )));
        }
        let box_targets = self
            .boxes
            .iter()
            .map(|box_output| {
                let box_len = box_output.shape.iter().product::<u64>();
                let segment =
                    ArraySubset::new_with_ranges(&[box_output.offset..box_output.offset + box_len]);
                // SAFETY: the output segments of the boxes are disjoint, and borrow `output`.
                let mut target = unsafe { output.subdivide(segment) }?;
                if target.reshape_in_place(&box_output.shape) {
                    Ok(target)
                } else {
                    Err(CodecError::Other(
                        "cannot reshape an output segment to its box".to_string(),
                    ))
                }
            })
            .collect::<Result<Vec<_>, CodecError>>()?;
        for (group, decoded) in std::iter::zip(&self.groups, decoded) {
            group.copy_into(decoded.as_ref(), &box_targets, data_type, fill_value)?;
        }
        Ok(())
    }
}
