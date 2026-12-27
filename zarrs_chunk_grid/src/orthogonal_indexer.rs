//! Orthogonal indexing of arrays and chunks.

use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools as _;

use crate::indexer::checked_num_elements;
use crate::{
    ArrayIndices, ArraySubset, ArraySubsetTraits, Indexer, IndexerError, IndexerIterator,
    ravel_indices,
};

/// A shared vector of axis indices, optionally restricted to one chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthogonalIndices {
    values: Arc<Vec<u64>>,
    positions: Range<usize>,
    origin: u64,
}

impl From<Arc<Vec<u64>>> for OrthogonalIndices {
    fn from(values: Arc<Vec<u64>>) -> Self {
        Self {
            positions: 0..values.len(),
            values,
            origin: 0,
        }
    }
}

impl From<Vec<u64>> for OrthogonalIndices {
    fn from(values: Vec<u64>) -> Self {
        Arc::new(values).into()
    }
}

impl<const N: usize> From<[u64; N]> for OrthogonalIndices {
    fn from(values: [u64; N]) -> Self {
        Vec::from(values).into()
    }
}

impl FromIterator<u64> for OrthogonalIndices {
    fn from_iter<T: IntoIterator<Item = u64>>(values: T) -> Self {
        values.into_iter().collect::<Vec<_>>().into()
    }
}

impl OrthogonalIndices {
    /// Iterate over the coordinates relative to the current origin.
    #[must_use]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u64> + Clone + '_ {
        self.values[self.positions.clone()]
            .iter()
            .map(|&i| i - self.origin)
    }

    /// Group by chunk, retaining a shared window for each uninterrupted visit.
    /// Each tuple holds the chunk number, local indices and positions in this axis.
    #[must_use]
    pub fn split_by_chunk(
        &self,
        extent: std::num::NonZeroU64,
    ) -> Vec<(u64, OrthogonalIndex, OrthogonalIndex)> {
        use OrthogonalIndex::{Indices, Range};
        use std::collections::BTreeMap;
        let extent = extent.get();
        let values = &self.values[self.positions.clone()];
        let mut groups = BTreeMap::<u64, Vec<std::ops::Range<usize>>>::new();
        let mut start = 0;
        while start < values.len() {
            let chunk = (values[start] - self.origin) / extent;
            let origin = self.origin + chunk * extent;
            let bounds = origin..=origin.saturating_add(extent - 1);
            let len = values[start..]
                .iter()
                .position(|v| !bounds.contains(v))
                .unwrap_or(values.len() - start);
            groups.entry(chunk).or_default().push(start..start + len);
            start += len;
        }
        groups
            .into_iter()
            .map(|(chunk, runs)| {
                let origin = self.origin + chunk * extent;
                if let [run] = runs.as_slice() {
                    let base = self.positions.start;
                    let local = Self {
                        values: Arc::clone(&self.values),
                        positions: base + run.start..base + run.end,
                        origin,
                    };
                    (
                        chunk,
                        Indices(local),
                        Range(run.start as u64..run.end as u64),
                    )
                } else {
                    let (local, output): (Vec<_>, Vec<_>) = runs
                        .into_iter()
                        .flatten()
                        .map(|p| (values[p] - origin, p as u64))
                        .unzip();
                    (chunk, Indices(local.into()), Indices(output.into()))
                }
            })
            .collect()
    }
}

/// The selection along one dimension of an [`OrthogonalIndexer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrthogonalIndex {
    /// A half-open range with unit step.
    Range(Range<u64>),
    /// Explicit indices in output order. Repetitions are permitted.
    Indices(OrthogonalIndices),
}

impl OrthogonalIndex {
    fn selection_len(&self) -> u64 {
        match self {
            Self::Range(range) => range.end.saturating_sub(range.start),
            Self::Indices(indices) => indices.positions.len() as u64,
        }
    }

    /// Return the exact interval only when the output preserves every element once in order.
    fn as_range(&self) -> Option<Range<u64>> {
        match self {
            Self::Range(range) => Some(range.clone()),
            Self::Indices(indices) => {
                let start = indices.iter().next().unwrap_or(0);
                let end = start.checked_add(self.selection_len())?;
                indices.iter().eq(start..end).then_some(start..end)
            }
        }
    }

    fn index_at(&self, position: u64) -> u64 {
        match self {
            Self::Range(range) => range.start + position,
            Self::Indices(indices) => {
                indices.values[indices.positions.start + usize::try_from(position).unwrap()]
                    - indices.origin
            }
        }
    }
}

/// An indexer selecting the Cartesian product of independent per-dimension selections.
///
/// Dimensions are retained, including dimensions selecting a single element.
/// Elements are visited in C order of the output, preserving the order and
/// multiplicity of the indices along each dimension.
///
/// ```
/// use zarrs_chunk_grid::{Indexer, OrthogonalIndex, OrthogonalIndexer};
/// let indexer = OrthogonalIndexer::new([
///     OrthogonalIndex::Range(1..3),
///     OrthogonalIndex::Indices([3, 0, 3].into()),
/// ]);
/// assert_eq!(indexer.output_shape(), [2, 3]);
/// assert_eq!(indexer.iter_linearised_indices(&[3, 4])?.collect::<Vec<_>>(), [7, 4, 7, 11, 8, 11]);
/// # Ok::<_, zarrs_chunk_grid::IndexerError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthogonalIndexer {
    indices: Arc<[OrthogonalIndex]>,
    subset: Option<Arc<ArraySubset>>,
}

impl OrthogonalIndexer {
    /// Create an indexer with one selection per array dimension.
    #[must_use]
    pub fn new(indices: impl Into<Arc<[OrthogonalIndex]>>) -> Self {
        let indices = indices.into();
        let subset = indices
            .iter()
            .try_fold(ArraySubset::default(), |mut subset, axis| {
                let range = axis.as_range()?;
                subset.start.push(range.start);
                subset.shape.push(range.end.saturating_sub(range.start));
                Some(subset)
            })
            .map(Arc::new);
        Self { indices, subset }
    }

    /// The selections in array dimension order.
    #[must_use]
    pub fn indices(&self) -> &[OrthogonalIndex] {
        &self.indices
    }

    fn iter_coordinates(&self, shape: &[u64]) -> impl Iterator<Item = ArrayIndices> + use<> {
        let axes = self.indices.clone();
        ArraySubset::new_with_shape(shape)
            .indices()
            .into_iter()
            .map(move |mut point| {
                for (i, axis) in point.iter_mut().zip(axes.iter()) {
                    *i = axis.index_at(*i);
                }
                point
            })
    }
}

impl Indexer for OrthogonalIndexer {
    fn dimensionality(&self) -> usize {
        self.indices.len()
    }

    fn len(&self) -> u64 {
        self.indices
            .iter()
            .map(OrthogonalIndex::selection_len)
            .fold(1, u64::saturating_mul)
    }

    fn output_shape(&self) -> Vec<u64> {
        self.indices
            .iter()
            .map(OrthogonalIndex::selection_len)
            .collect()
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        if self.dimensionality() != array_shape.len() {
            return Err(IndexerError::new_incompatible_dimensionality(
                self.dimensionality(),
                array_shape.len(),
            ));
        }
        let shape: ArrayIndices = self
            .indices
            .iter()
            .map(OrthogonalIndex::selection_len)
            .collect();
        let len = checked_num_elements(&shape).ok_or(IndexerError::LengthOverflow)?;
        if len == 0 {
            return Ok(());
        }
        for (dim, (axis, &size)) in self.indices.iter().zip(array_shape).enumerate() {
            let invalid = match axis {
                OrthogonalIndex::Range(range) => (range.end > size).then(|| range.end - 1),
                OrthogonalIndex::Indices(indices) => indices.iter().find(|&i| i >= size),
            };
            if let Some(i) = invalid {
                let mut point: Vec<_> = self.indices.iter().map(|axis| axis.index_at(0)).collect();
                point[dim] = i;
                return Err(IndexerError::new_oob(point, array_shape.to_vec()));
            }
        }
        Ok(())
    }

    fn as_array_subset(&self) -> Option<&dyn ArraySubsetTraits> {
        self.subset
            .as_deref()
            .map(|subset| subset as &dyn ArraySubsetTraits)
    }

    fn as_orthogonal_indexer(&self) -> Option<&OrthogonalIndexer> {
        Some(self)
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        Box::new(self.iter_coordinates(&self.output_shape()))
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        Ok(Box::new(
            self.iter_contiguous_linearised_indices(array_shape)?
                .flat_map(|(start, len)| (0..len).map(move |offset| start + offset)),
        ))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        if let Some(subset) = self.subset.as_deref() {
            return subset.iter_contiguous_linearised_indices(array_shape);
        }
        self.validate(array_shape)?;
        let mut shape = self.output_shape();
        if shape.contains(&0) {
            return Ok(Box::new(std::iter::empty()));
        }
        checked_num_elements(array_shape).ok_or(IndexerError::LengthOverflow)?;
        // Visit just the first coordinate of each contiguous trailing rectangle.
        let mut width = 1;
        for ((axis, count), &size) in self.indices.iter().zip(&mut shape).zip(array_shape).rev() {
            if !matches!(axis, OrthogonalIndex::Range(_)) {
                break;
            }
            width *= *count;
            *count = 1;
            if axis.selection_len() != size {
                break;
            }
        }
        let array_shape = array_shape.to_vec();
        let runs = self.iter_coordinates(&shape).map(move |point| {
            (
                ravel_indices(&point, &array_shape).expect("validated indices"),
                width,
            )
        });
        Ok(Box::new(runs.coalesce(|(start, len), next| {
            if start + len == next.0 {
                Ok((start, len + next.1))
            } else {
                Err(((start, len), next))
            }
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::OrthogonalIndex::{Indices, Range};
    use super::*;

    #[test]
    fn uninterrupted_visits_share_the_source_even_when_unsorted() {
        let values = Arc::new(vec![5, 1, 3, 1028, 1026, 1026]);
        let input = OrthogonalIndices::from(Arc::clone(&values));
        let parts = input.split_by_chunk(1024.try_into().unwrap());
        assert_eq!(parts.len(), 2);
        for (i, (_, local, output)) in parts.iter().enumerate() {
            let Indices(view) = local else { panic!() };
            assert!(Arc::ptr_eq(&values, &view.values));
            assert_eq!(output, &Range(3 * i as u64..3 * i as u64 + 3));
            assert!(view.iter().eq([[5, 1, 3], [4, 2, 2]][i]));
        }
        let Indices(second) = &parts[1].1 else {
            panic!()
        };
        let nested = second.split_by_chunk(3.try_into().unwrap());
        let Indices(view) = &nested[0].1 else {
            panic!()
        };
        assert!(Arc::ptr_eq(&values, &view.values));
        assert!(view.iter().eq([2, 2]));
        assert_eq!(nested[0].2, Range(1..3));
        assert_eq!(nested[1].1.index_at(0), 1);
    }

    #[test]
    fn only_revisited_chunks_need_explicit_output_positions() {
        let values = Arc::new(vec![5, 1, 1028, 1026, 3]);
        let parts =
            OrthogonalIndices::from(Arc::clone(&values)).split_by_chunk(1024.try_into().unwrap());
        let (0, Indices(local), Indices(output)) = &parts[0] else {
            panic!()
        };
        assert!(local.iter().eq([5, 1, 3]));
        assert!(output.iter().eq([0, 1, 4]));
        let (1, Indices(view), output) = &parts[1] else {
            panic!()
        };
        assert!(Arc::ptr_eq(&values, &view.values));
        assert_eq!(output, &Range(2..4));
    }

    #[test]
    fn trait_object_preserves_axes() {
        let cols = Arc::new(vec![3, 1, 3]);
        let selection = OrthogonalIndexer::new([Range(0..4), Indices(Arc::clone(&cols).into())]);
        let indexer: &dyn Indexer = &&selection;
        let Indices(view) = &indexer.as_orthogonal_indexer().unwrap().indices()[1] else {
            panic!("expected column indices");
        };
        assert!(Arc::ptr_eq(&cols, &view.values));
        assert!(indexer.as_array_subset().is_none());
        let rectangle = OrthogonalIndexer::new([Range(1..4), Range(0..2)]);
        let subset = rectangle.as_array_subset().unwrap();
        assert_eq!(subset.start().as_ref(), [1, 0]);
        assert_eq!(subset.shape().as_ref(), [3, 2]);
        assert!(
            ArraySubset::new_with_shape([4, 4])
                .as_orthogonal_indexer()
                .is_none()
        );
    }

    #[test]
    fn two_index_vectors() {
        let corners = OrthogonalIndexer::new([Indices([1, 4].into()), Indices([2, 5].into())]);
        let indexer: &dyn Indexer = &corners;
        assert!(indexer.as_array_subset().is_none());
        assert_eq!(indexer.as_orthogonal_indexer(), Some(&corners));
        assert_eq!(indexer.output_shape(), [2, 2]);
        assert_eq!(
            indexer
                .iter_linearised_indices(&[6, 6])
                .unwrap()
                .collect::<Vec<_>>(),
            [8, 11, 26, 29]
        );

        let reversed = OrthogonalIndexer::new([Indices([1, 2].into()), Indices([4, 2].into())]);
        assert!(reversed.as_array_subset().is_none());
        assert_eq!(
            reversed
                .iter_linearised_indices(&[6, 6])
                .unwrap()
                .collect::<Vec<_>>(),
            [10, 8, 16, 14]
        );
        let block = OrthogonalIndexer::new([Indices([1, 2].into()), Indices([4, 5].into())]);
        let subset = block.as_array_subset().unwrap();
        assert_eq!(subset.start().as_ref(), [1, 4]);
        assert_eq!(subset.shape().as_ref(), [2, 2]);
        for indices in [[2, 1], [1, 1]] {
            let reordered = OrthogonalIndexer::new([Indices(indices.into())]);
            assert!(reordered.as_array_subset().is_none());
        }
    }

    #[test]
    fn orthogonal_runs() {
        let selection =
            OrthogonalIndexer::new([Indices([2, 0, 1, 1].into()), Range(0..3), Range(0..2)]);
        assert_eq!(
            selection
                .iter_contiguous_linearised_indices(&[3, 3, 2])
                .unwrap()
                .collect::<Vec<_>>(),
            [(12, 6), (0, 12), (6, 6)]
        );
        let selection = OrthogonalIndexer::new([
            Indices([2, 0].into()),
            Indices([1, 2, 1].into()),
            Range(1..3),
        ]);
        let shape = [3, 3, 4];
        let expected = [29, 30, 33, 34, 29, 30, 5, 6, 9, 10, 5, 6];
        assert_eq!(
            selection
                .iter_linearised_indices(&shape)
                .unwrap()
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            selection
                .iter_indices()
                .map(|point| ravel_indices(&point, &shape).unwrap())
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn final_offset_can_equal_u64_max() {
        let n = 1u64 << 63;
        let last = OrthogonalIndexer::new([Range(1..2), Range(n - 1..n)]);
        assert!(
            last.iter_linearised_indices(&[2, n])
                .unwrap()
                .eq([u64::MAX])
        );
    }

    #[test]
    fn scalar_empty_and_invalid() {
        let scalar = OrthogonalIndexer::new([]);
        assert_eq!(
            scalar
                .iter_linearised_indices(&[])
                .unwrap()
                .collect::<Vec<_>>(),
            [0]
        );
        let empty = OrthogonalIndexer::new([Range(0..u64::MAX), Indices([].into())]);
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.iter_linearised_indices(&[0, 0]).unwrap().count(), 0);
        assert!(empty.validate(&[1]).is_err());
        let indexer = OrthogonalIndexer::new([Range(1..3), Indices([2, 0].into())]);
        assert!(indexer.validate(&[3, 2]).is_err());
        assert!(indexer.validate(&[2, 3]).is_err());
        assert!(indexer.validate(&[3, 3]).is_ok());
        let huge = OrthogonalIndexer::new([Range(0..u64::MAX), Range(0..2)]);
        assert!(matches!(
            huge.validate(&[u64::MAX, 2]),
            Err(IndexerError::LengthOverflow)
        ));
    }
}
