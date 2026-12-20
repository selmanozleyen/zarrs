//! An indexer of the outer product of per-axis runs.

use std::ops::Range;

use crate::{ArrayIndices, Indexer, IndexerError, IndexerIterator};

/// The outer product of per-axis runs of indices, in C order.
///
/// Axis `d` selects the indices of `runs[d]`, run after run in the order given, and the indexer selects every
/// combination of them. One run per axis is an array subset; a run per index is an orthogonal (outer) index list.
/// The output shape has the number of indices each axis selects.
#[derive(Clone, Debug)]
pub struct OrthogonalIndexer {
    runs: Vec<Vec<Range<u64>>>,
}

impl OrthogonalIndexer {
    /// Create an indexer of the outer product of `runs`, one list of runs per axis.
    #[must_use]
    pub fn new(runs: Vec<Vec<Range<u64>>>) -> Self {
        Self { runs }
    }

    /// The runs of each axis.
    #[must_use]
    pub fn runs(&self) -> &[Vec<Range<u64>>] {
        &self.runs
    }

    /// Every index of each axis but the last, in order.
    fn outer_positions(&self) -> Vec<Vec<u64>> {
        let outer = self.runs.len().saturating_sub(1);
        self.runs[..outer]
            .iter()
            .map(|runs| runs.iter().flat_map(Clone::clone).collect())
            .collect()
    }
}

/// Every combination of `positions`, one per axis, in C order.
fn product(positions: Vec<Vec<u64>>) -> impl Iterator<Item = Vec<u64>> + Send + Sync {
    let total: usize = positions.iter().map(Vec::len).product();
    (0..total).map(move |mut i| {
        let mut indices = vec![0; positions.len()];
        for (axis, axis_positions) in positions.iter().enumerate().rev() {
            indices[axis] = axis_positions[i % axis_positions.len()];
            i /= axis_positions.len();
        }
        indices
    })
}

impl Indexer for OrthogonalIndexer {
    fn dimensionality(&self) -> usize {
        self.runs.len()
    }

    fn len(&self) -> u64 {
        self.output_shape()
            .iter()
            .try_fold(1u64, |len, &n| len.checked_mul(n))
            .unwrap_or(u64::MAX)
    }

    fn output_shape(&self) -> Vec<u64> {
        self.runs
            .iter()
            .map(|runs| runs.iter().map(|r| r.end.saturating_sub(r.start)).sum())
            .collect()
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        let positions = self
            .runs
            .iter()
            .map(|runs| runs.iter().flat_map(Clone::clone).collect())
            .collect();
        Box::new(product(positions).map(|indices| ArrayIndices::from(&indices[..])))
    }

    fn iter_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        let runs = self.iter_contiguous_linearised_indices(array_shape)?;
        Ok(Box::new(runs.flat_map(|(start, len)| start..start + len)))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        self.validate(array_shape)?;
        let Some(last) = self.runs.last().cloned() else {
            return Ok(Box::new(std::iter::empty()));
        };
        let shape = array_shape.to_vec();
        let mut runs = product(self.outer_positions()).flat_map(move |outer| {
            let row = outer
                .iter()
                .zip(&shape)
                .fold(0u64, |row, (&i, &n)| row * n + i)
                * shape[shape.len() - 1];
            last.clone()
                .into_iter()
                .filter(|r| r.end > r.start)
                .map(move |r| (row + r.start, r.end - r.start))
        });
        // Runs that touch in the array are one run, so a selection of whole trailing axes copies as one.
        let mut pending = runs.next();
        Ok(Box::new(std::iter::from_fn(move || {
            let (start, mut len) = pending?;
            pending = None;
            for (next_start, next_len) in runs.by_ref() {
                if next_start == start + len {
                    len += next_len;
                } else {
                    pending = Some((next_start, next_len));
                    break;
                }
            }
            Some((start, len))
        })))
    }

    fn validate(&self, array_shape: &[u64]) -> Result<(), IndexerError> {
        if self.runs.len() != array_shape.len() {
            return Err(IndexerError::new_incompatible_dimensionality(
                self.runs.len(),
                array_shape.len(),
            ));
        }
        for (axis, (runs, &n)) in self.runs.iter().zip(array_shape).enumerate() {
            if let Some(bad) = runs.iter().find(|r| r.start > r.end || r.end > n) {
                let mut end = array_shape.to_vec();
                end[axis] = bad.end;
                return Err(IndexerError::new_oob(end, array_shape.to_vec()));
            }
        }
        self.output_shape()
            .iter()
            .try_fold(1u64, |len, &n| len.checked_mul(n))
            .ok_or(IndexerError::LengthOverflow)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArraySubset;

    #[test]
    fn orthogonal_matches_its_product() {
        let shape = [6u64, 7, 5];
        let indexer =
            OrthogonalIndexer::new(vec![vec![4..6, 0..1], vec![0..7], vec![1..2, 3..5, 0..1]]);
        assert_eq!(indexer.output_shape(), vec![3, 7, 4]);
        assert_eq!(indexer.len(), 84);
        let indices: Vec<Vec<u64>> = indexer.iter_indices().map(|i| i.to_vec()).collect();
        let mut expected = Vec::new();
        for i in [4, 5, 0] {
            for j in 0..7 {
                for k in [1, 3, 4, 0] {
                    expected.push(vec![i, j, k]);
                }
            }
        }
        assert_eq!(indices, expected);
        let linear: Vec<u64> = indexer.iter_linearised_indices(&shape).unwrap().collect();
        let expected_linear: Vec<u64> = expected
            .iter()
            .map(|ix| (ix[0] * 7 + ix[1]) * 5 + ix[2])
            .collect();
        assert_eq!(linear, expected_linear);
        // Contiguous runs cover exactly the same elements, and merge across whole trailing axes.
        let runs: Vec<(u64, u64)> = indexer
            .iter_contiguous_linearised_indices(&shape)
            .unwrap()
            .collect();
        let flat: Vec<u64> = runs.iter().flat_map(|&(s, n)| s..s + n).collect();
        assert_eq!(flat, expected_linear);
        let whole_rows = OrthogonalIndexer::new(vec![vec![1..3], vec![0..7], vec![0..5]]);
        let runs: Vec<_> = whole_rows
            .iter_contiguous_linearised_indices(&shape)
            .unwrap()
            .collect();
        assert_eq!(runs, vec![(35, 70)]);
        let subset = ArraySubset::new_with_ranges(&[1..3, 0..7, 0..5]);
        assert_eq!(
            runs,
            subset
                .contiguous_linearised_indices(&shape)
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>()
        );
        assert!(
            OrthogonalIndexer::new(vec![vec![0..7], vec![0..1], vec![0..1]])
                .validate(&shape)
                .is_err()
        );
        assert!(
            OrthogonalIndexer::new(vec![vec![0..1], vec![0..1]])
                .validate(&shape)
                .is_err()
        );
    }
}
