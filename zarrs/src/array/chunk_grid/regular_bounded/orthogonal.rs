use std::sync::Arc;

use zarrs_chunk_grid::{
    ArrayIndices, ArraySubset, Indexer, IndexerError, OrthogonalIndex, OrthogonalIndexer,
};

use super::RegularBoundedChunkGrid;

/// (chunk coordinate, chunk-local selection, output selection) on one axis.
type AxisPart = (u64, OrthogonalIndex, OrthogonalIndex);

fn split_axis_by_chunk(axis: &OrthogonalIndex, extent: std::num::NonZeroU64) -> Vec<AxisPart> {
    use OrthogonalIndex::{Indices, Range};
    match axis {
        Range(range) => {
            let extent = extent.get();
            (range.start / extent..range.end.div_ceil(extent))
                .map(|chunk| {
                    let origin = chunk * extent;
                    let start = range.start.max(origin);
                    let end = range.end.min(origin.saturating_add(extent));
                    (
                        chunk,
                        Range(start - origin..end - origin),
                        Range(start - range.start..end - range.start),
                    )
                })
                .collect()
        }
        Indices(indices) => indices.split_by_chunk(extent),
    }
}

impl RegularBoundedChunkGrid {
    /// Split each dimension once, then form the product of touched chunks.
    /// Each chunk has one local indexer and a matching output indexer.
    pub(crate) fn split_orthogonal_by_chunk(
        &self,
        indexer: &OrthogonalIndexer,
    ) -> Result<
        impl ExactSizeIterator<Item = (ArrayIndices, OrthogonalIndexer, OrthogonalIndexer)> + use<>,
        IndexerError,
    > {
        indexer.validate(&self.array_shape)?;
        if indexer.is_empty() {
            return Ok(itertools::Either::Left(std::iter::empty()));
        }
        let axes = indexer
            .indices()
            .iter()
            .zip(&self.chunk_shape)
            .map(|(axis, size)| split_axis_by_chunk(axis, *size))
            .collect::<Vec<_>>();
        // Iterate the grid of touched chunks without collecting the product of axes.
        let shape: ArrayIndices = axes.iter().map(|axis| axis.len() as u64).collect();
        let indices = ArraySubset::new_with_shape(shape).indices().into_iter();
        Ok(itertools::Either::Right(indices.map(move |coord| {
            let parts = axes
                .iter()
                .zip(&coord)
                .map(|(axis, &i)| &axis[usize::try_from(i).expect("axis position")]);
            let coord = parts.clone().map(|p| p.0).collect();
            let local = parts.clone().map(|p| p.1.clone()).collect::<Arc<[_]>>();
            let output = parts.map(|p| p.2.clone()).collect::<Arc<[_]>>();
            (
                coord,
                OrthogonalIndexer::new(local),
                OrthogonalIndexer::new(output),
            )
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;
    use zarrs_chunk_grid::OrthogonalIndex::{Indices, Range};
    use zarrs_chunk_grid::{ChunkGridTraits, ravel_indices};

    #[test]
    fn split_preserves_order_on_clipped_edges() {
        let grid =
            RegularBoundedChunkGrid::new(vec![5, 7], vec![NonZeroU64::new(3).unwrap(); 2]).unwrap();
        let empty = OrthogonalIndexer::new([Range(0..0), Range(0..7)]);
        assert_eq!(grid.split_orthogonal_by_chunk(&empty).unwrap().len(), 0);
        for indexer in [
            OrthogonalIndexer::new([Indices([4, 1, 3, 1].into()), Range(1..7)]),
            OrthogonalIndexer::new([Range(1..5), Indices([6, 0, 2, 6].into())]),
            OrthogonalIndexer::new([Indices([4, 0, 4].into()), Indices([6, 1, 5, 6].into())]),
        ] {
            let mut actual = vec![None; usize::try_from(indexer.len()).unwrap()];
            let mut seen = std::collections::HashSet::new();
            for (coord, local, output) in grid.split_orthogonal_by_chunk(&indexer).unwrap() {
                assert!(seen.insert(coord.clone()));
                let chunk = grid.subset(&coord).unwrap().unwrap();
                local.validate(chunk.shape()).unwrap();
                assert_eq!(local.output_shape(), output.output_shape());
                for (mut pt, pos) in local.iter_indices().zip(
                    output
                        .iter_linearised_indices(&indexer.output_shape())
                        .unwrap(),
                ) {
                    for (i, start) in pt.iter_mut().zip(chunk.start()) {
                        *i += start;
                    }
                    assert!(
                        actual[usize::try_from(pos).unwrap()]
                            .replace(ravel_indices(&pt, grid.array_shape()).unwrap())
                            .is_none()
                    );
                }
            }
            assert!(
                actual
                    .into_iter()
                    .map(Option::unwrap)
                    .eq(indexer.iter_linearised_indices(grid.array_shape()).unwrap())
            );
        }
    }
}
