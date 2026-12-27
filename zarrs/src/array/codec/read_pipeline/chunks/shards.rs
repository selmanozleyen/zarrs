//! Fetch a shard once when fully covered, otherwise read its index and
//! coalesce just the selected inner chunks. Both paths share the same consumers.
use super::super::ReadBlock;
use super::{
    ChunkReader, ChunkSelection, ChunkShape, ComputeResources, ReadSession, Result, WHOLE,
};
use crate::array::{
    ArrayIndices, ArrayToBytesCodecTraits, BytesRepresentation, ChunkGridTraits,
    chunk_grid::RegularBoundedChunkGrid,
    codec::array_to_bytes::sharding::{self, ShardingCodecBound},
};
use crate::storage::{StoreKey, byte_range::ByteRange};
use futures::{TryStreamExt, stream};
use rayon::prelude::*;
use std::ops::Range;
use std::{collections::BTreeMap, sync::Arc};

pub(super) struct Plan<S> {
    reader: ChunkReader,
    shape: ChunkShape,
    shard: ShardingCodecBound,
    grid: RegularBoundedChunkGrid,
    inner: BTreeMap<ArrayIndices, S>,
}
impl ChunkReader {
    pub(super) fn plan_shard_read<S: ChunkSelection>(
        &self,
        shape: &ChunkShape,
        selection: &S,
    ) -> Result<Option<Plan<S>>> {
        if !self.codec.array_to_array_codecs().is_empty()
            || !self.codec.bytes_to_bytes_codecs().is_empty()
        {
            return Ok(None);
        }
        let Some(shard) = self
            .codec
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
        else {
            return Ok(None);
        };
        let sub = shard.subchunk_shape();
        // Leave variable edge chunk sizes to the general codec.
        if shape.iter().zip(sub).any(|(n, d)| n.get() % d.get() != 0) {
            return Ok(None);
        }
        let grid = sharding::subchunk_grid(shape, sub)?;
        let Some(inner) = selection.split_by_subchunk(&grid, sub)? else {
            return Ok(None);
        };
        Ok(Some(Plan {
            reader: ChunkReader {
                codec: Arc::clone(shard.inner_codecs()),
                ..self.clone()
            },
            shape: sub.clone(),
            shard: shard.clone(),
            inner,
            grid,
        }))
    }
}

impl<S: ChunkSelection> Plan<S> {
    pub(super) async fn read_shard<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        shape: ChunkShape,
        selection: S,
        compute: ComputeResources,
        estimate: usize,
    ) -> Result<()>
    where
        S: 'env,
    {
        let Self {
            shard, inner, grid, ..
        } = self;
        if inner.is_empty() {
            return Ok(());
        }
        let counts = sharding::calculate_chunks_per_shard(&shape, &self.shape)?;
        let index_shape = sharding::sharding_index_shape(&counts);
        let location = shard.index_location();
        let index_range =
            sharding::get_index_byte_range(&index_shape, shard.index_codecs(), location)?;
        let all = inner.len() as u64 == grid.grid_shape().iter().product::<u64>();
        let whole = all || !session.source.supports_get_partial();
        let request = if whole { WHOLE } else { index_range };
        let Some(block) = session.fetch_range(&key, request, estimate).await? else {
            return session
                .run_on_decode_worker(move || selection.consume_decoded_chunk(None))
                .await;
        };
        let data = if whole {
            index_range
                .checked_range_usize(block.bytes().len())
                .ok_or("truncated shard")?
        } else {
            0..block.bytes().len()
        };
        let payload = match index_range {
            ByteRange::Suffix(n) => {
                0..block
                    .object_size()
                    .and_then(|size| size.checked_sub(n))
                    .ok_or("missing or truncated shard")?
            }
            ByteRange::FromStart(0, Some(n)) => n..block.object_size().unwrap_or(u64::MAX),
            ByteRange::FromStart(..) => return Err("invalid index range".into()),
        };
        let options = self.reader.options;
        let resources = compute.clone();
        // Keep the reservation with the backing allocation even when another
        // request fails and this future is dropped before decoding finishes.
        let (index, whole_block) = session
            .run_on_decode_worker(move || {
                let index = sharding::decode_shard_index(
                    &block.bytes()[data],
                    &index_shape,
                    shard.index_codecs(),
                    location,
                    &options,
                    &resources,
                )?;
                Ok((index, whole.then_some(block)))
            })
            .await?;
        let codec = &self.reader.codec;
        let encoded_size = codec.encoded_representation(&self.shape)?;
        let mut present = Vec::new();
        let mut missing = Vec::new();
        for (coord, inner) in inner {
            match sharding::subchunk_byte_range(Some(&index), &grid, &coord)? {
                None => missing.push(inner),
                Some(range) => {
                    let bounds = range
                        .checked_range(payload.end)
                        .filter(|r| r.start >= payload.start)
                        .ok_or("subchunk outside shard payload")?;
                    if let BytesRepresentation::FixedSize(expected) = encoded_size
                        && bounds.end - bounds.start != expected
                    {
                        return Err("invalid encoded inner chunk size".into());
                    }
                    present.push((bounds, inner));
                }
            }
        }
        drop(index);
        if !missing.is_empty() {
            session
                .run_on_decode_worker(move || {
                    missing
                        .into_iter()
                        .try_for_each(|u| u.consume_decoded_chunk(None))
                })
                .await?;
        }
        let group = Group {
            reader: self.reader,
            shape: self.shape,
            compute,
        };
        if let Some(block) = whole_block {
            return session
                .run_on_decode_worker(move || group.decode_subchunks(&block, 0, present))
                .await;
        }
        group.read_coalesced_ranges(session, key, present).await
    }
}

#[derive(Clone)]
struct Group {
    reader: ChunkReader,
    shape: ChunkShape,
    compute: ComputeResources,
}
impl Group {
    async fn read_coalesced_ranges<'env, S: ChunkSelection + 'env>(
        &self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        present: Vec<(Range<u64>, S)>,
    ) -> Result<()> {
        let (gap, limit) = self.reader.coalescing.unwrap_or((1 << 20, 16 << 20));
        let reads = coalesce_byte_ranges(present, gap, limit);
        stream::iter(reads.into_iter().map(Ok))
            .try_for_each_concurrent(session.max_in_flight(), |Read { range, parts }| {
                let request = ByteRange::new(range.clone());
                let key = &key;
                let group = self.clone();
                async move {
                    let block = session
                        .fetch_range(key, request, 0)
                        .await?
                        .ok_or("shard vanished during read")?;
                    session
                        .run_on_decode_worker(move || {
                            group.decode_subchunks(&block, range.start, parts)
                        })
                        .await
                }
            })
            .await
    }
    fn decode_subchunks<S: ChunkSelection>(
        &self,
        block: &ReadBlock,
        start: u64,
        units: Vec<(Range<u64>, S)>,
    ) -> Result<()> {
        let resources =
            ComputeResources::new((self.compute.compute_target() / units.len().max(1)).max(1));
        units.into_par_iter().try_for_each(|(range, unit)| {
            // The index validated these ranges before grouping. Each read
            // covers its members and fetch verifies the exact returned length.
            let bounds = usize::try_from(range.start - start).map_err(|_| "invalid offset")?
                ..usize::try_from(range.end - start).map_err(|_| "invalid end")?;
            let bytes = block.bytes.slice(bounds);
            self.reader
                .decode_chunk(&self.shape, unit, bytes, &resources)
        })
    }
}

// Keep each consumer with its validated range. Neither store needs a
// separate table mapping groups back to the original request order.
struct Read<S> {
    range: Range<u64>,
    parts: Vec<(Range<u64>, S)>,
}
fn coalesce_byte_ranges<S>(mut parts: Vec<(Range<u64>, S)>, gap: u64, limit: u64) -> Vec<Read<S>> {
    parts.sort_by_key(|(r, _)| r.start);
    let mut reads = Vec::<Read<S>>::new();
    for (range, part) in parts {
        if let Some(last) = reads.last_mut()
            && range.start.saturating_sub(last.range.end) <= gap
            && range.end.max(last.range.end) - last.range.start <= limit
        {
            last.range.end = last.range.end.max(range.end);
            last.parts.push((range, part));
        } else {
            reads.push(Read {
                range: range.clone(),
                parts: vec![(range, part)],
            });
        }
    }
    reads
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouping_preserves_consumers_and_limits() {
        let parts = vec![(4..6, 0), (0..2, 1), (6..8, 2), (4..6, 3)];
        let groups = coalesce_byte_ranges(parts, 2, 6);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].range, 0..6);
        assert_eq!(groups[0].parts, [(0..2, 1), (4..6, 0), (4..6, 3)]);
        assert_eq!(groups[1].parts, [(6..8, 2)]);
        let groups = coalesce_byte_ranges(vec![(0..5, 0), (5..6, 1), (7..8, 2), (8..9, 3)], 0, 3);
        assert_eq!(
            groups.into_iter().map(|g| g.range).collect::<Vec<_>>(),
            [0..5, 5..6, 7..9]
        );
    }
}
