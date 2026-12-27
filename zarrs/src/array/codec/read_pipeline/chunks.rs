//! Fixed-size chunk reads with caller-defined destinations.
mod shards;
use super::{ReadSession, Result};
use crate::array::{
    ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits, ArraySubset,
    ArrayToBytesCodecDecodeIntoExt as _, ChunkShape, CodecChainBound, CodecOptions,
    ComputeResources, CowBytes,
};
use crate::storage::{Bytes, StoreKey, byte_range::ByteRange};
use futures::{TryStreamExt, stream};
use std::{cell::RefCell, sync::Arc};
use unsafe_cell_slice::UnsafeCellSlice;

const WHOLE: ByteRange = ByteRange::FromStart(0, None);

/// The consumer for a single stored chunk. All operations run synchronously
/// on the decode worker except for planning the raw window and shard selections.
pub trait ChunkSelection: Send + Sized {
    /// Optionally partition this selection by inner chunk. Combine all
    /// contributions to a coordinate in one consumer to share a single decode.
    /// Return `None` to consume the assembled shard. Called on the driver.
    ///
    /// # Errors
    /// Report invalid selections before issuing any reads for this shard.
    fn split_by_subchunk(
        &self,
        _grid: &crate::array::chunk_grid::RegularBoundedChunkGrid,
        _inner: &ChunkShape,
    ) -> Result<Option<std::collections::BTreeMap<crate::array::ArrayIndices, Self>>> {
        Ok(None)
    }

    /// Consume decoded bytes before the worker reuses its buffer.
    /// A missing chunk supplies `None` so the consumer can apply the fill value.
    ///
    /// # Errors
    /// Report invalid selections or output errors.
    fn consume_decoded_chunk(self, decoded: Option<&[u8]>) -> Result<()>;

    /// Opt into decoding directly into a complete, ordered destination.
    /// Returning a target skips [`Self::consume_decoded_chunk`] for a present chunk.
    ///
    /// # Errors
    /// Report an invalid output view.
    fn decode_target(&mut self) -> Result<Option<ArrayBytesTarget<'_>>> {
        Ok(None)
    }

    /// For a byte-preserving chain only, request a contiguous C-order window.
    /// The consumer must interpret the result relative to the window's origin.
    fn raw_read_window(&mut self) -> Option<ArraySubset> {
        None
    }
}

impl<F> ChunkSelection for F
where
    F: Send + FnOnce(Option<&[u8]>) -> Result<()>,
{
    fn consume_decoded_chunk(self, decoded: Option<&[u8]>) -> Result<()> {
        self(decoded)
    }
}

/// Read batches of fixed-size chunks through a bound codec chain.
#[derive(Clone)]
pub struct ChunkReader {
    codec: Arc<CodecChainBound>,
    options: CodecOptions,
    keep: usize,
    coalescing: Option<(u64, u64)>,
}

impl ChunkReader {
    /// Set the codec chain, validation options and maximum scratch bytes to
    /// keep per decode thread between operations. Use zero to disable reuse.
    #[must_use]
    pub fn new(codec: Arc<CodecChainBound>, options: CodecOptions, keep: usize) -> Self {
        Self {
            codec,
            options,
            keep,
            coalescing: None,
        }
    }

    /// Configure merging of payload ranges for partially selected shards.
    /// Touching every inner chunk still issues a single whole-shard read.
    #[must_use]
    pub fn with_coalescing(mut self, max_gap_bytes: u64, max_coalesced_bytes: u64) -> Self {
        self.coalescing = Some((max_gap_bytes, max_coalesced_bytes));
        self
    }

    /// Issue one job per storage key and consume results on decode workers.
    /// Each request specifies the full stored chunk shape and its selection.
    /// Submit all selections sharing a key as one consumer to share the decode.
    ///
    /// # Errors
    /// Returns storage, decoding, shape and consumer errors.
    pub async fn read_chunks<'env, S: ChunkSelection + 'env>(
        &self,
        session: ReadSession<'_, 'env>,
        requests: Vec<(StoreKey, ChunkShape, S)>,
    ) -> Result<()> {
        let compute = ComputeResources::new(
            (session.pipeline.decode.current_num_threads() / requests.len().max(1)).max(1),
        );
        stream::iter(requests.into_iter().map(Ok))
            .try_for_each_concurrent(session.max_in_flight(), |(key, shape, selection)| {
                self.read_chunk(session, key, shape, selection, compute.clone())
            })
            .await
    }

    async fn read_chunk<'env, S: ChunkSelection + 'env>(
        &self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        shape: ChunkShape,
        mut selection: S,
        compute: ComputeResources,
    ) -> Result<()> {
        let size = self.element_size()?;
        let estimate = chunk_byte_len(&shape, size)?;
        if let Some(plan) = self.plan_shard_read(&shape, &selection)? {
            return plan
                .read_shard(session, key, shape, selection, compute, estimate)
                .await;
        }
        let raw = self.is_decode_passthrough(&shape)?;
        let mut range = WHOLE;
        if raw
            && session.source.supports_get_partial()
            && let Some(window) = selection.raw_read_window()
        {
            let dims = bytemuck::must_cast_slice::<_, u64>(&shape);
            let runs = window.contiguous_linearised_indices(dims)?;
            let mut iter = runs.iter();
            let (start, len) = iter.next().ok_or("empty byte window")?;
            if iter.next().is_some() {
                return Err("non-contiguous byte window".into());
            }
            if window.shape() != dims {
                range = ByteRange::FromStart(start * size as u64, Some(len * size as u64));
            }
        }
        let block = session.fetch_range(&key, range, estimate).await?;
        if raw
            && block
                .as_ref()
                .and_then(super::ReadBlock::object_size)
                .is_some_and(|n| n != estimate as u64)
        {
            return Err("unexpected raw chunk size".into());
        }
        let reader = self.clone();
        session
            .run_on_decode_worker(move || match block {
                None => selection.consume_decoded_chunk(None),
                // Passthrough was checked for the stored shape. A byte window
                // is already decoded and may not itself be a valid codec input.
                Some(block) if range != WHOLE => {
                    if let Some(mut target) = selection.decode_target()? {
                        return zarrs_codec::decode_into_array_bytes_target(
                            reader.codec.data_type(),
                            &crate::array::ArrayBytes::new_flen(block.bytes()),
                            &mut target,
                        );
                    }
                    selection.consume_decoded_chunk(Some(block.bytes()))
                }
                Some(block) => reader.decode_chunk(&shape, selection, block.bytes, &compute),
            })
            .await
    }

    fn element_size(&self) -> Result<usize> {
        self.codec
            .data_type()
            .as_fixed()
            .map(|t| t.size())
            .ok_or_else(|| "fixed-size chunks required".into())
    }

    fn is_decode_passthrough(&self, shape: &ChunkShape) -> Result<bool> {
        Ok(self.codec.array_to_array_codecs().is_empty()
            && self.codec.bytes_to_bytes_codecs().is_empty()
            && self
                .codec
                .array_to_bytes_codec()
                .is_decode_passthrough(shape)?)
    }

    fn decode_chunk<S: ChunkSelection>(
        &self,
        shape: &ChunkShape,
        mut selection: S,
        bytes: Bytes,
        compute: &ComputeResources,
    ) -> Result<()> {
        let size = self.element_size()?;
        let len = chunk_byte_len(shape, size)?;
        if let Some(mut target) = selection.decode_target()? {
            return self.codec.decode_into(
                CowBytes::Shared(bytes).into(),
                shape,
                &mut target,
                &self.options,
                compute,
            );
        }
        if self.is_decode_passthrough(shape)? {
            if bytes.len() != len {
                return Err("unexpected raw chunk length".into());
            }
            return selection.consume_decoded_chunk(Some(&bytes));
        }
        // Take the vector out before entering a nested codec or a user callback.
        // Reentrant Rayon work must never alias the current worker's buffer.
        thread_local! {static SCRATCH: RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};}
        let mut buffer = SCRATCH.take();
        buffer.reserve_exact(len);
        let dims = bytemuck::must_cast_slice::<_, u64>(shape);
        // SAFETY: this job has exclusive use of the complete scratch buffer.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut buffer.spare_capacity_mut()[..len]),
                size,
                dims,
                ArraySubset::new_with_shape(dims),
            )
        }?;
        self.codec.decode_into(
            CowBytes::Shared(bytes).into(),
            shape,
            &mut ArrayBytesTarget::Fixed(view),
            &self.options,
            compute,
        )?;
        // SAFETY: successful decode_into initialized the complete fixed-size target.
        unsafe {
            buffer.set_len(len);
        }
        let result = selection.consume_decoded_chunk(Some(&buffer));
        buffer.clear();
        if buffer.capacity() <= self.keep {
            SCRATCH.set(buffer);
        }
        result
    }
}

fn chunk_byte_len(shape: &ChunkShape, size: usize) -> Result<usize> {
    shape
        .iter()
        .try_fold(size, |n, dim| {
            n.checked_mul(usize::try_from(dim.get()).ok()?)
        })
        .filter(|&len| len <= isize::MAX as usize)
        .ok_or_else(|| "decoded chunk size overflow".into())
}
