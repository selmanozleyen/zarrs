//! Read chunk-local rectangles into disjoint regions of a shared output.
#[ambisync]
use super::array_read_ops_common::async_retrieve_disjoint_into;
use super::{ArrayError, ArraySubset, CodecChainBound};
use crate::{
    IntoConcurrentLimitIterator,
    array::{ArraySubsetTraits, ChunkShape},
};
use ambisync::ambisync;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use std::{collections::HashMap, num::NonZeroU64, sync::Arc};
#[ambisync]
use zarrs_codec::AsyncArrayPartialDecoderDecodeIntoExt as _;
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits, CodecError, CodecOptions,
    Resources, copy_fill_value_into,
};
#[ambisync]
use zarrs_storage::AsyncReadableStorage;
use zarrs_storage::StoreKey;

/// One chunk-local source and its location in the caller's output.
#[derive(Debug)]
pub struct ChunkRead {
    /// Complete storage key, including the array path.
    pub key: StoreKey,
    /// Decoded shape of this outer chunk.
    pub shape: ChunkShape,
    /// Coordinates relative to the chunk.
    pub source: ArraySubset,
    /// Coordinates relative to the output.
    pub destination: ArraySubset,
}

fn validate(reads: &[ChunkRead], output_shape: &[u64]) -> Result<(), CodecError> {
    for read in reads {
        // Integer indexing can insert/remove singleton axes without changing element order.
        let source = read.source.shape().iter().filter(|&&d| d != 1);
        let destination = read.destination.shape().iter().filter(|&&d| d != 1);
        if source.ne(destination)
            || !read
                .source
                .inbounds_shape(bytemuck::must_cast_slice(&read.shape))
            || !read.destination.inbounds_shape(output_shape)
        {
            return Err(CodecError::Other(
                "invalid source or destination in chunk read".into(),
            ));
        }
    }
    // Grid order is transitive: preceding axes must be identical and the
    // first different intervals must be disjoint and ordered. Checking only
    // adjacent pairs for arbitrary non-overlap would *not* be sufficient.
    if reads.windows(2).all(|pair| {
        let (a, b) = (&pair[0].destination, &pair[1].destination);
        if a.is_empty() || b.is_empty() {
            return false;
        }
        for d in 0..output_shape.len() {
            if a.start()[d] != b.start()[d] || a.shape()[d] != b.shape()[d] {
                return a.start()[d] + a.shape()[d] <= b.start()[d];
            }
        }
        false
    }) {
        return Ok(());
    }

    // Unordered rectangles need a sweep. Sort references, preserving request order.
    let overlap = || CodecError::Other("overlapping chunk read destinations".into());
    let Some(axis) = (0..output_shape.len())
        .max_by_key(|&d| output_shape[d] / reads[0].destination.shape()[d].max(1))
    else {
        return Err(overlap());
    };
    let start = |r: &ChunkRead| r.destination.start()[axis];
    let end = |r: &ChunkRead| start(r) + r.destination.shape()[axis];
    let mut order: Vec<_> = reads.iter().filter(|r| !r.destination.is_empty()).collect();
    order.sort_unstable_by_key(|r| start(r));
    for (i, a) in order.iter().enumerate() {
        for b in &order[i + 1..] {
            if start(b) >= end(a) {
                break;
            }
            let (a, b) = (&a.destination, &b.destination);
            if (0..output_shape.len()).all(|d| {
                a.start()[d] < b.start()[d] + b.shape()[d]
                    && b.start()[d] < a.start()[d] + a.shape()[d]
            }) {
                return Err(overlap());
            }
        }
    }
    Ok(())
}

/// Read already partitioned selections from an array's readable store into a fixed-size target.
///
/// The store must include any storage transformers, and keys must be complete.
/// Coordinates are in decoded chunk order and relative to the output view. Source regions may
/// repeat. Source and destination shapes must match after excluding singleton axes.
/// Unselected output elements are left untouched. Partial reads share a decoder per key.
/// The limit bounds concurrent jobs. Partial decoders and any data they cache are
/// retained for the batch, so applications should bound the number of distinct keys
/// per batch. Resources are passed to each codec operation.
///
/// # Errors
/// Invalid or overlapping destinations are rejected before I/O. A storage or decoding failure
/// can leave the output partially written.
#[ambisync]
pub async fn async_retrieve_chunk_selections_into<'r, 'out>(
    store: &AsyncReadableStorage,
    codecs: &Arc<CodecChainBound>,
    reads: &'r [ChunkRead],
    output: &mut ArrayBytesTarget<'out>,
    limit: usize,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), ArrayError> {
    output.check_data_type(codecs.data_type())?;
    validate(reads, output.shape())?;
    let whole = |r: &ChunkRead| r.source.is_whole(bytemuck::must_cast_slice(&r.shape));
    // A key identifies one decoded shape, even when whole and partial reads mix.
    let mut keys = HashMap::new();
    for r in reads.iter().filter(|r| !r.source.is_empty()) {
        let (shape, partial) = keys.entry(&r.key).or_insert((r.shape.as_slice(), false));
        if *shape != r.shape.as_slice() {
            return Err(CodecError::Other("conflicting chunk shapes".into()).into());
        }
        *partial |= !whole(r);
    }
    let inputs: Vec<_> = keys
        .into_iter()
        .filter_map(|(key, (shape, partial))| partial.then_some((key, shape)))
        .collect();
    let prepare = |(key, shape): (&'r StoreKey, &'r [NonZeroU64])| async move {
        let input = Arc::new((store.clone(), key.clone()));
        let decoder = codecs
            .clone()
            .async_partial_decoder(input, shape, options, resources)
            .await?;
        Ok::<_, ArrayError>((key.clone(), decoder))
    };
    let decoders: HashMap<_, _> = ambisync::alt!(
        sync => { inputs.concurrent_limit(limit).map(prepare).collect::<Result<_,_>>()? },
        async => { super::map_until_failure(inputs.into_iter(),limit,prepare).await?.into_iter().collect() }
    );
    let decoders = &decoders;
    let execute = |r: &'r ChunkRead, mut target: ArrayBytesTarget<'out>| async move {
        if r.source.is_empty() {
            return Ok(());
        }
        if target.shape() != r.source.shape() && !target.reshape_in_place(r.source.shape()) {
            return Err(ArrayError::Other("incompatible destination layout".into()));
        }
        if whole(r) {
            if let Some(encoded) = store.get(&r.key).await? {
                super::array_read_ops_common::decode_chunk_into(
                    codecs,
                    encoded,
                    &r.shape,
                    &mut target,
                    *options,
                    resources,
                )
            } else {
                let fill = codecs
                    .fill_value()
                    .ok_or_else(|| ArrayError::Other("missing fill value".into()))?;
                copy_fill_value_into(codecs.data_type(), fill, &mut target)
                    .map_err(ArrayError::CodecError)
            }
        } else {
            decoders[&r.key]
                .partial_decode_into(&r.source, &mut target, options, resources)
                .await
                .map_err(ArrayError::CodecError)
        }
    };
    // SAFETY: validate checked the entire batch before any reads. No other access
    // to the exclusive output is possible while the jobs run.
    unsafe {
        async_retrieve_disjoint_into(
            reads,
            limit,
            output,
            |r| Ok((r, r.destination.clone())),
            execute,
        )
        .await
    }
}
