use super::FillValue;
use super::{ArrayBytesFixedDisjointView, ArraySubset, CodecChain, DataType};
use crate::iter_concurrent_limit;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::{borrow::Cow, collections::HashMap, num::NonZeroU64, sync::Arc};
use zarrs_codec::{
    ArrayBytesDecodeIntoTarget, ArrayToBytesCodecTraits, CodecError, CodecOptions,
    StoragePartialDecoder, copy_fill_value_into,
};
use zarrs_storage::{ReadableStorage, StoreKey};

/// One chunk-local source and its location in the caller's output.
#[derive(Debug)]
pub struct ChunkRead {
    /// Complete storage key, including the array path.
    pub key: StoreKey,
    /// Decoded shape of this outer chunk.
    pub shape: Vec<NonZeroU64>,
    /// Coordinates relative to the chunk.
    pub source: ArraySubset,
    /// Coordinates relative to the output.
    pub destination: ArraySubset,
}

// Check bounds without adding unchecked offsets, even for caller-supplied subsets.
fn fits(rect: &ArraySubset, shape: &[u64]) -> bool {
    rect.dimensionality() == shape.len()
        && rect
            .start()
            .iter()
            .zip(rect.shape())
            .zip(shape)
            .all(|((&start, &len), &bound)| start <= bound && len <= bound - start)
}

fn validate(reads: &[ChunkRead], output_shape: &[u64]) -> Result<(), CodecError> {
    for read in reads {
        if read.source.shape() != read.destination.shape()
            || !fits(&read.source, bytemuck::must_cast_slice(&read.shape))
            || !fits(&read.destination, output_shape)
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

/// Execute a prepartitioned batch on the 0.23.15 codec API.
///
/// # Errors
/// Returns an error for invalid selections, storage or codec errors.
#[allow(clippy::too_many_arguments)]
pub fn retrieve_chunk_selections_into(
    store: &ReadableStorage,
    codecs: &Arc<CodecChain>,
    dtype: &DataType,
    fill: &FillValue,
    reads: Vec<ChunkRead>,
    output: &mut ArrayBytesFixedDisjointView<'_>,
    limit: usize,
    options: &CodecOptions,
) -> Result<(), CodecError> {
    validate(&reads, output.subset().shape())?;
    let whole = |r: &ChunkRead| r.source.shape() == bytemuck::must_cast_slice::<_, u64>(&r.shape);
    // A key identifies one decoded shape, even when whole and partial reads mix.
    let mut keys = HashMap::new();
    for r in reads.iter().filter(|r| !r.source.is_empty()) {
        let (shape, partial) = keys.entry(&r.key).or_insert((r.shape.as_slice(), false));
        if *shape != r.shape.as_slice() {
            return Err(CodecError::Other("conflicting chunk shapes".into()));
        }
        *partial |= !whole(r);
    }
    let inputs: Vec<_> = keys
        .into_iter()
        .filter_map(|(key, (shape, partial))| partial.then_some((key, shape)))
        .collect();
    let decoders = iter_concurrent_limit!(limit, inputs, map, |(key, shape)| {
        let input = Arc::new(StoragePartialDecoder::new(store.clone(), key.clone()));
        let decoder = codecs
            .clone()
            .partial_decoder(input, shape, dtype, fill, options)?;
        Ok::<_, CodecError>((key.clone(), decoder))
    })
    .collect::<Result<HashMap<_, _>, _>>()?;
    let parent = &*output;
    let execute = |r: ChunkRead| {
        if r.source.is_empty() {
            return Ok(());
        }
        let full = whole(&r);
        let dest = if parent.subset().start().iter().all(|&x| x == 0) {
            r.destination
        } else {
            r.destination
                .offset(parent.subset().start())
                .map_err(|e| CodecError::Other(e.to_string()))?
        };
        // SAFETY: validate checked all destinations on the same exclusive parent before dispatch.
        let mut view = unsafe { parent.subdivide(dest)? };
        let target = ArrayBytesDecodeIntoTarget::Fixed(&mut view);
        if full {
            if let Some(encoded) = store.get(&r.key)? {
                codecs.decode_into(
                    Cow::Owned(encoded.into()),
                    &r.shape,
                    dtype,
                    fill,
                    target,
                    options,
                )
            } else {
                copy_fill_value_into(dtype, fill, target)
            }
        } else {
            decoders[&r.key].partial_decode_into(&r.source, target, options)
        }
    };
    iter_concurrent_limit!(limit, reads, try_for_each, execute)
}
