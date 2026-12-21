//! Regression tests for batching generic indexer reads by subchunk.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::*;
#[cfg(feature = "async")]
use crate::array::codec::AsyncBytesPartialDecoderTraits;
use crate::array::codec::{SyncBytesPartialDecoderTraits, default_array_to_bytes_codec};
use crate::array::{
    ArrayBytesFixedDisjointView, ArraySubset, ArraySubsetTraits, Element, Resources, data_type,
};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs_codec::{
    ArrayBytesTarget, CodecCreateError, CodecMetadataOptions, CodecSpecificOptions, CodecTraits,
    ComputeResources, UnboundArrayToBytesCodecTraits,
};
use zarrs_metadata::Configuration;
use zarrs_plugin::ZarrVersion;
use zarrs_storage::StorageError;

#[derive(Debug, Default)]
struct Counts {
    decoders: AtomicUsize,
    batch_sizes: Mutex<Vec<u64>>,
    active: AtomicUsize,
    peak: AtomicUsize,
}

impl Counts {
    fn reset(&self) {
        self.decoders.store(0, Ordering::SeqCst);
        self.batch_sizes.lock().unwrap().clear();
        assert_eq!(self.active.load(Ordering::SeqCst), 0);
        self.peak.store(0, Ordering::SeqCst);
    }

    fn check(&self, expected: &[u64]) {
        let mut sizes = self.batch_sizes.lock().unwrap().clone();
        sizes.sort_unstable();
        assert_eq!(sizes, expected);
        assert_eq!(self.decoders.load(Ordering::SeqCst), expected.len());
    }
}

#[derive(Debug)]
struct CountingCodec<T: ?Sized> {
    inner: Arc<T>,
    counts: Arc<Counts>,
}

type UnboundCountingCodec = CountingCodec<dyn UnboundArrayToBytesCodecTraits>;
zarrs_plugin::impl_extension_aliases!(UnboundCountingCodec, v3: "test.counting");

impl CodecTraits for CountingCodec<dyn UnboundArrayToBytesCodecTraits> {
    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        None
    }
}

impl UnboundArrayToBytesCodecTraits for CountingCodec<dyn UnboundArrayToBytesCodecTraits> {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn UnboundArrayToBytesCodecTraits> {
        self
    }

    fn with_context(
        &self,
        data_type: DataType,
        fill_value: Option<FillValue>,
        codec_specific_options: &CodecSpecificOptions,
    ) -> Result<Arc<dyn ArrayToBytesCodecTraits>, CodecCreateError> {
        Ok(Arc::new(CountingCodec {
            inner: self
                .inner
                .with_context(data_type, fill_value, codec_specific_options)?,
            counts: self.counts.clone(),
        }))
    }
}

impl ArrayCodecTraits for CountingCodec<dyn ArrayToBytesCodecTraits> {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn data_type(&self) -> &DataType {
        self.inner.data_type()
    }
    fn fill_value(&self) -> Option<&FillValue> {
        self.inner.fill_value()
    }
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for CountingCodec<dyn ArrayToBytesCodecTraits> {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self
    }
    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
    ) -> Result<BytesRepresentation, CodecError> {
        self.inner.encoded_representation(shape)
    }
    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<CowBytes<'a>, CodecError> {
        self.inner.encode(bytes, shape, options, resources)
    }
    fn decode<'a>(
        &self,
        bytes: CowBytes<'a>,
        shape: &[NonZeroU64],
        options: &CodecOptions,
        resources: &ComputeResources,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.inner.decode(bytes, shape, options, resources)
    }
    fn plan_decode<'a>(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'a>,
        shape: &[NonZeroU64],
        request: zarrs_codec::plan::DecodeRequest<'a>,
        options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::Task<'a>, CodecError> {
        struct ActiveGuard(Arc<Counts>);
        impl Drop for ActiveGuard {
            fn drop(&mut self) {
                self.0.active.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.counts.decoders.fetch_add(1, Ordering::SeqCst);
        self.counts
            .batch_sizes
            .lock()
            .unwrap()
            .push(request.indexer.as_indexer().len());
        let active = self.counts.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.counts.peak.fetch_max(active, Ordering::SeqCst);
        let guard = ActiveGuard(self.counts.clone());
        let task = self
            .inner
            .clone()
            .plan_decode(source, shape, request, options)?;
        Ok(task.map(move |value| {
            drop(guard);
            value
        }))
    }
    fn prepare_decode(
        self: Arc<Self>,
        source: zarrs_codec::plan::ByteSource<'static>,
        shape: &[NonZeroU64],
        _options: &CodecOptions,
    ) -> Result<zarrs_codec::plan::PrepareDecode, CodecError> {
        Ok(zarrs_codec::plan::PrepareDecode::Ready(Arc::new(
            zarrs_codec::plan::SourceDecoder::new(self, source, shape),
        )))
    }
}

struct Fixture {
    codec: Arc<dyn ArrayToBytesCodecTraits>,
    bytes: ArrayBytes<'static>,
    counts: Arc<Counts>,
}

fn fixture(variable: bool, nested: bool, index_location: ShardingIndexLocation) -> Fixture {
    let (data_type, fill_value, bytes) = if variable {
        let data_type = data_type::string();
        let values = [
            "missing", "missing", "", "ddd", "missing", "missing", "g", "hhhh", "ii", "j", "kkk",
            "l", "mm", "n", "ooo", "pppp",
        ];
        let bytes =
            String::into_array_bytes(&data_type, values.map(String::from).to_vec()).unwrap();
        (data_type, FillValue::from("missing"), bytes)
    } else {
        (
            data_type::uint16(),
            FillValue::from(999u16),
            crate::array::transmute_to_bytes_vec(vec![
                999u16, 999, 2, 3, 999, 999, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            ])
            .into(),
        )
    };
    let counts = Arc::new(Counts::default());
    let mut inner: Arc<dyn UnboundArrayToBytesCodecTraits> = Arc::new(CountingCodec {
        inner: default_array_to_bytes_codec(&data_type),
        counts: counts.clone(),
    });
    if nested {
        inner = ShardingCodecBuilder::new(vec![NonZeroU64::new(1).unwrap(); 2], &data_type)
            .array_to_bytes_codec(inner)
            .build_arc();
    }
    let codec = ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type)
        .array_to_bytes_codec(inner)
        .index_location(index_location)
        .build_arc()
        .with_context(
            data_type,
            Some(fill_value),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    Fixture {
        codec,
        bytes,
        counts,
    }
}

fn selections(nested: bool) -> Vec<(Vec<Vec<u64>>, Vec<u64>)> {
    vec![
        (
            vec![
                vec![3, 3],
                vec![0, 1],
                vec![2, 2],
                vec![0, 2],
                vec![3, 2],
                vec![0, 2],
                vec![1, 3],
                vec![0, 0],
                vec![2, 0],
            ],
            if nested {
                vec![1, 1, 1, 1, 1, 2]
            } else {
                vec![1, 3, 3]
            },
        ),
        (
            vec![vec![0, 2], vec![1, 3], vec![0, 2]],
            if nested { vec![1, 2] } else { vec![3] },
        ),
        (vec![vec![0, 0], vec![1, 1], vec![0, 0]], vec![]),
        (vec![], vec![]),
    ]
}

/// Every (variable, nested, index location, concurrency, absent) combination.
fn cases() -> impl Iterator<Item = (bool, bool, ShardingIndexLocation, usize, bool)> {
    itertools::iproduct!(
        [false, true],
        [false, true],
        [ShardingIndexLocation::Start, ShardingIndexLocation::End],
        [1, 2],
        [false, true]
    )
}

fn expected(fixture: &Fixture, indices: &[Vec<u64>], absent: bool) -> ArrayBytes<'static> {
    if absent {
        ArrayBytes::new_fill_value(
            fixture.codec.data_type(),
            indices.len() as u64,
            fixture.codec.fill_value().unwrap(),
        )
        .unwrap()
    } else {
        fixture
            .bytes
            .extract_array_subset(&indices, &[4, 4], fixture.codec.data_type())
            .unwrap()
            .into_owned()
    }
}

/// An output buffer of 2-byte elements, its shape, and the subset of `len` elements to decode into.
///
/// If `strided`, the subset is the first column of a `[len, 2]` buffer prefilled with `u8::MAX`.
fn output_case(len: usize, strided: bool) -> (Vec<u8>, Vec<u64>, ArraySubset) {
    let len_u64 = len as u64;
    if strided {
        (
            vec![u8::MAX; len * 4],
            vec![len_u64, 2],
            ArraySubset::new_with_ranges(&[0..len_u64, 0..1]),
        )
    } else {
        (
            vec![0; len * 2],
            vec![len_u64],
            ArraySubset::new_with_shape(vec![len_u64]),
        )
    }
}

/// The expected contents of an [`output_case`] buffer after decoding `expected` into it.
fn expected_output(expected: &ArrayBytes, strided: bool) -> Vec<u8> {
    let expected = expected.clone().into_fixed().unwrap();
    if strided {
        expected
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|element| [element[0], element[1], u8::MAX, u8::MAX])
            .collect()
    } else {
        expected.to_vec()
    }
}

/// A view of `subset` of `output`, which holds 2-byte elements.
pub(super) fn fixed_view<'a>(
    output: &'a mut [u8],
    output_shape: &'a [u64],
    subset: ArraySubset,
) -> ArrayBytesFixedDisjointView<'a> {
    // SAFETY: this is the only view into output.
    unsafe {
        ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(output), 2, output_shape, subset)
            .unwrap()
    }
}

#[test]
fn sharding_indexer_batches() {
    let shape = vec![NonZeroU64::new(4).unwrap(); 2];
    for (variable, nested, location, concurrency, absent) in cases() {
        let fixture = fixture(variable, nested, location);
        let Fixture {
            codec,
            bytes,
            counts,
        } = &fixture;
        let options = CodecOptions::default();
        let resources = Resources::default()
            .with_compute_target(concurrency)
            .with_io_target(concurrency);
        let input: Arc<dyn SyncBytesPartialDecoderTraits> = if absent {
            Arc::new((
                zarrs_storage::store::MemoryStore::new(),
                zarrs_storage::StoreKey::new("absent").unwrap(),
            ))
        } else {
            Arc::new(
                codec
                    .encode(bytes.clone(), &shape, &options, resources.compute())
                    .unwrap()
                    .into_vec(),
            )
        };
        let decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
            codec.clone(),
            input,
            &shape,
            &options,
            &resources,
        )
        .unwrap();
        for (indices, sizes) in selections(nested) {
            counts.reset();
            let sizes = if absent { vec![] } else { sizes };
            let expected = expected(&fixture, &indices, absent);
            assert_eq!(
                decoder
                    .partial_decode(&indices, &options, &resources)
                    .unwrap(),
                expected
            );
            counts.check(&sizes);
            for strided in [false, true].into_iter().filter(|_| !variable) {
                counts.reset();
                let (mut output, output_shape, subset) = output_case(indices.len(), strided);
                decoder
                    .partial_decode_into(
                        &indices,
                        &mut ArrayBytesTarget::Fixed(fixed_view(
                            &mut output,
                            &output_shape,
                            subset,
                        )),
                        &options,
                        &resources,
                    )
                    .unwrap();
                assert_eq!(output, expected_output(&expected, strided));
                counts.check(&sizes);
            }
        }
        counts.reset();
        for indices in [vec![vec![0, 4]], vec![vec![0]]] {
            assert!(
                decoder
                    .partial_decode(&indices, &options, &resources)
                    .is_err()
            );
        }
        counts.check(&[]);
    }
}

#[cfg(feature = "async")]
struct YieldingBytesPartialDecoder(Vec<u8>);

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncBytesPartialDecoderTraits for YieldingBytesPartialDecoder {
    async fn exists(&self) -> Result<bool, StorageError> {
        Ok(true)
    }

    fn size_held(&self) -> usize {
        self.0.len()
    }

    async fn partial_decode_many<'a>(
        &'a self,
        decoded_regions: zarrs_storage::byte_range::ByteRangeIterator<'a>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'a>>>, StorageError> {
        // Yield once per async read to exercise bounded concurrency across concurrent subchunk tasks.
        tokio::task::yield_now().await;
        AsyncBytesPartialDecoderTraits::partial_decode_many(
            &self.0,
            decoded_regions,
            options,
            resources,
        )
        .await
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_sharding_indexer_batches() {
    let shape = vec![NonZeroU64::new(4).unwrap(); 2];
    for (variable, nested, location, concurrency, absent) in cases() {
        let fixture = fixture(variable, nested, location);
        let Fixture {
            codec,
            bytes,
            counts,
        } = &fixture;
        let options = CodecOptions::default();
        let resources = Resources::default()
            .with_compute_target(concurrency)
            .with_io_target(concurrency);
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = if absent {
            Arc::new((
                zarrs_storage::store::MemoryStore::new(),
                zarrs_storage::StoreKey::new("absent").unwrap(),
            ))
        } else {
            Arc::new(YieldingBytesPartialDecoder(
                codec
                    .encode(bytes.clone(), &shape, &options, resources.compute())
                    .unwrap()
                    .into_vec(),
            ))
        };
        let decoder = crate::array::codec::test_helpers::bound_a2b_async_partial_decoder(
            codec.clone(),
            input,
            &shape,
            &options,
            &resources,
        )
        .await
        .unwrap();
        for (indices, sizes) in selections(nested) {
            counts.reset();
            let sizes = if absent { vec![] } else { sizes };
            let expected = expected(&fixture, &indices, absent);
            assert_eq!(
                decoder
                    .partial_decode(&indices, &options, &resources)
                    .await
                    .unwrap(),
                expected
            );
            counts.check(&sizes);
            if !nested {
                assert_eq!(
                    counts.peak.load(Ordering::SeqCst),
                    concurrency.min(sizes.len())
                );
            }
            for strided in [false, true].into_iter().filter(|_| !variable) {
                counts.reset();
                let (mut output, output_shape, subset) = output_case(indices.len(), strided);
                decoder
                    .partial_decode_into(
                        &indices,
                        &mut ArrayBytesTarget::Fixed(fixed_view(
                            &mut output,
                            &output_shape,
                            subset,
                        )),
                        &options,
                        &resources,
                    )
                    .await
                    .unwrap();
                assert_eq!(output, expected_output(&expected, strided));
                counts.check(&sizes);
            }
        }
        counts.reset();
        for indices in [vec![vec![0, 4]], vec![vec![0]]] {
            assert!(
                decoder
                    .partial_decode(&indices, &options, &resources)
                    .await
                    .is_err()
            );
        }
        counts.check(&[]);
    }
}

/// Assert that `$decode` rejects targets of `$len` elements that do not match the 2-byte data type of a fixture (1-byte elements, or an extra optional layer), without writing to them.
macro_rules! assert_mismatched_targets_rejected {
    ($len:expr, |$target:ident| $decode:expr) => {
        for (size, optional) in [(1, false), (2, true)] {
            let len: usize = $len;
            let shape = vec![len as u64];
            let mut data = vec![u8::MAX; len * size];
            let mut mask = vec![u8::MAX; len];
            {
                let subset = ArraySubset::new_with_shape(shape.clone());
                // SAFETY: the data and mask are distinct buffers, each with only this view.
                let (data_view, mask_view) = unsafe {
                    (
                        ArrayBytesFixedDisjointView::new(
                            UnsafeCellSlice::new(&mut data),
                            size,
                            &shape,
                            subset.clone(),
                        )
                        .unwrap(),
                        ArrayBytesFixedDisjointView::new(
                            UnsafeCellSlice::new(&mut mask),
                            1,
                            &shape,
                            subset,
                        )
                        .unwrap(),
                    )
                };
                let mut $target = ArrayBytesTarget::from(data_view);
                if optional {
                    $target = $target.with_optional_mask(mask_view).unwrap();
                }
                assert!($decode.is_err());
            }
            assert!(data.iter().chain(&mask).all(|&byte| byte == u8::MAX));
        }
    };
}

/// Box lists over the 4 x 4 shard of 2 x 2 subchunks of [`fixture`], whose first subchunk is missing, with the sorted element counts of the planned decodes of the stored subchunks.
///
/// Each stored subchunk is planned once, for all of its box pieces.
/// A nested shard has subchunks of one element. A fixed-size one covered by a single piece of a subset is decoded whole without a planned decode, and one covered by a piece of a box list is planned as that one-element subset.
/// A variable-size nested shard takes the element path, which plans each element subchunk.
fn box_selections(nested: bool, variable: bool) -> Vec<(Vec<ArraySubset>, Vec<u64>)> {
    let boxes = |ranges: &[[Range<u64>; 2]]| -> Vec<ArraySubset> {
        ranges
            .iter()
            .map(|r| ArraySubset::new_with_ranges(r))
            .collect()
    };
    let sizes = |flat: Vec<u64>, nested_sizes: Vec<u64>| if nested { nested_sizes } else { flat };
    vec![
        // One box spanning every subchunk
        (
            boxes(&[[0..4, 1..3]]),
            sizes(vec![2, 2, 2], if variable { vec![1; 6] } else { vec![] }),
        ),
        // Overlapping, duplicate and empty boxes, and a box covering a subchunk with other pieces
        (
            boxes(&[
                [1..3, 1..4],
                [3..4, 0..4],
                [2..4, 2..4],
                [0..0, 0..4],
                [1..3, 1..4],
            ]),
            // Nested: one planned decode per element subchunk of a box list, of its one, two or three pieces
            sizes(vec![4, 4, 10], vec![1, 1, 2, 2, 2, 2, 2, 3, 3]),
        ),
        // A subchunk covered by a single piece is planned as that subset
        (
            boxes(&[[2..4, 2..4], [0..2, 0..2]]),
            sizes(vec![4], if variable { vec![1; 4] } else { vec![] }),
        ),
        (vec![], vec![]),
    ]
}

/// The element indices of a box list.
fn box_indices(boxes: &Vec<ArraySubset>) -> Vec<Vec<u64>> {
    boxes
        .iter_indices()
        .map(|indices| indices.to_vec())
        .collect()
}

/// A box list whose subsets do not match its declared length or the shard.
struct BadBoxes {
    boxes: Vec<ArraySubset>,
    len: u64,
}

impl Indexer for BadBoxes {
    fn dimensionality(&self) -> usize {
        2
    }

    fn output_shape(&self) -> Vec<u64> {
        vec![self.len]
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn validate(&self, _array_shape: &[u64]) -> Result<(), IndexerError> {
        Ok(())
    }

    fn iter_indices(&self) -> Box<dyn IndexerIterator<Item = ArrayIndices>> {
        self.boxes.iter_indices()
    }

    fn iter_linearised_indices(
        &self,
        _array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = u64>>, IndexerError> {
        Ok(Box::new(std::iter::empty()))
    }

    fn iter_contiguous_linearised_indices(
        &self,
        _array_shape: &[u64],
    ) -> Result<Box<dyn IndexerIterator<Item = (u64, u64)>>, IndexerError> {
        Ok(Box::new(std::iter::empty()))
    }

    fn as_array_subsets(&self) -> Option<Vec<&dyn ArraySubsetTraits>> {
        self.boxes.as_array_subsets()
    }
}

/// Box lists whose boxes are out of bounds of the shard, or do not have the length of the indexer.
fn bad_boxes() -> Vec<BadBoxes> {
    vec![
        BadBoxes {
            boxes: vec![ArraySubset::new_with_ranges(&[3..5, 0..1])],
            len: 2,
        },
        BadBoxes {
            boxes: vec![ArraySubset::new_with_ranges(&[0..1])],
            len: 1,
        },
        BadBoxes {
            boxes: vec![ArraySubset::new_with_ranges(&[2..4, 2..4])],
            len: 3,
        },
        BadBoxes {
            boxes: vec![ArraySubset::new_with_ranges(&[2..4, 2..4])],
            len: 5,
        },
    ]
}

#[test]
#[allow(clippy::too_many_lines)]
fn sharding_box_list_batches() {
    let shape = vec![NonZeroU64::new(4).unwrap(); 2];
    for (variable, nested, location, concurrency, absent) in cases() {
        let fixture = fixture(variable, nested, location);
        let Fixture {
            codec,
            bytes,
            counts,
        } = &fixture;
        let options = CodecOptions::default();
        let resources = Resources::default().with_compute_target(concurrency);
        let input: Arc<dyn SyncBytesPartialDecoderTraits> = if absent {
            Arc::new((
                zarrs_storage::store::MemoryStore::new(),
                zarrs_storage::StoreKey::new("absent").unwrap(),
            ))
        } else {
            Arc::new(
                codec
                    .encode(bytes.clone(), &shape, &options, resources.compute())
                    .unwrap()
                    .into_vec(),
            )
        };
        let decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
            codec.clone(),
            input,
            &shape,
            &options,
            &resources,
        )
        .unwrap();
        for (boxes, sizes) in box_selections(nested, variable) {
            let sizes = if absent { vec![] } else { sizes };
            let expected = expected(&fixture, &box_indices(&boxes), absent);
            counts.reset();
            assert_eq!(
                decoder
                    .partial_decode(&boxes, &options, &resources)
                    .unwrap(),
                expected
            );
            counts.check(&sizes);
            for strided in [false, true].into_iter().filter(|_| !variable) {
                counts.reset();
                let (mut output, output_shape, subset) =
                    output_case(usize::try_from(Indexer::len(&boxes)).unwrap(), strided);
                decoder
                    .partial_decode_into(
                        &boxes,
                        &mut ArrayBytesTarget::Fixed(fixed_view(
                            &mut output,
                            &output_shape,
                            subset,
                        )),
                        &options,
                        &resources,
                    )
                    .unwrap();
                assert_eq!(output, expected_output(&expected, strided));
                counts.check(&sizes);
            }
        }
        // Mismatched targets are rejected before any subchunk is decoded
        if !variable {
            counts.reset();
            let boxes = &vec![ArraySubset::new_with_ranges(&[2..4, 1..3])];
            assert_mismatched_targets_rejected!(4, |target| decoder.partial_decode_into(
                boxes,
                &mut target,
                &options,
                &resources
            ));
            counts.check(&[]);
        }
        // Bad custom box lists of a stored shard are rejected without panicking or decoding a
        // subchunk. An absent shard is the fill value without reading its boxes, and a variable
        // size data type takes the element path, which does not check a custom indexer.
        counts.reset();
        for boxes in bad_boxes().into_iter().filter(|_| !absent && !variable) {
            assert!(
                decoder
                    .partial_decode(&boxes, &options, &resources)
                    .is_err()
            );
            let len = usize::try_from(boxes.len).unwrap();
            let (mut output, output_shape, subset) = output_case(len, false);
            assert!(
                decoder
                    .partial_decode_into(
                        &boxes,
                        &mut ArrayBytesTarget::Fixed(fixed_view(
                            &mut output,
                            &output_shape,
                            subset,
                        )),
                        &options,
                        &resources,
                    )
                    .is_err()
            );
        }
        counts.check(&[]);
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_sharding_box_list_batches() {
    let shape = vec![NonZeroU64::new(4).unwrap(); 2];
    for (variable, nested, location, concurrency, absent) in cases() {
        let fixture = fixture(variable, nested, location);
        let Fixture {
            codec,
            bytes,
            counts,
        } = &fixture;
        let options = CodecOptions::default();
        let resources = Resources::default().with_compute_target(concurrency);
        let input: Arc<dyn AsyncBytesPartialDecoderTraits> = if absent {
            Arc::new((
                zarrs_storage::store::MemoryStore::new(),
                zarrs_storage::StoreKey::new("absent").unwrap(),
            ))
        } else {
            Arc::new(
                codec
                    .encode(bytes.clone(), &shape, &options, resources.compute())
                    .unwrap()
                    .into_vec(),
            )
        };
        let decoder = crate::array::codec::test_helpers::bound_a2b_async_partial_decoder(
            codec.clone(),
            input,
            &shape,
            &options,
            &resources,
        )
        .await
        .unwrap();
        for (boxes, sizes) in box_selections(nested, variable) {
            let sizes = if absent { vec![] } else { sizes };
            let expected = expected(&fixture, &box_indices(&boxes), absent);
            counts.reset();
            assert_eq!(
                decoder
                    .partial_decode(&boxes, &options, &resources)
                    .await
                    .unwrap(),
                expected
            );
            counts.check(&sizes);
            for strided in [false, true].into_iter().filter(|_| !variable) {
                counts.reset();
                let (mut output, output_shape, subset) =
                    output_case(usize::try_from(Indexer::len(&boxes)).unwrap(), strided);
                decoder
                    .partial_decode_into(
                        &boxes,
                        &mut ArrayBytesTarget::Fixed(fixed_view(
                            &mut output,
                            &output_shape,
                            subset,
                        )),
                        &options,
                        &resources,
                    )
                    .await
                    .unwrap();
                assert_eq!(output, expected_output(&expected, strided));
                counts.check(&sizes);
            }
        }
        if !variable {
            counts.reset();
            let boxes = &vec![ArraySubset::new_with_ranges(&[2..4, 1..3])];
            assert_mismatched_targets_rejected!(4, |target| decoder
                .partial_decode_into(boxes, &mut target, &options, &resources)
                .await);
            counts.check(&[]);
        }
        counts.reset();
        for boxes in bad_boxes().into_iter().filter(|_| !absent && !variable) {
            assert!(
                decoder
                    .partial_decode(&boxes, &options, &resources)
                    .await
                    .is_err()
            );
        }
        counts.check(&[]);
    }
}

/// A box list of optional data, with a missing subchunk, reads as element by element.
#[test]
fn sharding_box_list_optional() {
    let shape = vec![NonZeroU64::new(4).unwrap(); 2];
    let data_type = data_type::uint8().to_optional();
    // The first subchunk is all missing, so it is not stored
    let values: Vec<Option<u8>> = (0..16u8)
        .map(|i| (![0, 1, 4, 5, 9].contains(&i)).then_some(i))
        .collect();
    let codec = ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap(); 2], &data_type)
        .build_arc()
        .with_context(
            data_type.clone(),
            Some(FillValue::from(None::<u8>)),
            &CodecSpecificOptions::default(),
        )
        .unwrap();
    let options = CodecOptions::default();
    let resources = Resources::default();
    let encoded = codec
        .encode(
            Option::<u8>::into_array_bytes(&data_type, values).unwrap(),
            &shape,
            &options,
            resources.compute(),
        )
        .unwrap()
        .into_vec();
    let decoder = crate::array::codec::test_helpers::bound_a2b_partial_decoder(
        codec,
        Arc::new(encoded),
        &shape,
        &options,
        &resources,
    )
    .unwrap();
    let boxes = vec![
        ArraySubset::new_with_ranges(&[0..2, 1..3]),
        ArraySubset::new_with_ranges(&[3..4, 0..4]),
        ArraySubset::new_with_ranges(&[1..2, 0..1]),
        ArraySubset::new_with_ranges(&[2..3, 1..2]),
    ];
    assert_eq!(
        decoder
            .partial_decode(&boxes, &options, &resources)
            .unwrap(),
        decoder
            .partial_decode(&box_indices(&boxes), &options, &resources)
            .unwrap()
    );
}
