#![allow(missing_docs)]
use ambisync::ambisync;
use std::{error::Error, sync::Arc};
#[ambisync]
use zarrs::array::async_retrieve_chunk_selections_into;
use zarrs::array::{
    ArrayBuilder, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArraySubset, ChunkRead, Resources,
    data_type,
};
#[ambisync]
use zarrs::storage::AsyncReadableStorage;
mod common;
use common::TestStore;

fn target<'a>(output: &'a mut [u8], shape: &[u64]) -> ArrayBytesTarget<'a> {
    // SAFETY: the unique view covers the whole byte buffer.
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(
            unsafe_cell_slice::UnsafeCellSlice::new(output),
            1,
            shape,
            ArraySubset::new_with_shape(shape),
        )
        .unwrap()
    };
    ArrayBytesTarget::Fixed(view)
}

#[ambisync::test]
async fn async_chunk_reads() -> Result<(), Box<dyn Error>> {
    let store = Arc::new(TestStore::default());
    let reader: AsyncReadableStorage = store.clone();
    let array = ArrayBuilder::new(vec![6, 2], vec![2, 2], data_type::uint8(), 42u8)
        .build(store.clone(), "/example")?;
    let resources = Resources::default();
    for i in 0..2 {
        let start = u8::try_from(i * 4)?;
        array
            .async_store_chunk(
                &[i, 0],
                &[start, start + 1, start + 2, start + 3],
                &resources,
            )
            .await?;
    }
    let piece = |i, src, dst| ChunkRead {
        key: array.chunk_key(&[i, 0]).unwrap(),
        shape: array.chunk_shape(&[i, 0]).unwrap(),
        source: ArraySubset::new_with_ranges(&[src, 0..2]),
        destination: ArraySubset::new_with_ranges(&[dst, 0..2]),
    };
    let reads = [
        piece(0, 1..2, 2..3),
        piece(0, 1..2, 0..1),
        piece(1, 0..2, 3..5),
        piece(2, 0..2, 5..7),
    ];
    let mut out = [99; 14];
    async_retrieve_chunk_selections_into(
        &reader,
        &array.codecs_bound(),
        &reads,
        &mut target(&mut out, &[7, 2]),
        2,
        array.codec_options(),
        &resources,
    )
    .await?;
    assert_eq!(out, [2, 3, 99, 99, 2, 3, 4, 5, 6, 7, 42, 42, 42, 42]);
    let mut singleton = piece(0, 0..1, 0..1);
    singleton.destination = ArraySubset::new_with_ranges(&[0..1, 0..1, 0..2]);
    async_retrieve_chunk_selections_into(
        &reader,
        &array.codecs_bound(),
        &[singleton],
        &mut target(&mut out, &[7, 1, 2]),
        1,
        array.codec_options(),
        &resources,
    )
    .await?;
    assert_eq!(out[..2], [0, 1]);
    store.reset();
    let original = out;
    let mut inconsistent = piece(0, 0..1, 2..3);
    inconsistent.shape = vec![1u64.try_into()?, 4u64.try_into()?];
    let other = ArrayBuilder::new(vec![6, 2], vec![2, 2], data_type::uint16(), 42u16)
        .build(store.clone(), "/example")?;
    assert!(
        async_retrieve_chunk_selections_into(
            &reader,
            &other.codecs_bound(),
            &[piece(0, 0..2, 0..2)],
            &mut target(&mut out, &[7, 2]),
            1,
            other.codec_options(),
            &resources,
        )
        .await
        .is_err()
    );
    assert!(store.take_operations().is_empty());
    for reads in [
        vec![piece(0, 0..2, 0..2), inconsistent],
        vec![
            piece(0, 0..2, 0..2),
            piece(1, 0..2, 2..4),
            piece(2, 0..2, 1..3),
        ],
        vec![piece(0, 0..2, 1..3), piece(1, 0..2, 0..2)],
        vec![piece(0, 1..3, 0..2)],
        vec![piece(0, 0..2, 6..8)],
        vec![piece(0, 0..2, 0..1)],
    ] {
        assert!(
            async_retrieve_chunk_selections_into(
                &reader,
                &array.codecs_bound(),
                &reads,
                &mut target(&mut out, &[7, 2]),
                2,
                array.codec_options(),
                &resources
            )
            .await
            .is_err()
        );
        assert_eq!(out, original);
        assert!(store.take_operations().is_empty());
    }
    Ok(())
}

#[cfg(feature = "zstd")]
#[ambisync::test]
async fn async_reuse_decoder_for_repeated_key() -> Result<(), Box<dyn Error>> {
    let store = Arc::new(TestStore::default());
    let reader: AsyncReadableStorage = store.clone();
    let array = ArrayBuilder::new(vec![2, 2], vec![2, 2], data_type::uint8(), 0u8)
        .bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::ZstdCodec::new(
            1, false,
        ))])
        .build(store.clone(), "/example")?;
    let resources = Resources::default();
    array
        .async_store_chunk(&[0, 0], &[0u8, 1, 2, 3], &resources)
        .await?;
    let mut reads = Vec::new();
    for row in [1, 0] {
        reads.push(ChunkRead {
            key: array.chunk_key(&[0, 0])?,
            shape: array.chunk_shape(&[0, 0])?,
            source: ArraySubset::new_with_ranges(&[0..2, row..row + 1]),
            destination: ArraySubset::new_with_ranges(&[0..2, 1 - row..2 - row]),
        });
    }
    let mut out = [0; 4];
    store.reset();
    async_retrieve_chunk_selections_into(
        &reader,
        &array.codecs_bound(),
        &reads,
        &mut target(&mut out, &[2, 2]),
        2,
        array.codec_options(),
        &resources,
    )
    .await?;
    assert_eq!(out, [1, 0, 3, 2]);
    assert_eq!(
        store
            .take_operations()
            .iter()
            .filter(|(_, op)| matches!(op, common::Operation::Read(_)))
            .count(),
        1
    );
    Ok(())
}
