#![cfg(all(feature = "read-pipeline", not(target_arch = "wasm32")))]
#![allow(missing_docs)]

use futures::executor::block_on;
use std::{
    sync::{Arc, mpsc},
    time::Duration,
};
use zarrs::{
    array::{
        CodecError,
        codec::read_pipeline::{ReadPipeline, ReadSource},
    },
    storage::{
        StoreKey, SyncReadableStorage, SyncWritableStorageTraits, byte_range::ByteRange,
        store::MemoryStore,
    },
};

const WHOLE: ByteRange = ByteRange::FromStart(0, None);

fn memory_store_fixture() -> (Arc<MemoryStore>, StoreKey) {
    let store = Arc::new(MemoryStore::new());
    let key = StoreKey::new("x").unwrap();
    store.set(&key, vec![1, 2, 3, 4].into()).unwrap();
    (store, key)
}

#[test]
fn read_can_finish_while_decode_is_busy() -> Result<(), CodecError> {
    let (store, key) = memory_store_fixture();
    let store: SyncReadableStorage = store;
    let pool = ReadPipeline::new(1, 1, 8)?;
    let (started, waiting) = tokio::sync::oneshot::channel();
    let (ready, next) = mpsc::channel();
    let mut total = 0;
    let output = &mut total;
    pool.scope(ReadSource::Sync(&store), |session| {
        block_on(async {
            let first = session.fetch_range(&key, WHOLE, 4).await?.unwrap();
            let decode = session.run_on_decode_worker(move || {
                started.send(()).unwrap();
                let second: u8 = next.recv_timeout(Duration::from_secs(5)).unwrap();
                *output = first.bytes()[0] + second;
                Ok(())
            });
            let read = async {
                waiting.await.unwrap();
                let block = session
                    .fetch_range(&key, ByteRange::Suffix(2), 0)
                    .await?
                    .unwrap();
                assert_eq!(block.object_size(), Some(4));
                ready.send(block.bytes()[0]).unwrap();
                Ok(())
            };
            futures::try_join!(decode, read)?;
            Ok(())
        })
    })?;
    assert_eq!(total, 4);
    Ok(())
}

#[test]
fn over_budget_reads_are_exclusive_and_errors_release_capacity() -> Result<(), CodecError> {
    let (store, key) = memory_store_fixture();
    let store: SyncReadableStorage = store;
    ReadPipeline::new(2, 2, 1)?.scope(ReadSource::Sync(&store), |session| {
        block_on(async {
            let first = session.fetch_range(&key, WHOLE, 4).await?.unwrap();
            let second = session.fetch_range(&key, WHOLE, 4);
            futures::pin_mut!(second);
            assert!(futures::poll!(&mut second).is_pending());
            drop(first);
            let block = second.await?.unwrap();
            let failure = session
                .run_on_decode_worker(move || {
                    drop(block);
                    Err::<(), _>(CodecError::from("failed"))
                })
                .await;
            assert!(failure.is_err());
            assert!(
                session
                    .fetch_range(&StoreKey::new("absent").unwrap(), WHOLE, 4)
                    .await?
                    .is_none()
            );
            Ok(())
        })
    })
}

#[cfg(feature = "async")]
#[tokio::test]
async fn native_read_on_current_thread_runtime() -> Result<(), CodecError> {
    let (store, key) = memory_store_fixture();
    let store: zarrs::storage::AsyncReadableStorage = store;
    let pool = ReadPipeline::new(2, 1, 1024)?;
    let value = pool
        .run_async(&store, async |session| {
            let data = session
                .fetch_range(&key, ByteRange::FromStart(1, Some(2)), 0)
                .await?
                .unwrap();
            session
                .run_on_decode_worker(move || Ok(data.bytes().to_vec()))
                .await
        })
        .await?;
    assert_eq!(value, [2, 3]);
    Ok(())
}

use zarrs::array::{
    ArrayBuilder, ArraySubset, CodecOptions, Resources,
    codec::read_pipeline::{ChunkReader, ChunkSelection},
    data_type,
};

#[test]
fn borrow_a_chunk_for_two_slices() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(MemoryStore::new());
    let array =
        ArrayBuilder::new(vec![8], vec![8], data_type::uint8(), 0u8).build(store.clone(), "/a")?;
    array.store_chunk(&[0], &[0u8, 1, 2, 3, 4, 5, 6, 7], &Resources::default())?;
    let store: SyncReadableStorage = store;
    let mut out = [0u8; 4];
    let consume = |decoded: Option<&[u8]>| {
        let bytes = decoded.unwrap();
        out[..2].copy_from_slice(&bytes[1..3]);
        out[2..].copy_from_slice(&bytes[5..7]);
        Ok(())
    };
    let reader = ChunkReader::new(array.codecs_bound(), CodecOptions::default(), 0);
    let request = (array.chunk_key(&[0])?, array.chunk_shape(&[0])?, consume);
    ReadPipeline::new(1, 1, 16)?.scope(ReadSource::Sync(&store), |s| {
        block_on(reader.read_chunks(s, vec![request]))
    })?;
    assert_eq!(out, [1, 2, 5, 6]);
    Ok(())
}

#[test]
fn raw_window_and_missing_value() -> Result<(), Box<dyn std::error::Error>> {
    struct Window<'a>(&'a mut [u8; 2]);
    impl ChunkSelection for Window<'_> {
        fn raw_read_window(&mut self) -> Option<ArraySubset> {
            ArraySubset::new_with_start_shape(vec![1], vec![2]).ok()
        }
        fn consume_decoded_chunk(self, decoded: Option<&[u8]>) -> Result<(), CodecError> {
            self.0.copy_from_slice(decoded.unwrap_or(&[42, 42]));
            Ok(())
        }
    }
    let store = Arc::new(MemoryStore::new());
    let array =
        ArrayBuilder::new(vec![8], vec![4], data_type::uint8(), 42u8).build(store.clone(), "/a")?;
    array.store_chunk(&[0], &[1u8, 2, 3, 4], &Resources::default())?;
    let store: SyncReadableStorage = store;
    let mut a = [0u8; 2];
    let mut b = [0u8; 2];
    let requests = vec![
        (
            array.chunk_key(&[0])?,
            array.chunk_shape(&[0])?,
            Window(&mut a),
        ),
        (
            array.chunk_key(&[1])?,
            array.chunk_shape(&[1])?,
            Window(&mut b),
        ),
    ];
    let reader = ChunkReader::new(array.codecs_bound(), CodecOptions::default(), 0);
    ReadPipeline::new(2, 2, 1)?.scope(ReadSource::Sync(&store), |s| {
        block_on(reader.read_chunks(s, requests))
    })?;
    assert_eq!(a, [2, 3]);
    assert_eq!(b, [42, 42]);
    Ok(())
}

#[cfg(all(feature = "async", feature = "zstd"))]
#[tokio::test]
async fn reduce_compressed_data_on_decode_worker() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![4], vec![4], data_type::uint8(), 0u8)
        .bytes_to_bytes_codecs(vec![Arc::new(zarrs::array::codec::ZstdCodec::new(
            1, false,
        ))])
        .build(store.clone(), "/a")?;
    array.store_chunk(&[0], &[1u8, 2, 3, 4], &Resources::default())?;
    let store: zarrs::storage::AsyncReadableStorage = store;
    let reader = ChunkReader::new(array.codecs_bound(), CodecOptions::default(), 4);
    let request = (
        array.chunk_key(&[0])?,
        array.chunk_shape(&[0])?,
        |decoded: Option<&[u8]>| {
            assert_eq!(decoded.unwrap().iter().sum::<u8>(), 10);
            Ok(())
        },
    );
    let pipeline = ReadPipeline::new(2, 1, 16)?;
    pipeline
        .run_async(&store, async move |s| {
            reader.read_chunks(s, vec![request]).await
        })
        .await?;
    Ok(())
}

#[test]
fn shard_consumer_handles_sparse_and_full_coverage() -> Result<(), Box<dyn std::error::Error>> {
    use std::{collections::BTreeMap, sync::Mutex};
    use zarrs::array::{ArrayIndices, ChunkShape, chunk_grid::RegularBoundedChunkGrid};
    struct Take<'a> {
        wanted: &'a [u64],
        output: &'a Mutex<[u8; 4]>,
    }
    impl ChunkSelection for Take<'_> {
        fn split_by_subchunk(
            &self,
            _: &RegularBoundedChunkGrid,
            _: &ChunkShape,
        ) -> Result<Option<BTreeMap<ArrayIndices, Self>>, CodecError> {
            Ok(Some(
                self.wanted
                    .chunks(1)
                    .map(|wanted| {
                        (
                            ArrayIndices::from(wanted),
                            Self {
                                wanted,
                                output: self.output,
                            },
                        )
                    })
                    .collect(),
            ))
        }
        fn consume_decoded_chunk(self, decoded: Option<&[u8]>) -> Result<(), CodecError> {
            for &i in self.wanted {
                self.output.lock().unwrap()[usize::try_from(i).unwrap()] =
                    decoded.map_or(0, |b| b[1]);
            }
            Ok(())
        }
    }
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![16], vec![8], data_type::uint8(), 0u8)
        .subchunk_shape(vec![2])
        .build(store.clone(), "/a")?;
    array.store_chunk(&[0], &[1u8, 2, 3, 4, 0, 0, 7, 8], &Resources::default())?;
    let store: SyncReadableStorage = store;
    let reader = ChunkReader::new(array.codecs_bound(), CodecOptions::default(), 0);
    let pool = ReadPipeline::new(1, 2, 1)?;
    for (key, wanted, expected) in [
        (0, &[0, 2, 3][..], [2, 99, 0, 8]),
        (0, &[0, 1, 2, 3][..], [2, 4, 0, 8]),
        (1, &[1, 3][..], [99, 0, 99, 0]),
    ] {
        let output = Mutex::new([99; 4]);
        let request = (
            array.chunk_key(&[key])?,
            array.chunk_shape(&[key])?,
            Take {
                wanted,
                output: &output,
            },
        );
        pool.scope(ReadSource::Sync(&store), |s| {
            block_on(reader.read_chunks(s, vec![request]))
        })?;
        assert_eq!(output.into_inner().unwrap(), expected);
    }
    Ok(())
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_error_drains_submitted_decodes() -> Result<(), CodecError> {
    let (store, _) = memory_store_fixture();
    let store: zarrs::storage::AsyncReadableStorage = store;
    let pool = ReadPipeline::new(1, 1, 8)?;
    let (started, waiting) = tokio::sync::oneshot::channel();
    let (release, blocked) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    let batch = pool.run_async(&store, async move |s| {
        let job = s.run_on_decode_worker(move || {
            started.send(()).unwrap();
            blocked.recv_timeout(Duration::from_secs(5)).unwrap();
            done.send(()).unwrap();
            Ok(())
        });
        futures::pin_mut!(job);
        assert!(futures::poll!(&mut job).is_pending());
        Err::<(), _>(CodecError::from("driver failed"))
    });
    futures::pin_mut!(batch);
    assert!(futures::poll!(&mut batch).is_pending());
    waiting.await.unwrap();
    assert!(futures::poll!(&mut batch).is_pending());
    release.send(()).unwrap();
    assert!(batch.await.is_err());
    finished.try_recv().unwrap();
    Ok(())
}
