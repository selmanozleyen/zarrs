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
