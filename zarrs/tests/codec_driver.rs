#![allow(missing_docs)]

use std::sync::Arc;

use zarrs::array::codec::driver::{drive, drive_write};
use zarrs::array::codec::plan::{ByteSource, Outcome, Reads, Task, TaskValue, WriteOp};
use zarrs::array::codec::stream::BytePayload;
use zarrs::array::codec::{
    CodecIoError, SyncBytesPartialDecoderTraits, SyncBytesPartialEncoderTraits,
};
use zarrs::array::{ArrayError, CodecError, CodecOptions, CowBytes, Resources};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{OffsetBytesIterator, StorageError, StoreKey, SyncWritableStorageTraits};

struct FailingHandle;

impl SyncBytesPartialDecoderTraits for FailingHandle {
    fn exists(&self) -> Result<bool, StorageError> {
        Err(StorageError::Other("read failed".into()))
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        _decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, StorageError> {
        Err(StorageError::Other("read failed".into()))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

impl SyncBytesPartialEncoderTraits for FailingHandle {
    fn erase(&self) -> Result<(), StorageError> {
        Err(StorageError::Other("erase failed".into()))
    }

    fn encode(
        &self,
        _bytes: CowBytes<'_>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        Err(StorageError::Other("write failed".into()))
    }

    fn partial_encode_many(
        &self,
        _offset_values: OffsetBytesIterator<CowBytes<'_>>,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<(), StorageError> {
        Err(StorageError::Other("partial write failed".into()))
    }

    fn supports_partial_encode(&self) -> bool {
        true
    }
}

#[test]
fn public_sync_drivers_and_error_separation() {
    let store = Arc::new(MemoryStore::new());
    let key = StoreKey::new("driver-test").unwrap();
    let handle = (store.clone(), key.clone());
    let options = CodecOptions::default();
    let resources = Resources::default();

    // Write via public drive_write, then read back via public drive.
    let write_task = Task::ready(Outcome::write(
        [WriteOp::Set(BytePayload::from(vec![10u8, 20, 30, 40]))],
        TaskValue::None,
    ));
    let written = drive_write(write_task, &handle, &options, &resources).unwrap();
    assert!(matches!(written, TaskValue::None));

    let read_task = Task::read(
        ByteSource::external(),
        [ByteRange::FromStart(1, Some(2))],
        |reads, _| match reads {
            Reads::Present { mut slices, .. } => Ok(Outcome::Value(TaskValue::Payload(
                BytePayload::Single(slices.pop().unwrap()),
            ))),
            Reads::Missing => Err(CodecError::Other("unexpected missing".into())),
        },
    );
    let TaskValue::Payload(BytePayload::Single(bytes)) =
        drive(read_task, &handle, &options, &resources).unwrap()
    else {
        panic!("expected bytes");
    };
    assert_eq!(bytes.as_ref(), &[20, 30]);

    // Storage failures surface as CodecIoError::Storage and convert to ArrayError::StorageError.
    let err = drive(
        Task::read(
            ByteSource::external(),
            [ByteRange::FromStart(0, Some(1))],
            |_, _| Ok(Outcome::done()),
        ),
        &FailingHandle,
        &options,
        &resources,
    )
    .unwrap_err();
    assert!(matches!(err, CodecIoError::Storage(StorageError::Other(_))));
    assert!(matches!(ArrayError::from(err), ArrayError::StorageError(_)));

    let write_err = drive_write(
        Task::ready(Outcome::write([WriteOp::Erase], TaskValue::None)),
        &FailingHandle,
        &options,
        &resources,
    )
    .unwrap_err();
    assert!(matches!(
        write_err,
        CodecIoError::Storage(StorageError::Other(_))
    ));

    // Codec failures surface as CodecIoError::Codec and convert to ArrayError::CodecError.
    let codec_err = drive(
        Task::compute(|_| Err(CodecError::InvalidChecksum)),
        &handle,
        &options,
        &resources,
    )
    .unwrap_err();
    assert!(matches!(
        codec_err,
        CodecIoError::Codec(CodecError::InvalidChecksum)
    ));
    assert!(matches!(
        ArrayError::from(codec_err),
        ArrayError::CodecError(CodecError::InvalidChecksum)
    ));

    // Byte handles return StorageError directly on invalid byte ranges.
    store.set(&key, vec![1u8, 2].into()).unwrap();
    let range_err = handle
        .partial_decode(ByteRange::FromStart(5, Some(1)), &options, &resources)
        .unwrap_err();
    assert!(matches!(range_err, StorageError::InvalidByteRangeError(_)));
}

#[cfg(feature = "async")]
#[tokio::test]
async fn public_async_drivers_and_error_separation() {
    use zarrs::array::codec::driver::{async_drive, async_drive_write};

    let store = Arc::new(MemoryStore::new());
    let key = StoreKey::new("async-driver-test").unwrap();
    let handle = (store, key);
    let options = CodecOptions::default();
    let resources = Resources::default();

    let write_task = Task::ready(Outcome::write(
        [WriteOp::Set(BytePayload::from(vec![1u8, 2, 3, 4]))],
        TaskValue::None,
    ));
    let _ = async_drive_write(write_task, &handle, &options, &resources)
        .await
        .unwrap();

    let read_task = Task::read(
        ByteSource::external(),
        [ByteRange::Suffix(2)],
        |reads, _| match reads {
            Reads::Present { mut slices, .. } => Ok(Outcome::Value(TaskValue::Payload(
                BytePayload::Single(slices.pop().unwrap()),
            ))),
            Reads::Missing => Err(CodecError::Other("unexpected missing".into())),
        },
    );
    let TaskValue::Payload(BytePayload::Single(bytes)) =
        async_drive(read_task, &handle, &options, &resources)
            .await
            .unwrap()
    else {
        panic!("expected bytes");
    };
    assert_eq!(bytes.as_ref(), &[3, 4]);

    let storage_err = async_drive(
        Task::read(
            ByteSource::external(),
            [ByteRange::FromStart(10, Some(1))],
            |_, _| Ok(Outcome::done()),
        ),
        &handle,
        &options,
        &resources,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        storage_err,
        CodecIoError::Storage(StorageError::InvalidByteRangeError(_))
    ));

    let codec_err = async_drive(
        Task::compute(|_| Err(CodecError::InvalidChecksum)),
        &handle,
        &options,
        &resources,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        codec_err,
        CodecIoError::Codec(CodecError::InvalidChecksum)
    ));
}

#[derive(Debug)]
struct SingleWriteIndexedChild;

impl zarrs::array::codec::plan::IndexedTasks<'static> for SingleWriteIndexedChild {
    fn len(&self) -> usize {
        1
    }

    fn step(
        &self,
        _index: usize,
    ) -> Result<zarrs::array::codec::plan::ChildStep<'static>, CodecError> {
        Ok(zarrs::array::codec::plan::ChildStep::Compute)
    }

    fn compute(
        &self,
        _index: usize,
        _reads: Reads<'static>,
        _ctx: &zarrs::array::codec::plan::ComputeCtx,
    ) -> Result<Outcome<'static>, CodecError> {
        Ok(Outcome::write(
            [WriteOp::Set(BytePayload::from(vec![9u8]))],
            TaskValue::None,
        ))
    }
}

fn single_child_write_forks() -> [Task<'static>; 2] {
    let tasks_fork = Task::ready(Outcome::Fork {
        children: zarrs::array::codec::plan::Children::Tasks(vec![Task::ready(Outcome::write(
            [WriteOp::Set(BytePayload::from(vec![9u8]))],
            TaskValue::None,
        ))]),
        join: None,
    });
    let indexed_fork = Task::ready(Outcome::Fork {
        children: zarrs::array::codec::plan::Children::Indexed(Arc::new(SingleWriteIndexedChild)),
        join: None,
    });
    [tasks_fork, indexed_fork]
}

#[test]
fn sync_drive_write_rejects_single_child_unjoined_fork_write() {
    use zarrs::storage::SyncReadableStorageTraits;

    let store = Arc::new(MemoryStore::new());
    let key = StoreKey::new("fork-write-sync").unwrap();
    let handle = (store.clone(), key.clone());
    let options = CodecOptions::default();
    let resources = Resources::default();

    for task in single_child_write_forks() {
        let err = drive_write(task, &handle, &options, &resources).unwrap_err();
        assert!(matches!(err, CodecIoError::Codec(CodecError::Other(_))));
        assert!(store.get(&key).unwrap().is_none());
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_drive_write_rejects_single_child_unjoined_fork_write() {
    use zarrs::array::codec::driver::async_drive_write;
    use zarrs::storage::AsyncReadableStorageTraits;
    use zarrs::storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };

    struct TokioSpawnBlocking;
    impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
        async fn spawn_blocking<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            tokio::task::spawn_blocking(f).await.unwrap()
        }
    }

    let store = Arc::new(SyncToAsyncStorageAdapter::new(
        Arc::new(MemoryStore::new()),
        TokioSpawnBlocking,
    ));
    let key = StoreKey::new("fork-write-async").unwrap();
    let handle = (store.clone(), key.clone());
    let options = CodecOptions::default();
    let resources = Resources::default();

    for task in single_child_write_forks() {
        let err = async_drive_write(task, &handle, &options, &resources)
            .await
            .unwrap_err();
        assert!(matches!(err, CodecIoError::Codec(CodecError::Other(_))));
        assert!(store.get(&key).await.unwrap().is_none());
    }
}
