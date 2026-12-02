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
            Reads::Present { mut slices, .. } => {
                Ok(Outcome::Value(TaskValue::Bytes(slices.pop().unwrap())))
            }
            Reads::Missing => Err(CodecError::Other("unexpected missing".into())),
        },
    );
    let TaskValue::Bytes(bytes) = drive(read_task, &handle, &options, &resources).unwrap() else {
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
            Reads::Present { mut slices, .. } => {
                Ok(Outcome::Value(TaskValue::Bytes(slices.pop().unwrap())))
            }
            Reads::Missing => Err(CodecError::Other("unexpected missing".into())),
        },
    );
    let TaskValue::Bytes(bytes) = async_drive(read_task, &handle, &options, &resources)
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
