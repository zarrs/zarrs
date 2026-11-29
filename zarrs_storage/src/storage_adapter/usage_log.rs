//! A storage transformer which prints function calls.

use std::io::Write;
use std::sync::{Arc, Mutex};

use itertools::Itertools;

use crate::byte_range::{ByteOffset, ByteRange, ByteRangeIterator};
#[cfg(feature = "async")]
use crate::{
    AsyncBytesIterator, AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncMultipartWriter,
    AsyncReadableStorageTraits, AsyncWritableStorageTraits,
};
use crate::{
    Bytes, CowBytes, MaybeBytes, MaybeSend, MaybeSync, OffsetBytesIterator, PartialReadMeta,
    PartialReadOptions, ReadHints, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes,
    StorePrefix, SyncBytesIterator, SyncListableStorageTraits, SyncMaybeBytesIterator,
    SyncMultipartWriter, SyncReadableStorageTraits, SyncWritableStorageTraits, WriteHints,
    WritePayload,
};

/// This trait combines `Write`, `MaybeSend`, and `MaybeSync`
/// as they cannot be combined together directly in function signatures.
pub trait WriteMaybeSendSync: Write + MaybeSend + MaybeSync {}
impl<T: Write + MaybeSend + MaybeSync> WriteMaybeSendSync for T {}

struct DebugBytesWithOffsets<'a>(&'a StoreKey, ByteOffset, usize);

impl core::fmt::Debug for DebugBytesWithOffsets<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(f, "(key={} offset={} len={})", self.0, self.1, self.2)
    }
}

struct UsageLogMultipartWriter<TWriter> {
    writer: TWriter,
    handle: Arc<Mutex<dyn WriteMaybeSendSync>>,
    prefix_func: fn() -> String,
    key: StoreKey,
}

fn log_line(
    handle: &Mutex<dyn WriteMaybeSendSync>,
    prefix_func: fn() -> String,
    line: std::fmt::Arguments<'_>,
) -> Result<(), StorageError> {
    let mut handle = handle
        .lock()
        .map_err(|_| StorageError::from("usage log lock is poisoned"))?;
    writeln!(handle, "{}{line}", prefix_func())?;
    Ok(())
}

impl<TWriter> UsageLogMultipartWriter<TWriter> {
    fn log_line(&self, line: std::fmt::Arguments<'_>) -> Result<(), StorageError> {
        log_line(&self.handle, self.prefix_func, line)
    }
}

impl SyncMultipartWriter for UsageLogMultipartWriter<Box<dyn SyncMultipartWriter>> {
    fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        let len = part.len();
        let result = self.writer.write(part);
        self.log_line(format_args!(
            "multipart_write({}, len={len}) -> {result:?}",
            self.key
        ))?;
        result
    }

    fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        let len = payload.len();
        let result = self.writer.write_payload(payload);
        self.log_line(format_args!(
            "multipart_write_payload({}, len={len}) -> {result:?}",
            self.key
        ))?;
        result
    }

    fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        let len = bytes.len();
        let result = self.writer.patch(offset, bytes);
        self.log_line(format_args!(
            "multipart_patch({}, offset={offset}, len={len}) -> {result:?}",
            self.key
        ))?;
        result
    }

    fn finish(self: Box<Self>) -> Result<(), StorageError> {
        let Self {
            writer,
            handle,
            prefix_func,
            key,
        } = *self;
        let result = writer.finish();
        log_line(
            &handle,
            prefix_func,
            format_args!("multipart_finish({key}) -> {result:?}"),
        )?;
        result
    }

    fn abort(self: Box<Self>) -> Result<(), StorageError> {
        let Self {
            writer,
            handle,
            prefix_func,
            key,
        } = *self;
        let result = writer.abort();
        log_line(
            &handle,
            prefix_func,
            format_args!("multipart_abort({key}) -> {result:?}"),
        )?;
        result
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl AsyncMultipartWriter for UsageLogMultipartWriter<Box<dyn AsyncMultipartWriter>> {
    async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
        let len = part.len();
        let result = self.writer.write(part).await;
        self.log_line(format_args!(
            "multipart_write({}, len={len}) -> {result:?}",
            self.key
        ))?;
        result
    }

    async fn write_payload(&mut self, payload: WritePayload<'_>) -> Result<(), StorageError> {
        let len = payload.len();
        let result = self.writer.write_payload(payload).await;
        self.log_line(format_args!(
            "multipart_write_payload({}, len={len}) -> {result:?}",
            self.key
        ))?;
        result
    }

    async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
        let len = bytes.len();
        let result = self.writer.patch(offset, bytes).await;
        self.log_line(format_args!(
            "multipart_patch({}, offset={offset}, len={len}) -> {result:?}",
            self.key
        ))?;
        result
    }

    async fn finish(self: Box<Self>) -> Result<(), StorageError> {
        let Self {
            writer,
            handle,
            prefix_func,
            key,
        } = *self;
        let result = writer.finish().await;
        log_line(
            &handle,
            prefix_func,
            format_args!("multipart_finish({key}) -> {result:?}"),
        )?;
        result
    }

    async fn abort(self: Box<Self>) -> Result<(), StorageError> {
        let Self {
            writer,
            handle,
            prefix_func,
            key,
        } = *self;
        let result = writer.abort().await;
        log_line(
            &handle,
            prefix_func,
            format_args!("multipart_abort({key}) -> {result:?}"),
        )?;
        result
    }
}

/// The usage log storage transformer. Logs storage method calls.
///
/// It is intended to aid in debugging and optimising performance by revealing storage access patterns.
///
/// ### Example (log to stdout)
/// ```rust
/// # use std::sync::{Arc, Mutex};
/// # use zarrs_storage::store::MemoryStore;
/// # use zarrs_storage::storage_adapter::usage_log::UsageLogStorageAdapter;
/// let store = Arc::new(MemoryStore::new());
/// let log_writer = Arc::new(Mutex::new(
///     // std::io::BufWriter::new(
///     std::io::stdout(),
///     //    )
/// ));
/// let store = Arc::new(UsageLogStorageAdapter::new(store, log_writer, || {
///     chrono::Utc::now().format("[%T%.3f] ").to_string()
/// }));
/// ````
///
/// Applying array methods with the above [`UsageLogStorageAdapter`] prints outputs like:
/// ```text
/// [23:41:19.885] set(group/array/c/1/0, len=140) -> Ok(())
/// [23:41:19.885] get_partial_many(group/array/c/0/0, [-36..-0]) -> len=Ok([36])
/// [23:41:19.886] get_partial_many(group/array/c/0/0, [52..104]) -> len=Ok([52])
/// [23:41:19.887] get(group/array/c/1/0) -> len=Ok(140)
/// [23:41:19.891] get(zarr.json) -> len=Ok(0)
/// [23:41:19.891] list_dir() -> (keys:[], prefixes:[group/])
/// [23:41:19.891] get(group/zarr.json) -> len=Ok(86)
/// [23:41:19.891] list_dir(group/) -> (keys:[group/zarr.json], prefixes:[group/array/])
/// [23:41:19.891] get(group/array/zarr.json) -> len=Ok(1315)
/// [23:41:19.892] list() -> [group/array/c/0/0, group/array/c/1/0, group/array/zarr.json, group/zarr.json]
/// ```
pub struct UsageLogStorageAdapter<TStorage: ?Sized> {
    storage: Arc<TStorage>,
    handle: Arc<Mutex<dyn WriteMaybeSendSync>>,
    prefix_func: fn() -> String,
}

impl<TStorage: ?Sized> core::fmt::Debug for UsageLogStorageAdapter<TStorage> {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        writeln!(f, "usage log")
    }
}

impl<TStorage: ?Sized> UsageLogStorageAdapter<TStorage> {
    /// Create a new usage log storage adapter.
    pub fn new(
        storage: Arc<TStorage>,
        handle: Arc<Mutex<dyn WriteMaybeSendSync>>,
        prefix_func: fn() -> String,
    ) -> Self {
        Self {
            storage,
            handle,
            prefix_func,
        }
    }
}

impl<TStorage: ?Sized + SyncReadableStorageTraits> SyncReadableStorageTraits
    for UsageLogStorageAdapter<TStorage>
{
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let result = self.storage.get(key);
        writeln!(
            self.handle.lock().unwrap(),
            "{}get({key}) -> len={:?}",
            (self.prefix_func)(),
            result.as_ref().map(|v| v.as_ref().map_or(0, Bytes::len))
        )?;
        result
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let byte_ranges = byte_ranges.collect::<Vec<ByteRange>>();
        let result = self
            .storage
            .get_partial_many(key, Box::new(byte_ranges.iter().copied()))?;
        let result = if let Some(result) = result {
            let mut values = Vec::with_capacity(result.size_hint().0);
            for value in result {
                values.push(value?);
            }
            Some(values)
        } else {
            None
        };
        writeln!(
            self.handle.lock().unwrap(),
            "{}get_partial_many({key}, [{}]) -> len={:?}",
            (self.prefix_func)(),
            byte_ranges.iter().format(", "),
            result
                .as_ref()
                .map_or(vec![], |v| v.iter().map(Bytes::len).collect_vec())
        )?;
        if let Some(result) = result {
            Ok(Some(Box::new(result.into_iter().map(Ok))))
        } else {
            Ok(None)
        }
    }

    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        let byte_ranges = byte_ranges.collect::<Vec<ByteRange>>();
        let result = self.storage.get_partial_many_with_meta(
            key,
            Box::new(byte_ranges.iter().copied()),
            options,
        )?;
        let result = if let Some((result, meta)) = result {
            let mut values = Vec::with_capacity(result.size_hint().0);
            for value in result {
                values.push(value?);
            }
            Some((values, meta))
        } else {
            None
        };
        writeln!(
            self.handle
                .lock()
                .map_err(|_| StorageError::from("usage log lock is poisoned"))?,
            "{}get_partial_many_with_meta({key}, [{}], if_match={:?}) -> len={:?}, meta={:?}",
            (self.prefix_func)(),
            byte_ranges.iter().format(", "),
            options.if_match,
            result
                .as_ref()
                .map_or(vec![], |(v, _)| v.iter().map(Bytes::len).collect_vec()),
            result.as_ref().map(|(_, m)| m),
        )?;
        if let Some((result, meta)) = result {
            Ok(Some((Box::new(result.into_iter().map(Ok)), meta)))
        } else {
            Ok(None)
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let result = self.storage.size_key(key);
        writeln!(
            self.handle.lock().unwrap(),
            "{}size_key({key}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.storage.read_hints()
    }
}

impl<TStorage: ?Sized + SyncListableStorageTraits> SyncListableStorageTraits
    for UsageLogStorageAdapter<TStorage>
{
    fn list(&self) -> Result<StoreKeys, StorageError> {
        let result = self.storage.list();
        writeln!(
            self.handle.lock().unwrap(),
            "{}list() -> [{}]",
            (self.prefix_func)(),
            result.as_ref().unwrap_or(&vec![]).iter().format(", ")
        )?;
        result
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        let result = self.storage.list_prefix(prefix);
        writeln!(
            self.handle.lock().unwrap(),
            "{}list_prefix({prefix}) -> [{}]",
            (self.prefix_func)(),
            result.as_ref().unwrap_or(&vec![]).iter().format(", ")
        )?;
        result
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let result = self.storage.list_dir(prefix);
        writeln!(
            self.handle.lock().unwrap(),
            "{}list_dir({prefix}) -> (keys:[{}], prefixes:[{}])",
            (self.prefix_func)(),
            result.as_ref().map_or(String::new(), |skp| skp
                .keys()
                .iter()
                .format(", ")
                .to_string()),
            result.as_ref().map_or(String::new(), |skp| skp
                .prefixes()
                .iter()
                .format(", ")
                .to_string()),
        )?;
        result
    }

    fn size(&self) -> Result<u64, StorageError> {
        let result = self.storage.size();
        writeln!(
            self.handle.lock().unwrap(),
            "{}size() -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let result: Result<u64, StorageError> = self.storage.size_prefix(prefix);
        writeln!(
            self.handle.lock().unwrap(),
            "{}size_prefix({prefix}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }
}

impl<TStorage: ?Sized + SyncWritableStorageTraits> SyncWritableStorageTraits
    for UsageLogStorageAdapter<TStorage>
{
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let len = value.len();
        let result = self.storage.set(key, value);
        writeln!(
            self.handle.lock().unwrap(),
            "{}set({key}, len={}) -> {result:?}",
            (self.prefix_func)(),
            len
        )?;
        result
    }

    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        let len = value.len();
        let result = self.storage.set_payload(key, value);
        log_line(
            &self.handle,
            self.prefix_func,
            format_args!("set_payload({key}, len={len}) -> {result:?}"),
        )?;
        result
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        let offset_values: Vec<_> = offset_values.collect();
        let result = self
            .storage
            .set_partial_many(key, Box::new(offset_values.iter().cloned()));
        writeln!(
            self.handle.lock().unwrap(),
            "{}set_partial_many({:?}) -> {result:?}",
            (self.prefix_func)(),
            offset_values
                .into_iter()
                .map(|(offset, bytes)| DebugBytesWithOffsets(key, offset, bytes.len()))
                .collect_vec()
        )?;
        result
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        let result = self.storage.erase(key);
        writeln!(
            self.handle.lock().unwrap(),
            "{}erase({key}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        let result = self.storage.erase_many(keys);
        writeln!(
            self.handle.lock().unwrap(),
            "{}erase_many([{}]) -> {result:?}",
            (self.prefix_func)(),
            keys.iter().format(", ")
        )?;
        result
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        let result = self.storage.erase_prefix(prefix);
        writeln!(
            self.handle.lock().unwrap(),
            "{}erase_prefix({prefix}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.storage.write_hints()
    }

    fn flush(&self) -> Result<(), StorageError> {
        let result = self.storage.flush();
        log_line(
            &self.handle,
            self.prefix_func,
            format_args!("flush() -> {result:?}"),
        )?;
        result
    }

    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        let result = self.storage.set_multipart(key);
        log_line(
            &self.handle,
            self.prefix_func,
            format_args!("set_multipart({key}) -> {:?}", result.as_ref().map(|_| ())),
        )?;
        Ok(Box::new(UsageLogMultipartWriter {
            writer: result?,
            handle: Arc::clone(&self.handle),
            prefix_func: self.prefix_func,
            key: key.clone(),
        }))
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncReadableStorageTraits> AsyncReadableStorageTraits
    for UsageLogStorageAdapter<TStorage>
{
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let result = self.storage.get(key).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}get({key}) -> len={:?}",
            (self.prefix_func)(),
            result.as_ref().map(|v| v.as_ref().map_or(0, Bytes::len))
        )?;
        result
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        use futures::{stream, StreamExt};

        let byte_ranges = byte_ranges.collect::<Vec<ByteRange>>();
        let result = self
            .storage
            .get_partial_many(key, Box::new(byte_ranges.iter().copied()))
            .await?;
        let result = if let Some(mut result) = result {
            let mut values = Vec::with_capacity(result.size_hint().0);
            while let Some(value) = result.next().await {
                values.push(value?);
            }
            Some(values)
        } else {
            None
        };
        writeln!(
            self.handle.lock().unwrap(),
            "{}get_partial_many({key}, [{}]) -> len={:?}",
            (self.prefix_func)(),
            byte_ranges.iter().format(", "),
            result
                .as_ref()
                .map_or(vec![], |v| v.iter().map(Bytes::len).collect_vec())
        )?;
        if let Some(result) = result {
            Ok(Some(Box::pin(stream::iter(result.into_iter().map(Ok)))))
        } else {
            Ok(None)
        }
    }

    async fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(AsyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        use futures::{stream, StreamExt};

        let byte_ranges = byte_ranges.collect::<Vec<ByteRange>>();
        let result = self
            .storage
            .get_partial_many_with_meta(key, Box::new(byte_ranges.iter().copied()), options)
            .await?;
        let result = if let Some((mut result, meta)) = result {
            let mut values = Vec::with_capacity(result.size_hint().0);
            while let Some(value) = result.next().await {
                values.push(value?);
            }
            Some((values, meta))
        } else {
            None
        };
        writeln!(
            self.handle
                .lock()
                .map_err(|_| StorageError::from("usage log lock is poisoned"))?,
            "{}get_partial_many_with_meta({key}, [{}], if_match={:?}) -> len={:?}, meta={:?}",
            (self.prefix_func)(),
            byte_ranges.iter().format(", "),
            options.if_match,
            result
                .as_ref()
                .map_or(vec![], |(v, _)| v.iter().map(Bytes::len).collect_vec()),
            result.as_ref().map(|(_, m)| m),
        )?;
        if let Some((result, meta)) = result {
            Ok(Some((
                Box::pin(stream::iter(result.into_iter().map(Ok))),
                meta,
            )))
        } else {
            Ok(None)
        }
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let result = self.storage.size_key(key).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}size_key({key}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }

    fn read_hints(&self) -> ReadHints {
        self.storage.read_hints()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncListableStorageTraits> AsyncListableStorageTraits
    for UsageLogStorageAdapter<TStorage>
{
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        let keys = self.storage.list().await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}list() -> [{}]",
            (self.prefix_func)(),
            keys.as_ref().unwrap_or(&vec![]).iter().format(", "),
        )?;
        keys
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        let result = self.storage.list_prefix(prefix).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}list_prefix({prefix}) -> [{}]",
            (self.prefix_func)(),
            result.as_ref().unwrap_or(&vec![]).iter().format(", ")
        )?;
        result
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let result = self.storage.list_dir(prefix).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}list_dir({prefix}) -> (keys:[{}], prefixes:[{}])",
            (self.prefix_func)(),
            result.as_ref().map_or(String::new(), |skp| skp
                .keys()
                .iter()
                .format(", ")
                .to_string()),
            result.as_ref().map_or(String::new(), |skp| skp
                .prefixes()
                .iter()
                .format(", ")
                .to_string()),
        )?;
        result
    }

    async fn size(&self) -> Result<u64, StorageError> {
        let result = self.storage.size().await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}size() -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let result: Result<u64, StorageError> = self.storage.size_prefix(prefix).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}size_prefix({prefix}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncWritableStorageTraits> AsyncWritableStorageTraits
    for UsageLogStorageAdapter<TStorage>
{
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let len = value.len();
        let result = self.storage.set(key, value).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}set({key}, len={}) -> {result:?}",
            (self.prefix_func)(),
            len
        )?;
        result
    }

    async fn set_payload(
        &self,
        key: &StoreKey,
        value: WritePayload<'_>,
    ) -> Result<(), StorageError> {
        let len = value.len();
        let result = self.storage.set_payload(key, value).await;
        log_line(
            &self.handle,
            self.prefix_func,
            format_args!("set_payload({key}, len={len}) -> {result:?}"),
        )?;
        result
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        let offset_values: Vec<_> = offset_values.collect();
        let result = self
            .storage
            .set_partial_many(key, Box::new(offset_values.iter().cloned()))
            .await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}set_partial_many({:?}) -> {result:?}",
            (self.prefix_func)(),
            offset_values
                .into_iter()
                .map(|(offset, bytes)| DebugBytesWithOffsets(key, offset, bytes.len()))
                .collect_vec()
        )?;
        result
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        let result = self.storage.erase(key).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}erase({key}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    async fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        let result = self.storage.erase_many(keys).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}erase_many([{}]) -> {result:?}",
            (self.prefix_func)(),
            keys.iter().format(", ")
        )?;
        result
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        let result = self.storage.erase_prefix(prefix).await;
        writeln!(
            self.handle.lock().unwrap(),
            "{}erase_prefix({prefix}) -> {result:?}",
            (self.prefix_func)()
        )?;
        result
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }

    fn write_hints(&self) -> WriteHints {
        self.storage.write_hints()
    }

    async fn flush(&self) -> Result<(), StorageError> {
        let result = self.storage.flush().await;
        log_line(
            &self.handle,
            self.prefix_func,
            format_args!("flush() -> {result:?}"),
        )?;
        result
    }

    async fn set_multipart(
        &self,
        key: &StoreKey,
    ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
        let result = self.storage.set_multipart(key).await;
        log_line(
            &self.handle,
            self.prefix_func,
            format_args!("set_multipart({key}) -> {:?}", result.as_ref().map(|_| ())),
        )?;
        Ok(Box::new(UsageLogMultipartWriter {
            writer: result?,
            handle: Arc::clone(&self.handle),
            prefix_func: self.prefix_func,
            key: key.clone(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::store::MemoryStore;
    use crate::store_test;

    #[test]
    fn usage_log() {
        let store = Arc::new(MemoryStore::new());
        let log_writer = Arc::new(Mutex::new(
            // std::io::BufWriter::new(
            std::io::stdout(),
            //    )
        ));
        let store = Arc::new(UsageLogStorageAdapter::new(store, log_writer, || {
            chrono::Utc::now().format("[%T%.3f] ").to_string()
        }));
        store_test::store_write(&store).unwrap();
        store_test::store_read(&store).unwrap();
        store_test::store_list(&store).unwrap();
        store_test::store_list_size(&store).unwrap();
    }
}
