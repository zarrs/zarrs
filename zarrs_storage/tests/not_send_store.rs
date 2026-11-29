//! A `!Send` asynchronous store, which is supported where `MaybeSend` does not require `Send`.
//!
//! The test is empty in other builds; `just check_wasm` checks it on `wasm32-unknown-unknown`.
#![cfg(feature = "async")]
// The storage APIs take `Arc`s, which is the point of this test.
#![allow(clippy::arc_with_non_send_sync)]

maybe_send_sync::cfg_not_send! {

    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    use bytes::Bytes;
    use futures::executor::block_on;
    use futures::{stream, StreamExt};
    use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::storage_adapter::usage_log::UsageLogStorageAdapter;
    use zarrs_storage::{
        async_store_set_partial_many, AsyncMaybeBytesIterator, AsyncMultipartWriter,
        AsyncReadableStorageTraits, AsyncReadableWritableStorageTraits, AsyncWritableStorageTraits,
        CowBytes, MultipartCapabilities, MultipartPatch, OffsetBytesIterator, PartialReadOptions,
        StorageError, StorageHandle, StoreKey, StorePrefix, WriteHints, WritePayload,
    };

    /// A store holding its values behind an [`Rc`], so neither it nor its futures and streams are `Send`.
    #[derive(Default)]
    struct RcStore(Rc<RefCell<BTreeMap<StoreKey, Bytes>>>);

    struct RcMultipartWriter {
        store: Rc<RefCell<BTreeMap<StoreKey, Bytes>>>,
        key: StoreKey,
        buf: Vec<u8>,
    }

    #[maybe_send_sync::async_trait]
    impl AsyncMultipartWriter for RcMultipartWriter {
        async fn write(&mut self, part: CowBytes<'_>) -> Result<(), StorageError> {
            self.buf.extend_from_slice(&part);
            Ok(())
        }

        async fn patch(&mut self, offset: u64, bytes: CowBytes<'_>) -> Result<(), StorageError> {
            let start = usize::try_from(offset).unwrap();
            let end = start + bytes.len();
            if end > self.buf.len() {
                return Err(StorageError::Other("patch past end".to_string()));
            }
            self.buf[start..end].copy_from_slice(&bytes);
            Ok(())
        }

        async fn finish(self: Box<Self>) -> Result<(), StorageError> {
            self.store
                .borrow_mut()
                .insert(self.key, Bytes::from(self.buf));
            Ok(())
        }

        async fn abort(self: Box<Self>) -> Result<(), StorageError> {
            Ok(())
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for RcStore {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            let Some(value) = self.0.borrow().get(key).cloned() else {
                return Ok(None);
            };
            let value = Rc::new(value);
            let values = stream::iter(byte_ranges).map(move |byte_range| {
                let range = byte_range
                    .checked_range_usize(value.len())
                    .ok_or_else(|| StorageError::Other("invalid byte range".to_string()))?;
                Ok(value.slice(range))
            });
            Ok(Some(values.boxed_local()))
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            Ok(self.0.borrow().get(key).map(|value| value.len() as u64))
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[maybe_send_sync::async_trait]
    impl AsyncWritableStorageTraits for RcStore {
        async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
            self.0
                .borrow_mut()
                .insert(key.clone(), Bytes::copy_from_slice(&value));
            Ok(())
        }

        async fn set_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            offset_values: OffsetBytesIterator<'a>,
        ) -> Result<(), StorageError> {
            async_store_set_partial_many(self, key, offset_values).await
        }

        async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
            self.0.borrow_mut().remove(key);
            Ok(())
        }

        async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
            self.0.borrow_mut().retain(|key, _| !key.has_prefix(prefix));
            Ok(())
        }

        fn supports_set_partial(&self) -> bool {
            false
        }

        fn write_hints(&self) -> WriteHints {
            WriteHints::default().with_multipart(
                MultipartCapabilities::default()
                    .with_supported(true)
                    .with_patch(MultipartPatch::Anywhere),
            )
        }

        async fn set_multipart(
            &self,
            key: &StoreKey,
        ) -> Result<Box<dyn AsyncMultipartWriter>, StorageError> {
            Ok(Box::new(RcMultipartWriter {
                store: Rc::clone(&self.0),
                key: key.clone(),
                buf: Vec::new(),
            }))
        }

        async fn flush(&self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    async fn round_trip(store: Arc<dyn AsyncReadableWritableStorageTraits>) {
        let key = StoreKey::new("a/b").unwrap();
        store
            .set_payload(
                &key,
                WritePayload::Vectored(vec![
                    CowBytes::from(vec![0u8, 1]),
                    CowBytes::from(&[2u8, 3][..]),
                ]),
            )
            .await
            .unwrap();
        store.set_partial(&key, 4, vec![4u8].into()).await.unwrap();
        assert_eq!(
            store
                .get_partial(&key, ByteRange::FromStart(1, Some(3)))
                .await
                .unwrap()
                .unwrap(),
            Bytes::from_static(&[1, 2, 3])
        );
        let values = store
            .get_partial_many(
                &key,
                Box::new([ByteRange::FromStart(0, Some(1)), ByteRange::Suffix(1)].into_iter()),
            )
            .await
            .unwrap()
            .unwrap()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
            .await;
        assert_eq!(values, [Bytes::from_static(&[0]), Bytes::from_static(&[4])]);
        let (meta_stream, _meta) = store
            .get_partial_many_with_meta(
                &key,
                Box::new([ByteRange::Suffix(2)].into_iter()),
                &PartialReadOptions::default(),
            )
            .await
            .unwrap()
            .unwrap();
        let meta_values = meta_stream.map(Result::unwrap).collect::<Vec<_>>().await;
        assert_eq!(meta_values, [Bytes::from_static(&[3, 4])]);
        let mp_key = StoreKey::new("a/mp").unwrap();
        let mut writer = store.set_multipart(&mp_key).await.unwrap();
        writer.write(CowBytes::from(vec![0u8, 0])).await.unwrap();
        writer
            .write_payload(WritePayload::Vectored(vec![CowBytes::from(vec![2u8, 3])]))
            .await
            .unwrap();
        writer.patch(0, CowBytes::from(&[9u8, 8][..])).await.unwrap();
        writer.finish().await.unwrap();
        assert_eq!(
            store.get(&mp_key).await.unwrap().unwrap(),
            Bytes::from_static(&[9, 8, 2, 3])
        );
        store.erase(&mp_key).await.unwrap();
        store.erase(&key).await.unwrap();
        assert!(store.get(&key).await.unwrap().is_none());
    }

    #[test]
    fn not_send_store() {
        let store = Arc::new(RcStore::default());
        block_on(round_trip(store.clone()));
        block_on(round_trip(Arc::new(StorageHandle::new(store.clone()))));
        block_on(round_trip(Arc::new(PerformanceMetricsStorageAdapter::new(
            store.clone(),
        ))));
        block_on(round_trip(Arc::new(UsageLogStorageAdapter::new(
            store,
            Arc::new(Mutex::new(std::io::sink())),
            String::new,
        ))));
    }
}
