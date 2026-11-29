use std::error::Error;

use crate::byte_range::ByteRange;
#[cfg(feature = "async")]
use crate::{AsyncListableStorageTraits, AsyncReadableStorageTraits, AsyncWritableStorageTraits};
use crate::{
    CowBytes, MultipartPatch, ObjectVersion, PartialReadOptions, StorageError, StoreKey,
    StorePrefix, SyncListableStorageTraits, SyncReadableStorageTraits, SyncWritableStorageTraits,
    WritePayload,
};

#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// Create a store with the following data
/// ```text
/// - a/
///   - b [0, 1, 2, 3]
///   - c [0]
///   - d/
///     - e
///   - f/
///     - g
///     - h
/// - i/
///   - j/
///     - k [0, 1]
/// ```
pub fn store_write<T: SyncWritableStorageTraits>(store: &T) -> Result<(), Box<dyn Error>> {
    store.erase_prefix(&StorePrefix::root())?;

    store.set(&"a/b".try_into()?, vec![255, 255, 255].into())?;
    store.set_partial(&"a/b".try_into()?, 1, vec![1, 2].into())?;
    store.set_partial(&"a/b".try_into()?, 3, vec![3].into())?;
    store.set_partial(&"a/b".try_into()?, 0, vec![0].into())?;

    store.set(&"a/c".try_into()?, vec![0].into())?;
    store.set(&"a/d/e".try_into()?, vec![].into())?;
    store.set(&"a/f/g".try_into()?, vec![].into())?;
    store.set(&"a/f/h".try_into()?, vec![].into())?;
    let borrowed = [1u8];
    store.set_payload(
        &"i/j/k".try_into()?,
        WritePayload::Vectored(vec![
            vec![0].into(),
            CowBytes::new(),
            (&borrowed[..]).into(),
        ]),
    )?;

    store.set(&"erase".try_into()?, vec![].into())?;
    store.erase(&"erase".try_into()?)?;
    store.erase(&"erase".try_into()?)?; // succeeds

    store.set(&"erase_many_0".try_into()?, vec![].into())?;
    store.set(&"erase_many_1".try_into()?, vec![].into())?;
    store.erase_many(&["erase_many_0".try_into()?, "erase_many_1".try_into()?])?;

    store.set(&"erase_prefix/0".try_into()?, vec![].into())?;
    store.set(&"erase_prefix/1".try_into()?, vec![].into())?;
    store.erase_prefix(&"erase_prefix/".try_into()?)?;

    Ok(())
}

#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// Read from the store and check the data matches the expected values after [`store_write`].
pub fn store_read<T: SyncReadableStorageTraits>(store: &T) -> Result<(), Box<dyn Error>> {
    assert!(store.get(&"notfound".try_into()?)?.is_none());
    assert!(store.size_key(&"notfound".try_into()?)?.is_none());
    assert_eq!(
        store.get(&"a/b".try_into()?)?,
        Some(vec![0, 1, 2, 3].into())
    );
    assert_eq!(store.size_key(&"a/b".try_into()?)?, Some(4));
    assert_eq!(store.size_key(&"a/c".try_into()?)?, Some(1));
    assert_eq!(store.size_key(&"i/j/k".try_into()?)?, Some(2));
    assert_eq!(
        store
            .get_partial_many(
                &"a/b".try_into()?,
                Box::new([ByteRange::FromStart(1, Some(1)), ByteRange::Suffix(1)].into_iter())
            )?
            .unwrap()
            .collect::<Result<Vec<_>, _>>()?,
        vec![vec![1], vec![3]]
    );
    assert_eq!(
        store.get_partial(&"a/b".try_into()?, ByteRange::FromStart(1, None))?,
        Some(vec![1, 2, 3].into())
    );
    assert_eq!(
        store.get_partial(&"a/b".try_into()?, ByteRange::Suffix(2))?,
        Some(vec![2, 3].into())
    );
    assert_eq!(
        store.get_partial(&"i/j/k".try_into()?, ByteRange::FromStart(1, Some(1)))?,
        Some(vec![1].into())
    );
    assert!(store
        .get_partial(&"a/b".try_into()?, ByteRange::FromStart(1, Some(10)))
        .is_err());
    assert_eq!(
        store
            .get_partial(&"notfound".try_into()?, ByteRange::FromStart(1, Some(10)))
            .unwrap(),
        None
    );

    // Partial reads with metadata and conditional options
    let read_hints = store.read_hints();
    let (bytes, meta) = store
        .get_partial_many_with_meta(
            &"a/b".try_into()?,
            Box::new([ByteRange::FromStart(1, Some(1)), ByteRange::Suffix(1)].into_iter()),
            &PartialReadOptions::default(),
        )?
        .unwrap();
    assert_eq!(
        bytes.collect::<Result<Vec<_>, _>>()?,
        vec![vec![1], vec![3]]
    );
    if read_hints.reports_size_on_partial_read {
        assert_eq!(meta.total_size, Some(4));
    }
    assert!(store
        .get_partial_many_with_meta(
            &"notfound".try_into()?,
            Box::new([ByteRange::Suffix(1)].into_iter()),
            &PartialReadOptions::default(),
        )?
        .is_none());
    let wrong_version = ObjectVersion::new("non-matching-version");
    let conditional = store.get_partial_many_with_meta(
        &"a/b".try_into()?,
        Box::new([ByteRange::FromStart(0, Some(1))].into_iter()),
        &PartialReadOptions::default().with_if_match(Some(&wrong_version)),
    );
    if read_hints.supports_conditional_read {
        assert!(matches!(
            conditional,
            Err(StorageError::PreconditionFailed(_))
        ));
        if let Some(version) = meta.version.as_ref() {
            let (matched, _) = store
                .get_partial_many_with_meta(
                    &"a/b".try_into()?,
                    Box::new([ByteRange::FromStart(0, Some(2))].into_iter()),
                    &PartialReadOptions::default().with_if_match(Some(version)),
                )?
                .unwrap();
            assert_eq!(matched.collect::<Result<Vec<_>, _>>()?, vec![vec![0, 1]]);
        }
    } else {
        assert!(matches!(conditional, Err(StorageError::Unsupported(_))));
    }

    Ok(())
}

#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// List the store and check the data matches the expected values after [`store_write`].
pub fn store_list<T: SyncListableStorageTraits>(store: &T) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        store.list()?,
        &[
            "a/b".try_into()?,
            "a/c".try_into()?,
            "a/d/e".try_into()?,
            "a/f/g".try_into()?,
            "a/f/h".try_into()?,
            "i/j/k".try_into()?
        ]
    );

    assert_eq!(
        store.list_prefix(&"".try_into()?)?,
        &[
            "a/b".try_into()?,
            "a/c".try_into()?,
            "a/d/e".try_into()?,
            "a/f/g".try_into()?,
            "a/f/h".try_into()?,
            "i/j/k".try_into()?
        ]
    );

    assert_eq!(
        store.list_prefix(&"a/".try_into()?)?,
        &[
            "a/b".try_into()?,
            "a/c".try_into()?,
            "a/d/e".try_into()?,
            "a/f/g".try_into()?,
            "a/f/h".try_into()?
        ]
    );
    assert_eq!(
        store.list_prefix(&"i/".try_into()?)?,
        &["i/j/k".try_into()?]
    );
    assert_eq!(store.list_prefix(&"notfound/".try_into()?)?, &[]);

    {
        let list_dir = store.list_dir(&"a/".try_into()?)?;
        assert_eq!(list_dir.keys(), &["a/b".try_into()?, "a/c".try_into()?,]);
        assert_eq!(
            list_dir.prefixes(),
            &["a/d/".try_into()?, "a/f/".try_into()?,]
        );
    }
    {
        let list_dir = store.list_dir(&"notfound/".try_into()?)?;
        assert_eq!(list_dir.keys(), &[]);
        assert_eq!(list_dir.prefixes(), &[]);
    }
    Ok(())
}

/// Check that size aggregation methods return the expected number of bytes after [`store_write`].
///
/// This test is not applicable to stores that perform compression or transformation of values.
#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
pub fn store_list_size<T: SyncListableStorageTraits>(store: &T) -> Result<(), Box<dyn Error>> {
    assert_eq!(store.size()?, 7);
    assert_eq!(store.size_prefix(&"a/".try_into()?)?, 5);
    assert_eq!(store.size_prefix(&"i/".try_into()?)?, 2);
    assert_eq!(store.size_prefix(&"notfound/".try_into()?)?, 0);
    Ok(())
}

#[cfg(feature = "async")]
#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// Create a store with the following data
/// ```text
/// - a/
///   - b [0, 1, 2, 3]
///   - c [0]
///   - d/
///     - e
///   - f/
///     - g
///     - h
/// - i/
///   - j/
///     - k [0, 1]
/// ```
pub async fn async_store_write<T: AsyncWritableStorageTraits>(
    store: &T,
) -> Result<(), Box<dyn Error>> {
    store.erase_prefix(&StorePrefix::root()).await?;

    store
        .set(&"a/b".try_into()?, vec![255, 255, 255].into())
        .await?;
    store
        .set_partial(&"a/b".try_into()?, 1, vec![1, 2].into())
        .await?;
    store
        .set_partial(&"a/b".try_into()?, 3, vec![3].into())
        .await?;

    store
        .set_partial(&"a/b".try_into()?, 0, vec![0].into())
        .await?;

    store.set(&"a/c".try_into()?, vec![0].into()).await?;
    store.set(&"a/d/e".try_into()?, vec![].into()).await?;
    store.set(&"a/f/g".try_into()?, vec![].into()).await?;
    store.set(&"a/f/h".try_into()?, vec![].into()).await?;
    let borrowed = [1u8];
    store
        .set_payload(
            &"i/j/k".try_into()?,
            WritePayload::Vectored(vec![
                vec![0].into(),
                CowBytes::new(),
                (&borrowed[..]).into(),
            ]),
        )
        .await?;

    store.set(&"erase".try_into()?, vec![].into()).await?;
    store.erase(&"erase".try_into()?).await?;
    store.erase(&"erase".try_into()?).await?; // succeeds

    store
        .set(&"erase_many_0".try_into()?, vec![].into())
        .await?;
    store
        .set(&"erase_many_1".try_into()?, vec![].into())
        .await?;
    store
        .erase_many(&["erase_many_0".try_into()?, "erase_many_1".try_into()?])
        .await?;

    store
        .set(&"erase_prefix/0".try_into()?, vec![].into())
        .await?;
    store
        .set(&"erase_prefix/1".try_into()?, vec![].into())
        .await?;
    store.erase_prefix(&"erase_prefix/".try_into()?).await?;

    Ok(())
}

#[cfg(feature = "async")]
#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// Read from the store and check the data matches the expected values after [`async_store_write`].
pub async fn async_store_read<T: AsyncReadableStorageTraits>(
    store: &T,
) -> Result<(), Box<dyn Error>> {
    use futures::TryStreamExt;

    assert!(store.get(&"notfound".try_into()?).await?.is_none());
    assert!(store.size_key(&"notfound".try_into()?).await?.is_none());
    assert_eq!(
        store.get(&"a/b".try_into()?).await?,
        Some(vec![0, 1, 2, 3].into())
    );
    assert_eq!(store.size_key(&"a/b".try_into()?).await?, Some(4));
    assert_eq!(store.size_key(&"a/c".try_into()?).await?, Some(1));
    assert_eq!(store.size_key(&"i/j/k".try_into()?).await?, Some(2));
    assert_eq!(
        store
            .get_partial_many(
                &"a/b".try_into()?,
                Box::new([ByteRange::FromStart(1, Some(1)), ByteRange::Suffix(1)].into_iter())
            )
            .await?
            .unwrap()
            .try_collect::<Vec<_>>()
            .await?,
        vec![vec![1], vec![3]]
    );
    assert_eq!(
        store
            .get_partial(&"a/b".try_into()?, ByteRange::FromStart(1, None))
            .await?,
        Some(vec![1, 2, 3].into())
    );
    assert_eq!(
        store
            .get_partial(&"a/b".try_into()?, ByteRange::Suffix(2))
            .await?,
        Some(vec![2, 3].into())
    );
    assert_eq!(
        store
            .get_partial(&"i/j/k".try_into()?, ByteRange::FromStart(1, Some(1)))
            .await?,
        Some(vec![1].into())
    );
    assert!(store
        .get_partial(&"a/b".try_into()?, ByteRange::FromStart(1, Some(10)))
        .await
        .is_err());
    assert_eq!(
        store
            .get_partial(&"notfound".try_into()?, ByteRange::FromStart(1, Some(10)))
            .await
            .unwrap(),
        None
    );

    // Partial reads with metadata and conditional options
    let read_hints = store.read_hints();
    let (bytes, meta) = store
        .get_partial_many_with_meta(
            &"a/b".try_into()?,
            Box::new([ByteRange::FromStart(1, Some(1)), ByteRange::Suffix(1)].into_iter()),
            &PartialReadOptions::default(),
        )
        .await?
        .unwrap();
    assert_eq!(bytes.try_collect::<Vec<_>>().await?, vec![vec![1], vec![3]]);
    if read_hints.reports_size_on_partial_read {
        assert_eq!(meta.total_size, Some(4));
    }
    assert!(store
        .get_partial_many_with_meta(
            &"notfound".try_into()?,
            Box::new([ByteRange::Suffix(1)].into_iter()),
            &PartialReadOptions::default(),
        )
        .await?
        .is_none());
    let wrong_version = ObjectVersion::new("non-matching-version");
    let conditional = store
        .get_partial_many_with_meta(
            &"a/b".try_into()?,
            Box::new([ByteRange::FromStart(0, Some(1))].into_iter()),
            &PartialReadOptions::default().with_if_match(Some(&wrong_version)),
        )
        .await;
    if read_hints.supports_conditional_read {
        assert!(matches!(
            conditional,
            Err(StorageError::PreconditionFailed(_))
        ));
        if let Some(version) = meta.version.as_ref() {
            let (matched, _) = store
                .get_partial_many_with_meta(
                    &"a/b".try_into()?,
                    Box::new([ByteRange::FromStart(0, Some(2))].into_iter()),
                    &PartialReadOptions::default().with_if_match(Some(version)),
                )
                .await?
                .unwrap();
            assert_eq!(matched.try_collect::<Vec<_>>().await?, vec![vec![0, 1]]);
        }
    } else {
        assert!(matches!(conditional, Err(StorageError::Unsupported(_))));
    }

    Ok(())
}

#[cfg(feature = "async")]
#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// List the store and check the data matches the expected values after [`async_store_write`].
pub async fn async_store_list<T: AsyncListableStorageTraits>(
    store: &T,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        store.list().await?,
        &[
            "a/b".try_into()?,
            "a/c".try_into()?,
            "a/d/e".try_into()?,
            "a/f/g".try_into()?,
            "a/f/h".try_into()?,
            "i/j/k".try_into()?
        ]
    );

    assert_eq!(
        store.list_prefix(&"".try_into()?).await?,
        &[
            "a/b".try_into()?,
            "a/c".try_into()?,
            "a/d/e".try_into()?,
            "a/f/g".try_into()?,
            "a/f/h".try_into()?,
            "i/j/k".try_into()?
        ]
    );

    assert_eq!(
        store.list_prefix(&"a/".try_into()?).await?,
        &[
            "a/b".try_into()?,
            "a/c".try_into()?,
            "a/d/e".try_into()?,
            "a/f/g".try_into()?,
            "a/f/h".try_into()?
        ]
    );
    assert_eq!(
        store.list_prefix(&"i/".try_into()?).await?,
        &["i/j/k".try_into()?]
    );
    assert_eq!(store.list_prefix(&"notfound/".try_into()?).await?, &[]);

    {
        let list_dir = store.list_dir(&"a/".try_into()?).await?;
        assert_eq!(list_dir.keys(), &["a/b".try_into()?, "a/c".try_into()?,]);
        assert_eq!(
            list_dir.prefixes(),
            &["a/d/".try_into()?, "a/f/".try_into()?,]
        );
    }
    {
        let list_dir = store.list_dir(&"notfound/".try_into()?).await?;
        assert_eq!(list_dir.keys(), &[]);
        assert_eq!(list_dir.prefixes(), &[]);
    }
    Ok(())
}

#[cfg(feature = "async")]
/// Check that size aggregation methods return the expected number of bytes after [`store_write`].
///
/// This test is not applicable to stores that perform compression or transformation of values.
#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
pub async fn async_store_list_size<T: AsyncListableStorageTraits>(
    store: &T,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(store.size().await?, 7);
    assert_eq!(store.size_prefix(&"a/".try_into()?).await?, 5);
    assert_eq!(store.size_prefix(&"i/".try_into()?).await?, 2);
    assert_eq!(store.size_prefix(&"notfound/".try_into()?).await?, 0);
    Ok(())
}

#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// Check multipart writes with [`SyncWritableStorageTraits::set_multipart`] under `multipart/`.
pub fn store_multipart<
    T: SyncReadableStorageTraits + SyncWritableStorageTraits + SyncListableStorageTraits,
>(
    store: &T,
) -> Result<(), Box<dyn Error>> {
    let prefix: StorePrefix = "multipart/".try_into()?;
    store.erase_prefix(&prefix)?;
    let key = |name: &str| StoreKey::new(format!("multipart/{name}"));

    let hints = store.write_hints();
    if !hints.multipart.supported {
        let err = match store.set_multipart(&key("unsupported")?) {
            Ok(_) => {
                panic!("set_multipart succeeded despite write_hints().multipart.supported == false")
            }
            Err(err) => err,
        };
        assert!(
            matches!(err, StorageError::Unsupported(_)),
            "expected StorageError::Unsupported, got {err:?}"
        );
        return Ok(());
    }

    // Write parts including empty and borrowed slices; bytes must stay invisible until finish.
    let borrowed = [6u8, 7];
    let mut writer = store.set_multipart(&key("a")?)?;
    writer.write(vec![0, 1, 2].into())?;
    writer.write(vec![].into())?;
    writer.write_payload(WritePayload::Single(vec![3].into()))?;
    writer.write_payload(WritePayload::Vectored(vec![
        vec![4, 5].into(),
        CowBytes::new(),
        (&borrowed[..]).into(),
    ]))?;
    writer.write_payload(WritePayload::Vectored(vec![]))?;
    assert!(store.get(&key("a")?)?.is_none());
    writer.finish()?;
    assert_eq!(
        store.get(&key("a")?)?,
        Some(vec![0, 1, 2, 3, 4, 5, 6, 7].into())
    );

    // Empty value (zero parts)
    store.set_multipart(&key("empty")?)?.finish()?;
    assert_eq!(store.get(&key("empty")?)?, Some(vec![].into()));

    // Replacing an existing value: old value stays readable until finish.
    let mut writer = store.set_multipart(&key("a")?)?;
    writer.write(vec![9; 3].into())?;
    assert_eq!(
        store.get(&key("a")?)?,
        Some(vec![0, 1, 2, 3, 4, 5, 6, 7].into())
    );
    writer.finish()?;
    assert_eq!(store.get(&key("a")?)?, Some(vec![9; 3].into()));

    // Abort and Drop preserve existing values and leave absent keys absent.
    let mut writer = store.set_multipart(&key("a")?)?;
    writer.write(vec![1].into())?;
    writer.abort()?;
    let mut writer = store.set_multipart(&key("a")?)?;
    writer.write(vec![2].into())?;
    drop(writer);
    let mut writer = store.set_multipart(&key("aborted")?)?;
    writer.write(vec![1].into())?;
    writer.abort()?;
    let mut writer = store.set_multipart(&key("dropped")?)?;
    writer.write(vec![1].into())?;
    drop(writer);
    assert_eq!(store.get(&key("a")?)?, Some(vec![9; 3].into()));
    assert!(store.get(&key("aborted")?)?.is_none());
    assert!(store.get(&key("dropped")?)?.is_none());

    let mut expected_keys = vec![key("a")?, key("empty")?];

    // Patch semantics according to WriteHints::multipart.patch
    match hints.multipart.patch {
        MultipartPatch::Unsupported => {
            let mut writer = store.set_multipart(&key("patch_unsupported")?)?;
            writer.write(vec![0, 1, 2, 3].into())?;
            assert!(matches!(
                writer.patch(0, vec![9].into()),
                Err(StorageError::Unsupported(_))
            ));
            let _ = writer.abort();
            assert!(store.get(&key("patch_unsupported")?)?.is_none());
        }
        MultipartPatch::Prefix(max_prefix) => {
            // Small value (also exercises total written bytes < min_part_size when min_part_size > 0).
            let small_len = usize::try_from(max_prefix.min(8)).unwrap();
            let k_small = key("patch_prefix_small")?;
            let mut writer = store.set_multipart(&k_small)?;
            writer.write(vec![0u8; small_len].into())?;
            if small_len >= 4 {
                writer.patch(0, vec![9, 8].into())?;
                writer.patch(2, vec![7].into())?;
                assert!(writer.patch(small_len as u64, vec![1].into()).is_err());
            }
            assert!(store.get(&k_small)?.is_none());
            writer.finish()?;
            let mut expected = vec![0u8; small_len];
            if small_len >= 4 {
                expected[0] = 9;
                expected[1] = 8;
                expected[2] = 7;
            }
            assert_eq!(store.get(&k_small)?, Some(expected.into()));
            expected_keys.push(k_small);

            // Multi-part value exceeding max_prefix (skipped only if max_prefix is huge).
            if (6..=16 * 1024 * 1024).contains(&max_prefix) {
                let prefix_len = usize::try_from(max_prefix).unwrap();
                let tail_len = 64usize;
                let k_large = key("patch_prefix_large")?;
                let mut writer = store.set_multipart(&k_large)?;
                writer.write(vec![0xAAu8; prefix_len].into())?;
                writer.write(vec![0xBBu8; tail_len].into())?;
                assert!(store.get(&k_large)?.is_none());
                writer.patch(0, vec![1, 2, 3, 4].into())?;
                writer.patch(max_prefix - 2, vec![5, 6].into())?;
                assert!(writer.patch(max_prefix, vec![9].into()).is_err());
                writer.finish()?;
                let got = store.get(&k_large)?.unwrap();
                assert_eq!(got.len(), prefix_len + tail_len);
                assert_eq!(&got[..4], &[1, 2, 3, 4]);
                assert!(got[4..prefix_len - 2].iter().all(|&b| b == 0xAA));
                assert_eq!(&got[prefix_len - 2..prefix_len], &[5, 6]);
                assert!(got[prefix_len..].iter().all(|&b| b == 0xBB));
                expected_keys.push(k_large);
            }
        }
        MultipartPatch::Anywhere => {
            let k_any = key("patch_anywhere")?;
            let mut writer = store.set_multipart(&k_any)?;
            writer.write(vec![0, 0].into())?;
            writer.write_payload(WritePayload::Vectored(vec![
                vec![1, 2].into(),
                vec![3, 4, 5].into(),
            ]))?;
            writer.patch(0, vec![9, 8].into())?;
            writer.patch(3, vec![7].into())?;
            writer.patch(5, vec![6, 5].into())?;
            assert!(writer.patch(6, vec![1, 2].into()).is_err());
            assert!(writer.patch(8, vec![1].into()).is_err());
            assert!(store.get(&k_any)?.is_none());
            writer.finish()?;
            assert_eq!(store.get(&k_any)?, Some(vec![9, 8, 1, 7, 3, 6, 5].into()));
            expected_keys.push(k_any);
        }
    }

    expected_keys.sort();
    let mut listed = store.list_prefix(&prefix)?;
    listed.sort();
    assert_eq!(listed, expected_keys);
    assert_eq!(store.list_dir(&prefix)?.keys().len(), expected_keys.len());
    store.erase_prefix(&prefix)?;
    Ok(())
}

#[cfg(feature = "async")]
#[allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
/// Check multipart writes with [`AsyncWritableStorageTraits::set_multipart`] under `multipart/`.
pub async fn async_store_multipart<
    T: AsyncReadableStorageTraits + AsyncWritableStorageTraits + AsyncListableStorageTraits,
>(
    store: &T,
) -> Result<(), Box<dyn Error>> {
    let prefix: StorePrefix = "multipart/".try_into()?;
    store.erase_prefix(&prefix).await?;
    let key = |name: &str| StoreKey::new(format!("multipart/{name}"));

    let hints = store.write_hints();
    if !hints.multipart.supported {
        let err = match store.set_multipart(&key("unsupported")?).await {
            Ok(_) => {
                panic!("set_multipart succeeded despite write_hints().multipart.supported == false")
            }
            Err(err) => err,
        };
        assert!(
            matches!(err, StorageError::Unsupported(_)),
            "expected StorageError::Unsupported, got {err:?}"
        );
        return Ok(());
    }

    // Write parts including empty and borrowed slices; bytes must stay invisible until finish.
    let borrowed = [6u8, 7];
    let mut writer = store.set_multipart(&key("a")?).await?;
    writer.write(vec![0, 1, 2].into()).await?;
    writer.write(vec![].into()).await?;
    writer
        .write_payload(WritePayload::Single(vec![3].into()))
        .await?;
    writer
        .write_payload(WritePayload::Vectored(vec![
            vec![4, 5].into(),
            CowBytes::new(),
            (&borrowed[..]).into(),
        ]))
        .await?;
    writer.write_payload(WritePayload::Vectored(vec![])).await?;
    assert!(store.get(&key("a")?).await?.is_none());
    writer.finish().await?;
    assert_eq!(
        store.get(&key("a")?).await?,
        Some(vec![0, 1, 2, 3, 4, 5, 6, 7].into())
    );

    // Empty value (zero parts)
    store.set_multipart(&key("empty")?).await?.finish().await?;
    assert_eq!(store.get(&key("empty")?).await?, Some(vec![].into()));

    // Replacing an existing value: old value stays readable until finish.
    let mut writer = store.set_multipart(&key("a")?).await?;
    writer.write(vec![9; 3].into()).await?;
    assert_eq!(
        store.get(&key("a")?).await?,
        Some(vec![0, 1, 2, 3, 4, 5, 6, 7].into())
    );
    writer.finish().await?;
    assert_eq!(store.get(&key("a")?).await?, Some(vec![9; 3].into()));

    // Abort and Drop preserve existing values and leave absent keys absent.
    let mut writer = store.set_multipart(&key("a")?).await?;
    writer.write(vec![1].into()).await?;
    writer.abort().await?;
    let mut writer = store.set_multipart(&key("a")?).await?;
    writer.write(vec![2].into()).await?;
    drop(writer);
    let mut writer = store.set_multipart(&key("aborted")?).await?;
    writer.write(vec![1].into()).await?;
    writer.abort().await?;
    let mut writer = store.set_multipart(&key("dropped")?).await?;
    writer.write(vec![1].into()).await?;
    drop(writer);
    assert_eq!(store.get(&key("a")?).await?, Some(vec![9; 3].into()));
    assert!(store.get(&key("aborted")?).await?.is_none());
    assert!(store.get(&key("dropped")?).await?.is_none());

    let mut expected_keys = vec![key("a")?, key("empty")?];

    // Patch semantics according to WriteHints::multipart.patch
    match hints.multipart.patch {
        MultipartPatch::Unsupported => {
            let mut writer = store.set_multipart(&key("patch_unsupported")?).await?;
            writer.write(vec![0, 1, 2, 3].into()).await?;
            assert!(matches!(
                writer.patch(0, vec![9].into()).await,
                Err(StorageError::Unsupported(_))
            ));
            let _ = writer.abort().await;
            assert!(store.get(&key("patch_unsupported")?).await?.is_none());
        }
        MultipartPatch::Prefix(max_prefix) => {
            let small_len = usize::try_from(max_prefix.min(8)).unwrap();
            let k_small = key("patch_prefix_small")?;
            let mut writer = store.set_multipart(&k_small).await?;
            writer.write(vec![0u8; small_len].into()).await?;
            if small_len >= 4 {
                writer.patch(0, vec![9, 8].into()).await?;
                writer.patch(2, vec![7].into()).await?;
                assert!(writer
                    .patch(small_len as u64, vec![1].into())
                    .await
                    .is_err());
            }
            assert!(store.get(&k_small).await?.is_none());
            writer.finish().await?;
            let mut expected = vec![0u8; small_len];
            if small_len >= 4 {
                expected[0] = 9;
                expected[1] = 8;
                expected[2] = 7;
            }
            assert_eq!(store.get(&k_small).await?, Some(expected.into()));
            expected_keys.push(k_small);

            if (6..=16 * 1024 * 1024).contains(&max_prefix) {
                let prefix_len = usize::try_from(max_prefix).unwrap();
                let tail_len = 64usize;
                let k_large = key("patch_prefix_large")?;
                let mut writer = store.set_multipart(&k_large).await?;
                writer.write(vec![0xAAu8; prefix_len].into()).await?;
                writer.write(vec![0xBBu8; tail_len].into()).await?;
                assert!(store.get(&k_large).await?.is_none());
                writer.patch(0, vec![1, 2, 3, 4].into()).await?;
                writer.patch(max_prefix - 2, vec![5, 6].into()).await?;
                assert!(writer.patch(max_prefix, vec![9].into()).await.is_err());
                writer.finish().await?;
                let got = store.get(&k_large).await?.unwrap();
                assert_eq!(got.len(), prefix_len + tail_len);
                assert_eq!(&got[..4], &[1, 2, 3, 4]);
                assert!(got[4..prefix_len - 2].iter().all(|&b| b == 0xAA));
                assert_eq!(&got[prefix_len - 2..prefix_len], &[5, 6]);
                assert!(got[prefix_len..].iter().all(|&b| b == 0xBB));
                expected_keys.push(k_large);
            }
        }
        MultipartPatch::Anywhere => {
            let k_any = key("patch_anywhere")?;
            let mut writer = store.set_multipart(&k_any).await?;
            writer.write(vec![0, 0].into()).await?;
            writer
                .write_payload(WritePayload::Vectored(vec![
                    vec![1, 2].into(),
                    vec![3, 4, 5].into(),
                ]))
                .await?;
            writer.patch(0, vec![9, 8].into()).await?;
            writer.patch(3, vec![7].into()).await?;
            writer.patch(5, vec![6, 5].into()).await?;
            assert!(writer.patch(6, vec![1, 2].into()).await.is_err());
            assert!(writer.patch(8, vec![1].into()).await.is_err());
            assert!(store.get(&k_any).await?.is_none());
            writer.finish().await?;
            assert_eq!(
                store.get(&k_any).await?,
                Some(vec![9, 8, 1, 7, 3, 6, 5].into())
            );
            expected_keys.push(k_any);
        }
    }

    expected_keys.sort();
    let mut listed = store.list_prefix(&prefix).await?;
    listed.sort();
    assert_eq!(listed, expected_keys);
    assert_eq!(
        store.list_dir(&prefix).await?.keys().len(),
        expected_keys.len()
    );
    store.erase_prefix(&prefix).await?;
    Ok(())
}
