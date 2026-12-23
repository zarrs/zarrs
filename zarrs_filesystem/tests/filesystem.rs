#![allow(missing_docs, clippy::cast_possible_truncation)]

use std::error::Error;
use std::path::{Path, PathBuf};

use zarrs_filesystem::{FilesystemStoreOptions, SyncFilesystemStore, WriteAtomicity, WriteSync};
use zarrs_storage::{
    Bytes, StoreKey, SyncListableStorageTraits, SyncReadableStorageTraits,
    SyncWritableStorageTraits,
};

#[cfg(target_os = "linux")]
fn try_open_direct_io(path: &str) -> std::io::Result<std::fs::File> {
    use std::os::fd::FromRawFd;

    use libc::{open, O_DIRECT, O_RDONLY};

    let c_path = std::ffi::CString::new(path).unwrap();
    unsafe {
        let fd = open(c_path.as_ptr(), O_RDONLY | O_DIRECT);
        if fd < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(std::fs::File::from_raw_fd(fd))
        }
    }
}

/// A sorted store in a new temporary directory, with options set by `configure`.
fn store_with(
    configure: impl FnOnce(&mut FilesystemStoreOptions) -> &mut FilesystemStoreOptions,
) -> Result<(tempfile::TempDir, SyncFilesystemStore), Box<dyn Error>> {
    let path = tempfile::TempDir::new()?;
    let mut options = FilesystemStoreOptions::default();
    configure(&mut options);
    let store = SyncFilesystemStore::new_with_options(path.path(), options)?.sorted();
    Ok((path, store))
}

#[cfg(target_os = "linux")]
fn create_direct_io_fs() -> Result<(tempfile::TempDir, SyncFilesystemStore), Box<dyn Error>> {
    store_with(|o| o.direct_io(true))
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem() -> Result<(), Box<dyn Error>> {
    let path = tempfile::TempDir::new()?;
    let store = SyncFilesystemStore::new(path.path())?.sorted();
    // let store = SyncFilesystemStore::new("tests/data/store")?.sorted();
    zarrs_storage::store_test::store_write(&store)?;
    zarrs_storage::store_test::store_read(&store)?;
    zarrs_storage::store_test::store_list(&store)?;
    zarrs_storage::store_test::store_list_size(&store)?;
    Ok(())
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_durable_erase_syncs_directory() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;
    use zarrs_storage::StorePrefix;

    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        return Ok(()); // root ignores directory permissions
    }

    // A write-only directory permits unlinking entries but not opening it to synchronise it, so
    // an erase fails only if it synchronises the directory.
    let check = |write_sync: WriteSync| -> Result<bool, Box<dyn Error>> {
        let (path, store) = store_with(|o| o.write_sync(write_sync))?;
        let key: StoreKey = "a/b".try_into()?;
        let prefix: StorePrefix = "a/c/".try_into()?;
        store.set(&key, Bytes::from_static(b"b").into())?;
        store.set(&"a/c/d".try_into()?, Bytes::from_static(b"d").into())?;
        let dir = path.path().join("a");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o300))?;
        let erase = store.erase(&key);
        let erase_prefix = store.erase_prefix(&prefix);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        assert_eq!(erase.is_err(), erase_prefix.is_err());
        assert!(store.get(&key)?.is_none());
        assert!(store.get(&"a/c/d".try_into()?)?.is_none());
        Ok(erase.is_err())
    };
    assert!(check(WriteSync::Full)?);
    assert!(!check(WriteSync::Data)?);
    assert!(!check(WriteSync::Deferred)?);
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_sync_errors() -> Result<(), Box<dyn Error>> {
    use std::io::Write;
    use std::os::unix::fs::symlink;

    use zarrs_storage::StorageError;

    // /dev/null accepts writes but rejects fsync, so a failure must come from syncing.
    let mut file = std::fs::OpenOptions::new().write(true).open("/dev/null")?;
    file.write_all(b"value")?;
    assert_eq!(
        file.sync_all().unwrap_err().raw_os_error(),
        Some(libc::EINVAL)
    );

    let assert_sync_error = |result: Result<(), StorageError>| match result.unwrap_err() {
        StorageError::IOError(error) => {
            assert_eq!(error.raw_os_error(), Some(libc::EINVAL));
        }
        error => panic!("expected a sync I/O error, got {error}"),
    };

    for cache_size in [0, 16] {
        for write_sync in [WriteSync::Full, WriteSync::Data] {
            let (path, store) = store_with(|o| {
                o.write_atomicity(WriteAtomicity::None)
                    .file_handle_cache_size(cache_size)
                    .write_sync(write_sync)
            })?;
            let key: StoreKey = "null".try_into()?;
            symlink("/dev/null", store.key_to_fspath(&key))?;

            assert_sync_error(store.set(&key, Bytes::from_static(b"value").into()));
            assert_sync_error(store.set(&key, Bytes::new().into()));

            // Partial writes go to the key in place (no read of it first), so they reach
            // /dev/null directly and must surface its sync error too (even with WriteAtomicity::WholeValues).
            let mut atomic_options = FilesystemStoreOptions::default();
            atomic_options
                .file_handle_cache_size(cache_size)
                .write_sync(write_sync);
            let atomic_store = SyncFilesystemStore::new_with_options(path.path(), atomic_options)?;
            let partial_key: StoreKey = "partial".try_into()?;
            symlink("/dev/null", atomic_store.key_to_fspath(&partial_key))?;
            let offset_values = [
                (0, Bytes::from_static(b"first").into()),
                (8, Bytes::from_static(b"last").into()),
            ];
            assert_sync_error(
                atomic_store.set_partial_many(&partial_key, Box::new(offset_values.into_iter())),
            );
        }

        // WriteSync::Deferred skips fsync/fdatasync, so writing to /dev/null succeeds.
        let (_path, store) = store_with(|o| {
            o.write_atomicity(WriteAtomicity::None)
                .file_handle_cache_size(cache_size)
                .write_sync(WriteSync::Deferred)
        })?;
        let key: StoreKey = "null".try_into()?;
        symlink("/dev/null", store.key_to_fspath(&key))?;
        store.set(&key, Bytes::from_static(b"value").into())?;
        store.set_partial(&key, 0, Bytes::from_static(b"part").into())?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
// #[cfg_attr(miri, ignore)]
fn direct_io_store_test() -> Result<(), Box<dyn Error>> {
    let tmpfile = tempfile::NamedTempFile::new()?;
    if try_open_direct_io(tmpfile.path().to_str().unwrap()).is_err() {
        // Skip this test if direct I/O is not supported
        return Ok(());
    }

    let (_path, store) = create_direct_io_fs()?;
    zarrs_storage::store_test::store_write(&store)?;
    zarrs_storage::store_test::store_read(&store)?;
    zarrs_storage::store_test::store_list(&store)?;
    zarrs_storage::store_test::store_list_size(&store)?;
    Ok(())
}

fn get_partial_out_of_range(store: &SyncFilesystemStore) -> Result<(), Box<dyn Error>> {
    use zarrs_storage::byte_range::ByteRange;

    let key = StoreKey::new("a")?;
    store.set(&key, vec![0, 1, 2].into())?;
    for (byte_range, expected_range) in [
        (ByteRange::Suffix(4), "-4.."),
        (ByteRange::FromStart(4, None), "4.."),
        (
            ByteRange::FromStart(2, Some(u64::MAX)),
            "2..18446744073709551617",
        ),
        (
            ByteRange::FromStart(u64::MAX, Some(2)),
            "18446744073709551615..18446744073709551617",
        ),
    ] {
        let err = store.get_partial(&key, byte_range).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("invalid byte range invalid byte range {expected_range} for bytes of length 3")
        );
    }
    assert_eq!(
        store.get_partial(&key, ByteRange::Suffix(3))?,
        Some(vec![0, 1, 2].into())
    );
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_get_partial_out_of_range() -> Result<(), Box<dyn Error>> {
    let path = tempfile::TempDir::new()?;
    get_partial_out_of_range(&SyncFilesystemStore::new(path.path())?)
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn direct_io_get_partial_out_of_range() -> Result<(), Box<dyn Error>> {
    let tmpfile = tempfile::NamedTempFile::new()?;
    if try_open_direct_io(tmpfile.path().to_str().unwrap()).is_err() {
        // Skip this test if direct I/O is not supported
        return Ok(());
    }
    get_partial_out_of_range(&create_direct_io_fs()?.1)
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_set_partial_in_place() -> Result<(), Box<dyn Error>> {
    // A partial write updates the file in place: the rest is kept, a gap past the end is
    // zero-filled, and a missing key is created. With a handle cache, a later read sees it.
    for cache_size in [0, 16] {
        let (_path, store) = store_with(|o| o.file_handle_cache_size(cache_size))?;

        let key: StoreKey = "a/b".try_into()?;
        store.set(&key, vec![9u8; 8].into())?;
        assert_eq!(store.get(&key)?.unwrap(), Bytes::from(vec![9u8; 8])); // cache the handle
        store.set_partial(&key, 2, vec![1, 2].into())?;
        store.set_partial(&key, 10, vec![3].into())?;
        assert_eq!(
            store.get(&key)?.unwrap(),
            Bytes::from(vec![9, 9, 1, 2, 9, 9, 9, 9, 0, 0, 3])
        );

        let missing: StoreKey = "c/d".try_into()?;
        store.set_partial(&missing, 3, vec![7].into())?;
        assert_eq!(store.get(&missing)?.unwrap(), Bytes::from(vec![0, 0, 0, 7]));
    }
    Ok(())
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_set_partial_does_not_read_the_file() -> Result<(), Box<dyn Error>> {
    // A partial write must not read the value back (e.g. to rewrite it whole): appending an
    // inner chunk to a shard would then cost the whole shard. A write-only file proves it.
    use std::os::unix::fs::PermissionsExt;

    let path = tempfile::TempDir::new()?;
    let store = SyncFilesystemStore::new(path.path())?;
    let key: StoreKey = "shard".try_into()?;
    let head: Vec<u8> = (0..1_000_000u32).map(|i| (i % 251) as u8).collect();
    store.set(&key, head.clone().into())?;
    let file = path.path().join("shard");
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o200))?;
    store.set_partial(&key, 1_000_000, vec![1u8; 4096].into())?;
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600))?;

    let bytes = store.get(&key)?.unwrap();
    assert_eq!(bytes.len(), 1_004_096);
    assert_eq!(&bytes[..1_000_000], &head[..]);
    assert!(bytes[1_000_000..].iter().all(|&b| b == 1));
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn direct_io_set_partial_keeps_the_file_length() -> Result<(), Box<dyn Error>> {
    let tmpfile = tempfile::NamedTempFile::new()?;
    if try_open_direct_io(tmpfile.path().to_str().unwrap()).is_err() {
        // Skip this test if direct I/O is not supported
        return Ok(());
    }

    // The direct I/O path of `set` truncates to the written length; a partial write at offset
    // 0 must not take it.
    let (_path, store) = create_direct_io_fs()?;
    let key: StoreKey = "a".try_into()?;
    store.set(&key, vec![5u8; 8192].into())?;
    store.set_partial(&key, 0, vec![1, 2].into())?;
    let bytes = store.get(&key)?.unwrap();
    assert_eq!(bytes.len(), 8192);
    assert_eq!(&bytes[..2], &[1, 2]);
    assert!(bytes[2..].iter().all(|&b| b == 5));
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_handle_cache() -> Result<(), Box<dyn Error>> {
    let (_path, store) = store_with(|o| o.file_handle_cache_size(16))?;
    zarrs_storage::store_test::store_write(&store)?;
    zarrs_storage::store_test::store_read(&store)?;
    zarrs_storage::store_test::store_list(&store)?;
    zarrs_storage::store_test::store_list_size(&store)?;
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_handle_cache_invalidation() -> Result<(), Box<dyn Error>> {
    use zarrs_storage::{StoreKey, SyncReadableStorageTraits, SyncWritableStorageTraits};

    let (_path, store) = store_with(|o| o.file_handle_cache_size(16))?;

    let key: StoreKey = "a/b".try_into()?;
    store.set(&key, vec![0u8; 4].into())?;
    assert_eq!(store.get(&key)?.unwrap(), vec![0u8; 4]);

    // Overwrite with a different size; the cached handle must not serve stale bytes or size
    store.set(&key, vec![1u8; 8].into())?;
    assert_eq!(store.get(&key)?.unwrap(), vec![1u8; 8]);

    // A range batch must invalidate both cached contents and the cached size.
    store.set_partial_many(
        &key,
        Box::new(
            [
                (1, Bytes::from_static(b"XY").into()),
                (10, Bytes::from_static(b"Z").into()),
            ]
            .into_iter(),
        ),
    )?;
    assert_eq!(
        store.get(&key)?.unwrap(),
        vec![1, b'X', b'Y', 1, 1, 1, 1, 1, 0, 0, b'Z']
    );
    assert_eq!(store.size_key(&key)?, Some(11));

    // Erase; the cached handle must not resurrect the key
    store.erase(&key)?;
    assert!(store.get(&key)?.is_none());

    // Erase prefix invalidates too
    store.set(&key, vec![2u8; 4].into())?;
    assert_eq!(store.get(&key)?.unwrap(), vec![2u8; 4]);
    store.erase_prefix(&"a/".try_into()?)?;
    assert!(store.get(&key)?.is_none());

    Ok(())
}

/// Prove the cached handle is actually reused: delete the file behind the store's back and check
/// that reads still succeed from the retained file handle (POSIX unlink semantics).
#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_handle_cache_reuse() -> Result<(), Box<dyn Error>> {
    use zarrs_storage::{StoreKey, SyncReadableStorageTraits, SyncWritableStorageTraits};

    let (_path, store) = store_with(|o| o.file_handle_cache_size(16))?;

    let key: StoreKey = "a/b".try_into()?;
    store.set(&key, vec![1u8; 4].into())?;
    assert_eq!(store.get(&key)?.unwrap(), vec![1u8; 4]);

    // Delete the file behind the store's back; a cached-handle read still succeeds
    std::fs::remove_file(store.key_to_fspath(&key))?;
    assert_eq!(store.get(&key)?.unwrap(), vec![1u8; 4]);

    // Erasing through the store drops the handle; the key is then gone
    store.erase(&key)?;
    assert!(store.get(&key)?.is_none());

    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_partial_read_reports_size() -> Result<(), Box<dyn Error>> {
    use zarrs_storage::byte_range::ByteRange;

    for file_handle_cache_size in [0, 4] {
        let (_path, store) = store_with(|o| o.file_handle_cache_size(file_handle_cache_size))?;
        let key: StoreKey = "a/b".try_into()?;
        for value in [&b"0123"[..], b"012345"] {
            store.set(&key, value.into())?;
            let partial = store
                .get_partial_many(&key, Box::new([ByteRange::Suffix(1)].into_iter()))?
                .unwrap();
            assert_eq!(partial.size, Some(value.len() as u64));
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn direct_io_coalescing_test() -> Result<(), Box<dyn Error>> {
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::{Bytes, SyncReadableStorageTraits, SyncWritableStorageTraits};
    let tmpfile = tempfile::NamedTempFile::new()?;
    if try_open_direct_io(tmpfile.path().to_str().unwrap()).is_err() {
        // Skip this test if direct I/O is not supported
        return Ok(());
    }

    let (_path, store) = create_direct_io_fs()?;

    let ps = page_size::get();
    let base_vec: Bytes = (0..(ps * 10) + 15)
        .map(|i| (i % 256) as u8)
        .collect::<Vec<u8>>()
        .into();

    // Test out scenarios of page coalescing:
    // A disjoint prefix
    let prefix: Bytes = base_vec.get(1..11).unwrap().to_owned().into(); // prefix needing only first page

    // 2 fully overlapping ranges i.e., one contains the other
    let suffix: Bytes = base_vec
        .get((base_vec.len() - 1500)..)
        .unwrap()
        .to_owned()
        .into();
    let small_suffix: Bytes = base_vec
        .get((base_vec.len() - 15)..)
        .unwrap()
        .to_owned()
        .into(); // suffix fitting within one page

    // Consecutive chunks with no overlap but are contiguous i.e., pages 2..3 and 3..4
    let chunk_consecutive_1: Bytes = base_vec.get((ps * 2)..(ps * 3)).unwrap().to_owned().into();
    let chunk_consecutive_2: Bytes = base_vec.get((ps * 3)..(ps * 4)).unwrap().to_owned().into();

    // Partially overlapping chunks i.e., pages 5..7 and 6..8
    let chunk_overlap_1: Bytes = base_vec.get((ps * 6)..(ps * 8)).unwrap().to_owned().into();
    let chunk_overlap_2: Bytes = base_vec
        .get((ps * 6) - 1..(ps * 7))
        .unwrap()
        .to_owned()
        .into();

    store.set(&"big_buff".try_into()?, base_vec.into())?;
    // Mix up ordering of requests to ensure returned order is independent of the underlying coalescing operation
    let expected = vec![
        prefix,
        suffix,
        chunk_consecutive_1,
        small_suffix,
        chunk_overlap_1,
        chunk_consecutive_2,
        chunk_overlap_2,
    ];
    let result = store
        .get_partial_many(
            &"big_buff".try_into()?,
            Box::new(
                [
                    ByteRange::FromStart(1, Some(10)),
                    ByteRange::Suffix(1500),
                    ByteRange::FromStart(
                        (ps * 2).try_into().unwrap(),
                        Some(ps.try_into().unwrap()),
                    ),
                    ByteRange::Suffix(15),
                    ByteRange::FromStart(
                        (ps * 6).try_into().unwrap(),
                        Some((ps * 2).try_into().unwrap()),
                    ),
                    ByteRange::FromStart(
                        (ps * 3).try_into().unwrap(),
                        Some(ps.try_into().unwrap()),
                    ),
                    ByteRange::FromStart(
                        (ps * 6 - 1).try_into().unwrap(),
                        Some((ps + 1).try_into().unwrap()),
                    ),
                ]
                .into_iter(),
            ),
        )
        .unwrap()
        .unwrap();
    assert_eq!(result.size, Some((ps * 10 + 15) as u64));
    let result = result.values.collect::<Result<Vec<_>, _>>()?;
    expected.into_iter().zip(result).for_each(|(e, r)| {
        assert_eq!(
            e,
            r,
            "errored with expected length {} and result length {}",
            e.len(),
            r.len()
        );
    });
    Ok(())
}

fn files_on_disk(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = walkdir::WalkDir::new(dir)
        .into_iter()
        .map(Result::unwrap)
        .filter(|entry| !entry.file_type().is_dir())
        .map(|entry| entry.path().strip_prefix(dir).unwrap().to_path_buf())
        .collect();
    files.sort();
    files
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_atomic_write() -> Result<(), Box<dyn Error>> {
    let (path, store) = store_with(|o| o.file_handle_cache_size(4))?;

    let mut non_atomic_opts = FilesystemStoreOptions::default();
    non_atomic_opts.write_atomicity(WriteAtomicity::None);
    let non_atomic = SyncFilesystemStore::new_with_options(path.path(), non_atomic_opts)?;

    // A replaced value is not served from a handle cached before the rename
    let key: StoreKey = "a/b".try_into()?;
    store.set(&key, Bytes::from_static(b"old").into())?;
    assert_eq!(store.get(&key)?.unwrap(), Bytes::from_static(b"old"));
    let expected = Bytes::from_static(b"new value");
    store.set(&key, expected.clone().into())?;
    assert_eq!(store.get(&key)?.unwrap(), expected);
    assert_eq!(files_on_disk(path.path()), [PathBuf::from("a/b")]);

    // Failed rename (destination is a directory) unlinks the temporary file
    let dir_key: StoreKey = "a/dir_target".try_into()?;
    std::fs::create_dir_all(store.key_to_fspath(&dir_key).join("nested"))?;
    assert!(store
        .set(&dir_key, Bytes::from_static(b"fail").into())
        .is_err());
    assert_eq!(files_on_disk(path.path()), [PathBuf::from("a/b")]);

    // Root key is rejected cleanly
    assert!(store
        .set(&StoreKey::root(), Bytes::from_static(b"root").into())
        .is_err());

    // Stranded .zarrs.tmp files are listed and counted like any other file
    let stranded_key: StoreKey = "a/.b.99999.0.zarrs.tmp".try_into()?;
    let stranded_bytes = b"leftover temp bytes";
    std::fs::write(store.key_to_fspath(&stranded_key), stranded_bytes)?;
    let keys = vec![stranded_key.clone(), key.clone()];
    assert_eq!(store.list()?, keys);
    assert_eq!(store.list_prefix(&"a/".try_into()?)?, keys);
    let mut dir_keys = store.list_dir(&"a/".try_into()?)?.keys().clone();
    dir_keys.sort();
    assert_eq!(dir_keys, keys);
    let size = (expected.len() + stranded_bytes.len()) as u64;
    assert_eq!(store.size()?, size);
    assert_eq!(store.size_prefix(&"a/".try_into()?)?, size);
    store.erase(&stranded_key)?;

    // A non-atomic store writes in place
    let non_atomic_key: StoreKey = "a/c".try_into()?;
    non_atomic.set(&non_atomic_key, Bytes::from_static(b"hello world").into())?;
    assert_eq!(
        non_atomic.get(&non_atomic_key)?.unwrap().as_ref(),
        b"hello world"
    );

    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_atomic_partial_writes() -> Result<(), Box<dyn Error>> {
    let (path, store) = store_with(|o| {
        o.write_atomicity(WriteAtomicity::All)
            .file_handle_cache_size(16)
    })?;
    zarrs_storage::store_test::store_write(&store)?;
    zarrs_storage::store_test::store_read(&store)?;
    zarrs_storage::store_test::store_list(&store)?;
    zarrs_storage::store_test::store_list_size(&store)?;

    let key: StoreKey = "partial/key".try_into()?;
    let offset_values = |values: [(u64, &'static [u8]); 2]| {
        Box::new(
            values
                .map(|(offset, value)| (offset, Bytes::from_static(value).into()))
                .into_iter(),
        )
    };

    // A missing key is created, with a zero-filled gap
    store.set_partial_many(&key, offset_values([(0, b"ab"), (4, b"ef")]))?;
    assert_eq!(store.get(&key)?.unwrap(), Bytes::from_static(b"ab\0\0ef"));

    // Existing bytes are kept, and the value can grow; the cached handle is not served after
    assert_eq!(
        store
            .get_partial(
                &key,
                zarrs_storage::byte_range::ByteRange::FromStart(0, Some(2))
            )?
            .unwrap(),
        Bytes::from_static(b"ab")
    );
    let inode = std::fs::metadata(store.key_to_fspath(&key))?;
    store.set_partial_many(&key, offset_values([(2, b"cd"), (6, b"gh")]))?;
    assert_eq!(store.get(&key)?.unwrap(), Bytes::from_static(b"abcdefgh"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let renamed = std::fs::metadata(store.key_to_fspath(&key))?;
        assert_ne!(
            inode.ino(),
            renamed.ino(),
            "the value is replaced, not patched in place"
        );
    }
    #[cfg(not(unix))]
    let _ = inode;

    // A failed write leaves the value and no staging file
    let dir_key: StoreKey = "partial/dir".try_into()?;
    std::fs::create_dir(store.key_to_fspath(&dir_key))?;
    assert!(store
        .set_partial_many(&dir_key, offset_values([(0, b"a"), (1, b"b")]))
        .is_err());
    assert_eq!(store.get(&key)?.unwrap(), Bytes::from_static(b"abcdefgh"));
    assert!(files_on_disk(&path.path().join("partial"))
        .iter()
        .all(|path| !path.to_string_lossy().ends_with(".zarrs.tmp")));
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_atomic_write_long_file_name() -> Result<(), Box<dyn Error>> {
    // The staging file name must still fit in a 255-byte file name.
    let path = tempfile::TempDir::new()?;
    let store = SyncFilesystemStore::new(path.path())?;
    let key = StoreKey::new(format!("c/{}", "é".repeat(120)))?;
    store.set(&key, Bytes::from_static(b"value").into())?;
    assert_eq!(store.get(&key)?.unwrap(), Bytes::from_static(b"value"));
    assert_eq!(files_on_disk(path.path()).len(), 1);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_flush_all_modes() -> Result<(), Box<dyn Error>> {
    for write_sync in [WriteSync::Deferred, WriteSync::Data, WriteSync::Full] {
        for atomicity in [
            WriteAtomicity::None,
            WriteAtomicity::WholeValues,
            WriteAtomicity::All,
        ] {
            let path = tempfile::TempDir::new()?;
            let mut options = FilesystemStoreOptions::default();
            options.write_atomicity(atomicity).write_sync(write_sync);
            let store =
                SyncFilesystemStore::new_with_options(path.path().join("store"), options)?.sorted();
            // Nothing written yet.
            store.flush()?;
            zarrs_storage::store_test::store_write(&store)?;
            // `store_write` erases the file at `erase`. Reuse its path as a directory before flushing.
            store.set(&"erase/a".try_into()?, Bytes::from_static(b"a").into())?;
            store.set(&"erase/b/c".try_into()?, Bytes::from_static(b"c").into())?;
            store.flush()?;
            zarrs_storage::store_test::store_read(&store)?;
            store.erase(&"erase/a".try_into()?)?;
            store.erase_prefix(&"erase/".try_into()?)?;
            store.flush()?;
            zarrs_storage::store_test::store_list(&store)?;
            zarrs_storage::store_test::store_list_size(&store)?;
        }
    }
    Ok(())
}

/// Writes succeed in a base directory that cannot be opened for `syncfs`, and `flush` reports the
/// error.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn filesystem_flush_unreadable_base() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;

    let (path, store) = store_with(|o| o.write_sync(WriteSync::Deferred))?;
    std::fs::set_permissions(path.path(), std::fs::Permissions::from_mode(0o300))?;
    if std::fs::read_dir(path.path()).is_ok() {
        // Permissions do not apply (e.g. running as root).
        std::fs::set_permissions(path.path(), std::fs::Permissions::from_mode(0o700))?;
        return Ok(());
    }
    let set = store.set(&"a".try_into()?, Bytes::from_static(b"value").into());
    let flush = store.flush();
    std::fs::set_permissions(path.path(), std::fs::Permissions::from_mode(0o700))?;
    set?;
    match flush {
        Err(zarrs_storage::StorageError::IOError(err)) => {
            assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        }
        result => panic!("expected a permission error from flush, got {result:?}"),
    }
    assert_eq!(
        store.get(&"a".try_into()?)?,
        Some(Bytes::from_static(b"value"))
    );
    Ok(())
}
