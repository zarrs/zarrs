//! Checksum verification must cover the encoded chunk, even for a partial read.
#![cfg(all(feature = "crc32c", feature = "adler32", feature = "fletcher32"))]

use std::sync::Arc;

use zarrs::array::codec::bytes_to_bytes::adler32::{Adler32Codec, Adler32CodecConfiguration};
use zarrs::array::codec::bytes_to_bytes::crc32c::{Crc32cCodec, Crc32cCodecConfiguration};
use zarrs::array::codec::bytes_to_bytes::fletcher32::Fletcher32Codec;
use zarrs_codec::{
    BytesRepresentation, BytesToBytesCodecTraits, CodecError, CodecOptions, ComputeResources,
    CowBytes, Resources, ValidateChecksums,
};
use zarrs_storage::byte_range::ByteRange;

fn codecs() -> Vec<Arc<dyn BytesToBytesCodecTraits>> {
    let mut codecs: Vec<Arc<dyn BytesToBytesCodecTraits>> = vec![Arc::new(Fletcher32Codec::new())];
    for location in ["start", "end"] {
        let json = format!(r#"{{"location":"{location}"}}"#);
        let configuration: Crc32cCodecConfiguration = serde_json::from_str(&json).unwrap();
        codecs.push(Arc::new(Crc32cCodec::new_with_configuration(
            &configuration,
        )));
        let configuration: Adler32CodecConfiguration = serde_json::from_str(&json).unwrap();
        codecs.push(Arc::new(
            Adler32Codec::new_with_configuration(&configuration).unwrap(),
        ));
    }
    codecs
}

fn encoded(codec: &dyn BytesToBytesCodecTraits) -> Vec<u8> {
    // The expected decoded bytes are the original input, not another decoder's output.
    codec
        .encode(
            CowBytes::from((0..32).collect::<Vec<u8>>()),
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap()
        .to_vec()
}

#[test]
fn partial_decode_checksums() {
    for codec in codecs() {
        for corrupt in [false, true] {
            let mut encoded = encoded(codec.as_ref());
            if corrupt {
                // Outside every requested range, whether the checksum is a prefix or suffix.
                encoded[10] ^= 1;
            }
            let representation = BytesRepresentation::FixedSize(32);
            for validate_on_create in [ValidateChecksums::Always, ValidateChecksums::Never] {
                let decoder = codec
                    .clone()
                    .partial_decoder(
                        Arc::new(CowBytes::from(encoded.clone())),
                        &representation,
                        &CodecOptions::default().with_validate_checksums(validate_on_create),
                        &Resources::default(),
                    )
                    .unwrap();
                // Options belong to the read: an unchecked read must not disable later checks.
                for validate in [
                    ValidateChecksums::Never,
                    ValidateChecksums::Always,
                    ValidateChecksums::WholeChunks,
                    ValidateChecksums::Always,
                ] {
                    let result = decoder.partial_decode_many(
                        Box::new(
                            [
                                ByteRange::FromStart(0, Some(2)),
                                ByteRange::Suffix(2),
                                ByteRange::FromStart(30, None),
                            ]
                            .into_iter(),
                        ),
                        &CodecOptions::default().with_validate_checksums(validate),
                        &Resources::default(),
                    );
                    if corrupt && validate == ValidateChecksums::Always {
                        assert!(
                            matches!(result, Err(CodecError::InvalidChecksum)),
                            "{codec:?}"
                        );
                    } else {
                        let values = result.unwrap().unwrap();
                        assert_eq!(values[0].as_ref(), &[0, 1]);
                        assert_eq!(values[1].as_ref(), &[30, 31]);
                        assert_eq!(values[2].as_ref(), &[30, 31]);
                    }
                }
            }
        }
    }
}

#[test]
fn unchecked_partial_decode_preserves_range_reads() -> Result<(), Box<dyn std::error::Error>> {
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{StoreKey, SyncWritableStorageTraits};

    for codec in codecs() {
        let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
            MemoryStore::default(),
        )));
        let key = StoreKey::new("chunk")?;
        let encoded = encoded(codec.as_ref());
        store.set(&key, encoded.clone().into())?;
        let decoder = codec.partial_decoder(
            Arc::new((store.clone(), key)),
            &BytesRepresentation::FixedSize(32),
            &CodecOptions::default(),
            &Resources::default(),
        )?;
        for validate in [
            ValidateChecksums::Never,
            ValidateChecksums::Always,
            ValidateChecksums::WholeChunks,
            ValidateChecksums::Always,
        ] {
            store.reset();
            assert_eq!(
                decoder
                    .partial_decode(
                        ByteRange::FromStart(0, Some(2)),
                        &CodecOptions::default().with_validate_checksums(validate),
                        &Resources::default(),
                    )?
                    .unwrap()
                    .as_ref(),
                &[0, 1]
            );
            // A whole-chunk setting still lets a partial read strip the checksum.
            assert_eq!(
                store.bytes_read(),
                if validate == ValidateChecksums::Always {
                    encoded.len()
                } else {
                    2
                }
            );
        }
    }
    Ok(())
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_partial_decode_checksums() {
    for codec in codecs() {
        for corrupt in [false, true] {
            let mut encoded = encoded(codec.as_ref());
            if corrupt {
                encoded[10] ^= 1;
            }
            let representation = BytesRepresentation::FixedSize(32);
            for validate_on_create in [ValidateChecksums::Always, ValidateChecksums::Never] {
                let decoder = codec
                    .clone()
                    .async_partial_decoder(
                        Arc::new(CowBytes::from(encoded.clone())),
                        &representation,
                        &CodecOptions::default().with_validate_checksums(validate_on_create),
                        &Resources::default(),
                    )
                    .await
                    .unwrap();
                for validate in [
                    ValidateChecksums::Never,
                    ValidateChecksums::Always,
                    ValidateChecksums::WholeChunks,
                    ValidateChecksums::Always,
                ] {
                    let result = decoder
                        .partial_decode_many(
                            Box::new(
                                [ByteRange::FromStart(0, Some(2)), ByteRange::Suffix(2)]
                                    .into_iter(),
                            ),
                            &CodecOptions::default().with_validate_checksums(validate),
                            &Resources::default(),
                        )
                        .await;
                    if corrupt && validate == ValidateChecksums::Always {
                        assert!(
                            matches!(result, Err(CodecError::InvalidChecksum)),
                            "{codec:?}"
                        );
                    } else {
                        let values = result.unwrap().unwrap();
                        assert_eq!(values[0].as_ref(), &[0, 1]);
                        assert_eq!(values[1].as_ref(), &[30, 31]);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "sharding")]
#[test]
fn sharded_array_checksums() -> Result<(), Box<dyn std::error::Error>> {
    use std::num::NonZeroU64;

    use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
    use zarrs::array::{ArrayBuilder, data_type};
    use zarrs_storage::store::MemoryStore;
    use zarrs_storage::{SyncReadableStorageTraits, SyncWritableStorageTraits};

    for codec in codecs() {
        let store = Arc::new(MemoryStore::default());
        let data_type = data_type::uint8();
        let mut sharding = ShardingCodecBuilder::new(vec![NonZeroU64::new(8).unwrap()], &data_type);
        sharding.bytes_to_bytes_codecs(vec![codec]);
        let mut builder = ArrayBuilder::new(vec![32], vec![32], data_type, 0u8);
        builder.array_to_bytes_codec(sharding.build_arc());
        let array = builder.build(store.clone(), "/array")?;
        let data: Vec<u8> = (0..32).collect();
        array.store_array_subset(&array.subset_all(), &data, &Resources::default())?;
        let unchecked = array.with_codec_options(
            CodecOptions::default().with_validate_checksums(ValidateChecksums::Never),
        );

        assert_eq!(
            unchecked.retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())?,
            [8, 9]
        );
        assert_eq!(
            array.retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())?,
            [8, 9]
        );

        // Corrupt the second inner chunk, without touching the shard index or its checksum.
        let key = array.chunk_key(&[0])?;
        let mut shard = store.get(&key)?.unwrap().to_vec();
        let offset = shard
            .windows(8)
            .position(|bytes| bytes == &data[8..16])
            .unwrap();
        shard[offset + 2] ^= 1;
        store.set(&key, shard.into())?;

        // Even a range which excludes the damaged byte must validate its entire inner chunk.
        assert!(
            array
                .retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())
                .is_err()
        );
        assert!(
            array
                .retrieve_array_subset::<Vec<u8>>(&[8..16], &Resources::default())
                .is_err()
        );
        assert!(
            array
                .retrieve_array_subset::<Vec<u8>>(&[0..32], &Resources::default())
                .is_err()
        );
        // Validation is bounded by the inner chunk: its neighbours are still readable.
        assert_eq!(
            array.retrieve_array_subset::<Vec<u8>>(&[16..18], &Resources::default())?,
            [16, 17]
        );
        assert_eq!(
            unchecked.retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())?,
            [8, 9]
        );
        let mut corrupted = data[8..16].to_vec();
        corrupted[2] ^= 1;
        assert_eq!(
            unchecked.retrieve_array_subset::<Vec<u8>>(&[8..16], &Resources::default())?,
            corrupted
        );
    }
    Ok(())
}
