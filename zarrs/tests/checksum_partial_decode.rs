//! Checksum verification must cover the encoded chunk, even for a partial read.
//!
//! Tests with a synchronous and asynchronous form are written in their asynchronous form, from which `ambisync` derives the synchronous tests.
#![cfg(all(feature = "crc32c", feature = "adler32", feature = "fletcher32"))]

use std::error::Error;
use std::sync::Arc;

use ambisync::ambisync;
use unsafe_cell_slice::UnsafeCellSlice;
#[ambisync]
use zarrs::array::cache::AsyncChunkCachePartialDecoder;
use zarrs::array::codec::array_to_bytes::packbits::PackBitsCodec;
use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
use zarrs::array::codec::bytes_to_bytes::adler32::{Adler32Codec, Adler32CodecConfiguration};
use zarrs::array::codec::bytes_to_bytes::crc32c::{Crc32cCodec, Crc32cCodecConfiguration};
use zarrs::array::codec::bytes_to_bytes::fletcher32::Fletcher32Codec;
use zarrs::array::codec::{BytesCodec, CodecIoError};
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCached, ArrayError,
    ArraySubset, BytesToBytesCodec, CodecChain, FillValue, PlannedArrayPartialDecoder, Resources,
    UnboundArrayToArrayCodec, UnboundArrayToBytesCodec, data_type,
};
#[ambisync]
use zarrs::array::{AsyncArrayPartialDecoder, AsyncArrayPartialDecoderDecodeIntoExt};
use zarrs_codec::plan::ByteSource;
use zarrs_codec::{
    BytesToBytesCodecTraits, CodecError, CodecOptions, CodecSpecificOptions, ComputeResources,
    CowBytes, SourceStep, ValidateChecksums,
};
use zarrs_metadata_ext::codec::packbits::PackBitsPaddingEncoding;
use zarrs_storage::byte_range::ByteRange;
use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs_storage::store::MemoryStore;
use zarrs_storage::{StoreKey, SyncReadableStorageTraits, SyncWritableStorageTraits};

mod subchunk_grid_cases;
use subchunk_grid_cases::{IdentityCodec, nz};

type TestResult = Result<(), Box<dyn Error>>;

/// A store that counts the bytes read from it.
type MetricsStore = PerformanceMetricsStorageAdapter<MemoryStore>;

/// An array and its store.
type StoredArray = (Arc<MetricsStore>, Array<MetricsStore>);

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

fn options(validate: ValidateChecksums) -> CodecOptions {
    CodecOptions::default().with_validate_checksums(validate)
}

fn packbits() -> UnboundArrayToBytesCodec {
    Arc::new(PackBitsCodec::new(PackBitsPaddingEncoding::FirstByte, None, None).unwrap())
}

/// Build `builder` in a new store, and store `0..32` in it.
fn stored_array(builder: &ArrayBuilder) -> Result<StoredArray, Box<dyn Error>> {
    let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
        MemoryStore::default(),
    )));
    let array = builder.build(store.clone(), "/array")?;
    let data: Vec<u8> = (0..32).collect();
    array.store_array_subset(&array.subset_all(), &data, &Resources::default())?;
    Ok((store, array))
}

/// An array of `0..32` in one chunk of `a2b` (`bytes` by default) followed by `codec`.
fn checksum_array(
    a2b: Option<UnboundArrayToBytesCodec>,
    codec: BytesToBytesCodec,
) -> Result<StoredArray, Box<dyn Error>> {
    let mut builder = ArrayBuilder::new(vec![32], vec![32], data_type::uint8(), 0u8);
    if let Some(a2b) = a2b {
        builder.array_to_bytes_codec(a2b);
    }
    builder.bytes_to_bytes_codecs(vec![codec]);
    stored_array(&builder)
}

/// An array of `0..32` in one shard of 8 element subchunks of `a2b` (`bytes` by default) followed by `codec`.
fn sharded_array(
    a2b: Option<UnboundArrayToBytesCodec>,
    codec: BytesToBytesCodec,
) -> Result<StoredArray, Box<dyn Error>> {
    let data_type = data_type::uint8();
    let mut sharding = ShardingCodecBuilder::new(vec![nz(8)], &data_type);
    if let Some(a2b) = a2b {
        sharding.array_to_bytes_codec(a2b);
    }
    sharding.bytes_to_bytes_codecs(vec![codec]);
    let mut builder = ArrayBuilder::new(vec![32], vec![32], data_type, 0u8);
    builder.array_to_bytes_codec(sharding.build_arc());
    stored_array(&builder)
}

/// An array with one stored shard of empty subchunks followed by `codec`, so a read of it decodes only the shard index.
fn empty_shard_array(codec: BytesToBytesCodec) -> Result<StoredArray, Box<dyn Error>> {
    let sharding = ShardingCodecBuilder::new(vec![nz(8)], &data_type::uint8()).build_arc();
    let (store, array) = checksum_array(Some(sharding), codec)?;
    array
        .with_codec_options(CodecOptions::default().with_store_empty_chunks(true))
        .store_chunk(&[0], vec![0u8; 32], &Resources::default())?;
    Ok((store, array))
}

/// Replace the stored chunk `[0]` of `array` with a copy modified by `corrupt`.
fn corrupt_chunk(
    store: &MetricsStore,
    array: &Array<MetricsStore>,
    corrupt: impl FnOnce(&mut [u8]),
) -> TestResult {
    let key = array.chunk_key(&[0])?;
    let mut chunk = store.get(&key)?.unwrap().to_vec();
    corrupt(&mut chunk);
    store.set(&key, chunk.into())?;
    Ok(())
}

/// A target of all of `output`, with shape `[output.len()]`.
fn output_target<'a>(output: &'a mut [u8], shape: &'a [u64]) -> ArrayBytesTarget<'a> {
    // SAFETY: this is the only view of output and covers it exactly.
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(
            UnsafeCellSlice::new(output),
            1,
            shape,
            ArraySubset::new_with_shape(shape),
        )
        .unwrap()
    };
    ArrayBytesTarget::Fixed(view)
}

/// Flip a bit of element `index` of `0..32`, found by the four elements from it.
fn corrupt_element(bytes: &mut [u8], index: u8) {
    let elements: Vec<u8> = (index..index + 4).collect();
    let offset = bytes
        .windows(4)
        .position(|window| window == elements)
        .unwrap();
    bytes[offset] ^= 1;
}

/// Flip a bit in the outer checksum without modifying the payload.
fn corrupt_outer_checksum(codec: &dyn BytesToBytesCodecTraits, encoded: &mut [u8]) {
    let probe = codec
        .encode(
            CowBytes::from(vec![0x5Au8, 0xA5, 0x3C, 0xC3]),
            &CodecOptions::default(),
            &ComputeResources::default(),
        )
        .unwrap();
    if probe.starts_with(&[0x5A, 0xA5, 0x3C, 0xC3]) {
        *encoded.last_mut().unwrap() ^= 1;
    } else {
        encoded[0] ^= 1;
    }
}

/// A partial decoder created under `Never` reads only the requested bytes (and a trailing checksum) unless a read validates checksums.
#[test]
fn unchecked_partial_decode_preserves_range_reads() -> TestResult {
    for codec in codecs() {
        let (store, array) = checksum_array(None, codec.clone())?;
        let encoded_len = store.get(&array.chunk_key(&[0])?)?.unwrap().len();
        let decoder = array
            .with_codec_options(options(ValidateChecksums::Never))
            .partial_decoder(&[0], &Resources::default())?;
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
                        &ArraySubset::new_with_ranges(&[0..2]),
                        &options(validate),
                        &Resources::default(),
                    )?
                    .into_fixed()?
                    .as_ref(),
                &[0, 1]
            );
            // A whole-chunk setting still lets a partial read strip the checksum.
            if validate == ValidateChecksums::Always {
                assert_eq!(store.bytes_read(), encoded_len, "{codec:?}");
            } else {
                assert!(store.bytes_read() < encoded_len, "{codec:?} {validate:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn sharded_array_checksums() -> TestResult {
    let data: Vec<u8> = (0..32).collect();
    for codec in codecs() {
        let (store, array) = sharded_array(None, codec)?;
        let unchecked = array.with_codec_options(options(ValidateChecksums::Never));

        assert_eq!(
            unchecked.retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())?,
            [8, 9]
        );
        assert_eq!(
            array.retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())?,
            [8, 9]
        );

        // Corrupt the second inner chunk, without touching the shard index or its checksum.
        corrupt_chunk(&store, &array, |shard| corrupt_element(shard, 12))?;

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
        corrupted[4] ^= 1;
        assert_eq!(
            unchecked.retrieve_array_subset::<Vec<u8>>(&[8..16], &Resources::default())?,
            corrupted
        );
    }
    Ok(())
}

/// Arrays of `0..32` that read a whole chunk for any partial read, each with its outer checksum `codec` corrupted.
///
/// An `IdentityCodec` without partial decoding decodes the whole chunk of `packbits` or `sharding_indexed`, and `zstd` decodes the whole output of `codec`.
fn whole_read_arrays(codec: &BytesToBytesCodec) -> Result<Vec<StoredArray>, Box<dyn Error>> {
    let identity: UnboundArrayToArrayCodec = Arc::new(IdentityCodec);
    let sharding: UnboundArrayToBytesCodec =
        ShardingCodecBuilder::new(vec![nz(8)], &data_type::uint8()).build_arc();
    let mut codecs = vec![
        (vec![identity.clone()], packbits(), vec![codec.clone()]),
        (vec![identity], sharding, vec![codec.clone()]),
    ];
    #[cfg(feature = "zstd")]
    {
        use zarrs::array::codec::bytes_to_bytes::zstd::ZstdCodec;
        let bytes: UnboundArrayToBytesCodec = Arc::new(BytesCodec::default());
        let zstd: BytesToBytesCodec = Arc::new(ZstdCodec::new(0, false));
        codecs.push((vec![], bytes, vec![zstd, codec.clone()]));
    }
    let mut arrays = Vec::with_capacity(codecs.len());
    for (a2a, a2b, b2b) in codecs {
        let mut builder = ArrayBuilder::new(vec![32], vec![32], data_type::uint8(), 0u8);
        builder
            .array_to_array_codecs(a2a)
            .array_to_bytes_codec(a2b)
            .bytes_to_bytes_codecs(b2b);
        let (store, array) = stored_array(&builder)?;
        corrupt_chunk(&store, &array, |chunk| {
            corrupt_outer_checksum(codec.as_ref(), chunk);
        })?;
        arrays.push((store, array));
    }
    Ok(arrays)
}

/// Options belong to each read: an unchecked read must not disable later checks.
///
/// A partial decoder created under `Always` validates the chunk when it is created.
#[ambisync::test]
async fn async_partial_decode_checksums() -> TestResult {
    for codec in codecs() {
        for corrupt in [false, true] {
            let (store, array) = checksum_array(None, codec.clone())?;
            if corrupt {
                // Outside every requested range.
                corrupt_chunk(&store, &array, |chunk| corrupt_element(chunk, 10))?;
            }
            for created in [ValidateChecksums::Always, ValidateChecksums::Never] {
                let decoder = array
                    .with_codec_options(options(created))
                    .async_partial_decoder(&[0], &Resources::default())
                    .await;
                if corrupt && created == ValidateChecksums::Always {
                    assert!(
                        matches!(
                            decoder,
                            Err(ArrayError::CodecError(CodecError::InvalidChecksum))
                        ),
                        "{codec:?}"
                    );
                    continue;
                }
                let decoder = decoder?;
                for validate in [
                    ValidateChecksums::Never,
                    ValidateChecksums::Always,
                    ValidateChecksums::WholeChunks,
                    ValidateChecksums::Always,
                ] {
                    for (range, expected) in [(0..2, [0, 1]), (30..32, [30, 31])] {
                        let result = decoder
                            .partial_decode(
                                &ArraySubset::new_with_ranges(&[range]),
                                &options(validate),
                                &Resources::default(),
                            )
                            .await;
                        if corrupt && validate == ValidateChecksums::Always {
                            assert!(
                                matches!(
                                    result,
                                    Err(CodecIoError::Codec(CodecError::InvalidChecksum))
                                ),
                                "{codec:?}"
                            );
                        } else {
                            assert_eq!(result?.into_fixed()?.as_ref(), &expected);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Under `WholeChunks`, a `bytes` chain reads only the requested bytes of a subset, and validates every whole-chunk read.
///
/// This holds with a partial-decoder chunk cache too, which then holds no chunk bytes.
#[ambisync::test]
async fn async_whole_chunks_array_checksums() -> TestResult {
    let whole_chunks = options(ValidateChecksums::WholeChunks);
    for codec in codecs() {
        let (store, array) = checksum_array(None, codec.clone())?;
        // Corrupt an element outside the requested subset.
        corrupt_chunk(&store, &array, |chunk| corrupt_element(chunk, 8))?;
        let array = array.with_codec_options(whole_chunks);

        store.reset();
        assert_eq!(
            array
                .async_retrieve_array_subset::<Vec<u8>>(&[0..4], &Resources::default())
                .await?,
            [0, 1, 2, 3],
            "{codec:?}"
        );
        // A trailing checksum is also read, so that a truncated chunk errors rather than exposing it.
        assert!(store.bytes_read() <= 8, "{codec:?}: {}", store.bytes_read());
        for _ in 0..2 {
            assert!(
                matches!(
                    array
                        .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                        .await,
                    Err(ArrayError::CodecError(CodecError::InvalidChecksum))
                ),
                "{codec:?}"
            );
        }

        let cached = ArrayCached::new(array, AsyncChunkCachePartialDecoder::new_chunk_limit(4))
            .with_codec_options(whole_chunks);
        store.reset();
        assert_eq!(
            cached
                .async_retrieve_array_subset::<Vec<u8>>(&[0..4], &Resources::default())
                .await?,
            [0, 1, 2, 3],
            "{codec:?}"
        );
        // A trailing checksum is also read, so that a truncated chunk errors rather than exposing it.
        assert!(store.bytes_read() <= 8, "{codec:?}: {}", store.bytes_read());
        for _ in 0..2 {
            assert!(
                matches!(
                    cached
                        .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                        .await,
                    Err(ArrayError::CodecError(CodecError::InvalidChecksum))
                ),
                "{codec:?}"
            );
        }
    }
    Ok(())
}

/// A partial decoder read of a whole chunk validates it under `WholeChunks` and `Always`, even if the decoder was created under `Never` and its codecs read the chunk in parts.
///
/// The `packbits` partial decoder reads the packed elements after its padding byte, and an empty shard reads only its index.
#[ambisync::test]
async fn async_whole_chunk_partial_decoder_reads() -> TestResult {
    let never = options(ValidateChecksums::Never);
    let whole_chunks = options(ValidateChecksums::WholeChunks);
    let always = options(ValidateChecksums::Always);
    for codec in codecs() {
        for (name, (store, array)) in [
            ("packbits", checksum_array(Some(packbits()), codec.clone())?),
            ("empty shard", empty_shard_array(codec.clone())?),
        ] {
            corrupt_chunk(&store, &array, |chunk| {
                corrupt_outer_checksum(codec.as_ref(), chunk);
            })?;
            for created in [never, whole_chunks] {
                let context = format!("{codec:?} {name} {:?}", created.validate_checksums());
                let decoder = array
                    .with_codec_options(created)
                    .async_partial_decoder(&[0], &Resources::default())
                    .await?;
                assert!(
                    decoder
                        .partial_decode(
                            &ArraySubset::new_with_ranges(&[0..4]),
                            &whole_chunks,
                            &Resources::default()
                        )
                        .await
                        .is_ok(),
                    "{context}"
                );
                assert!(
                    decoder
                        .partial_decode(&array.subset_all(), &never, &Resources::default())
                        .await
                        .is_ok(),
                    "{context}"
                );
                for options in [whole_chunks, always] {
                    assert!(
                        matches!(
                            decoder
                                .partial_decode(
                                    &array.subset_all(),
                                    &options,
                                    &Resources::default()
                                )
                                .await,
                            Err(CodecIoError::Codec(CodecError::InvalidChecksum))
                        ),
                        "{context} {options:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// A partial decoder cached in `ArrayCached` under `Never` still validates a later whole-chunk read under `WholeChunks`.
#[ambisync::test]
async fn async_never_cached_decoder_validates_later_whole_chunk_reads() -> TestResult {
    for codec in codecs() {
        let (store, array) = checksum_array(Some(packbits()), codec.clone())?;
        corrupt_chunk(&store, &array, |chunk| {
            corrupt_outer_checksum(codec.as_ref(), chunk);
        })?;
        let cached = ArrayCached::new(array, AsyncChunkCachePartialDecoder::new_chunk_limit(4));
        assert_eq!(
            cached
                .with_codec_options(options(ValidateChecksums::Never))
                .async_retrieve_array_subset::<Vec<u8>>(&[0..4], &Resources::default())
                .await?,
            [0, 1, 2, 3],
            "{codec:?}"
        );
        assert!(
            matches!(
                cached
                    .with_codec_options(options(ValidateChecksums::WholeChunks))
                    .async_retrieve_chunk::<Vec<u8>>(&[0], &Resources::default())
                    .await,
                Err(ArrayError::CodecError(CodecError::InvalidChecksum))
            ),
            "{codec:?}"
        );
        let mut output = [0u8; 32];
        assert!(
            matches!(
                cached
                    .with_codec_options(options(ValidateChecksums::WholeChunks))
                    .async_retrieve_chunk_into(
                        &[0],
                        &mut output_target(&mut output, &[32]),
                        &Resources::default()
                    )
                    .await,
                Err(ArrayError::CodecError(CodecError::InvalidChecksum))
            ),
            "{codec:?}"
        );
    }
    Ok(())
}

/// A whole-chunk read into a target under `WholeChunks` decodes and validates the whole chunk, and other reads into a target do not.
#[ambisync::test]
async fn async_whole_chunk_partial_decode_into() -> TestResult {
    let whole_chunks = options(ValidateChecksums::WholeChunks);
    let data: Vec<u8> = (0..32).collect();
    for codec in codecs() {
        let (store, array) = checksum_array(None, codec.clone())?;
        let decoder = array
            .with_codec_options(whole_chunks)
            .async_partial_decoder(&[0], &Resources::default())
            .await?;
        let subset_all = array.subset_all();

        let mut output = [0u8; 32];
        decoder
            .partial_decode_into(
                &subset_all,
                &mut output_target(&mut output, &[32]),
                &whole_chunks,
                &Resources::default(),
            )
            .await?;
        assert_eq!(output.as_slice(), data, "{codec:?}");

        let mut short = [0u8; 16];
        assert!(
            matches!(
                decoder
                    .partial_decode_into(
                        &subset_all,
                        &mut output_target(&mut short, &[16]),
                        &whole_chunks,
                        &Resources::default(),
                    )
                    .await,
                Err(CodecIoError::Codec(CodecError::InvalidNumberOfElements(_)))
            ),
            "{codec:?}"
        );

        corrupt_chunk(&store, &array, |chunk| corrupt_element(chunk, 8))?;
        let mut output = [0u8; 4];
        decoder
            .partial_decode_into(
                &ArraySubset::new_with_ranges(&[0..4]),
                &mut output_target(&mut output, &[4]),
                &whole_chunks,
                &Resources::default(),
            )
            .await?;
        assert_eq!(output, [0, 1, 2, 3], "{codec:?}");
        let mut output = [0u8; 32];
        assert!(
            matches!(
                decoder
                    .partial_decode_into(
                        &subset_all,
                        &mut output_target(&mut output, &[32]),
                        &whole_chunks,
                        &Resources::default(),
                    )
                    .await,
                Err(CodecIoError::Codec(CodecError::InvalidChecksum))
            ),
            "{codec:?}"
        );
    }
    Ok(())
}

/// A whole-chunk read of a missing chunk under `WholeChunks` is the fill value, or an error if it is undefined.
#[ambisync::test]
async fn async_whole_chunk_partial_decoder_missing_chunk() -> TestResult {
    let shape = [nz(32)];
    let whole_chunks = options(ValidateChecksums::WholeChunks);
    let subset_all = ArraySubset::new_with_shape(vec![32]);
    let store = Arc::new(MemoryStore::default());
    for codec in codecs() {
        for fill_value in [Some(FillValue::from(7u8)), None] {
            let context = format!("{codec:?} {fill_value:?}");
            let defined = fill_value.is_some();
            let chain =
                CodecChain::new(vec![], Arc::new(BytesCodec::default()), vec![codec.clone()])
                    .with_context(
                        data_type::uint8(),
                        fill_value,
                        &CodecSpecificOptions::default(),
                    )?;
            let handle = Arc::new((store.clone(), StoreKey::new("missing")?));
            let decoder: AsyncArrayPartialDecoder = Arc::new(ambisync::alt!(
                sync => PlannedArrayPartialDecoder::prepare_sync(
                    chain,
                    handle,
                    &shape,
                    &whole_chunks,
                    &Resources::default(),
                )?,
                async => PlannedArrayPartialDecoder::prepare_async(
                    chain,
                    handle,
                    &shape,
                    &whole_chunks,
                    &Resources::default(),
                )
                .await?
            ));

            let decoded = decoder
                .partial_decode(&subset_all, &whole_chunks, &Resources::default())
                .await;
            let mut output = [0u8; 32];
            let decoded_into = decoder
                .partial_decode_into(
                    &subset_all,
                    &mut output_target(&mut output, &[32]),
                    &whole_chunks,
                    &Resources::default(),
                )
                .await;
            if defined {
                assert_eq!(decoded?.into_fixed()?.as_ref(), [7; 32], "{context}");
                decoded_into?;
                assert_eq!(output, [7; 32], "{context}");
            } else {
                assert!(
                    matches!(
                        decoded,
                        Err(CodecIoError::Codec(CodecError::UndefinedFillValue))
                    ),
                    "{context}"
                );
                assert!(
                    matches!(
                        decoded_into,
                        Err(CodecIoError::Codec(CodecError::UndefinedFillValue))
                    ),
                    "{context}"
                );
            }
        }
    }
    Ok(())
}

/// The decoder of a shard with an outer checksum under `WholeChunks` delegates to the shard decoder it wraps, so it matches the unwrapped decoder under `Never`.
#[ambisync::test]
async fn async_whole_chunk_partial_decoder_delegates() -> TestResult {
    let whole_chunks = options(ValidateChecksums::WholeChunks);
    let never = options(ValidateChecksums::Never);
    let always = options(ValidateChecksums::Always);
    for codec in codecs() {
        let sharding = ShardingCodecBuilder::new(vec![nz(8)], &data_type::uint8()).build_arc();
        let (_store, array) = checksum_array(Some(sharding), codec.clone())?;
        let mut decoders = Vec::with_capacity(3);
        for options in [whole_chunks, never, always] {
            decoders.push(
                array
                    .with_codec_options(options)
                    .async_partial_decoder(&[0], &Resources::default())
                    .await?,
            );
        }
        let [decoder, unwrapped, cached] = decoders.as_slice() else {
            unreachable!()
        };
        assert_eq!(decoder.data_type(), &data_type::uint8(), "{codec:?}");
        assert_eq!(
            decoder.supports_partial_decode(),
            unwrapped.supports_partial_decode(),
            "{codec:?}"
        );
        // The shard decoder holds only its index of 4 subchunks, unless a bytes cache holds the validated shard.
        let index_size = 4 * 2 * size_of::<u64>();
        assert_eq!(decoder.size_held(), index_size, "{codec:?}");
        assert_eq!(unwrapped.size_held(), index_size, "{codec:?}");
        assert!(cached.size_held() > index_size, "{codec:?}");

        for options in [whole_chunks, never] {
            let grid = array
                .with_codec_options(options)
                .async_local_subchunk_grid_at_level(0, &[0], &Resources::default())
                .await?
                .unwrap();
            assert_eq!(grid.grid_shape(), [4], "{codec:?} {options:?}");
        }
    }
    Ok(())
}

/// `WholeChunks` validates a read of a whole subchunk, even if its partial decoder would read it in parts.
///
/// `packbits` subchunks are read after a padding byte, and nested shards read their index separately.
#[ambisync::test]
async fn async_whole_chunks_validates_whole_subchunks() -> TestResult {
    let whole_chunks = options(ValidateChecksums::WholeChunks);
    let never = options(ValidateChecksums::Never);
    let nested: UnboundArrayToBytesCodec =
        ShardingCodecBuilder::new(vec![nz(4)], &data_type::uint8()).build_arc();
    for codec in codecs() {
        for (name, a2b) in [
            ("bytes", None),
            ("packbits", Some(packbits())),
            ("sharding", Some(nested.clone())),
        ] {
            let (store, array) = sharded_array(a2b, codec.clone())?;
            // Corrupt an element of the second subchunk.
            corrupt_chunk(&store, &array, |shard| corrupt_element(shard, 8))?;
            let whole_chunks = array.with_codec_options(whole_chunks);
            assert!(
                whole_chunks
                    .async_retrieve_array_subset::<Vec<u8>>(&[8..10], &Resources::default())
                    .await
                    .is_ok(),
                "{codec:?} {name}"
            );
            for subset in [[8..16], [0..24]] {
                assert!(
                    matches!(
                        whole_chunks
                            .async_retrieve_array_subset::<Vec<u8>>(&subset, &Resources::default())
                            .await,
                        Err(ArrayError::CodecError(CodecError::InvalidChecksum))
                    ),
                    "{codec:?} {name} {subset:?}"
                );
            }
            assert!(
                array
                    .with_codec_options(never)
                    .async_retrieve_array_subset::<Vec<u8>>(&[8..16], &Resources::default())
                    .await
                    .is_ok(),
                "{codec:?} {name}"
            );
        }
    }
    Ok(())
}

/// A partial decoder that reads the whole chunk anyway validates checksums under `WholeChunks`.
#[ambisync::test]
async fn async_whole_chunks_validates_forced_array_cache() -> TestResult {
    for codec in codecs() {
        for (_store, array) in whole_read_arrays(&codec)? {
            let err = array
                .with_codec_options(options(ValidateChecksums::WholeChunks))
                .async_partial_decoder(&[0], &Resources::default())
                .await
                .err();
            assert!(
                matches!(
                    err,
                    Some(ArrayError::CodecError(CodecError::InvalidChecksum))
                ),
                "{codec:?}: {err:?}"
            );
            assert!(
                array
                    .with_codec_options(options(ValidateChecksums::Never))
                    .async_partial_decoder(&[0], &Resources::default())
                    .await
                    .is_ok(),
                "{codec:?}"
            );
        }
    }
    Ok(())
}

/// Out-of-bounds reads of a source with a stripped checksum must never leak raw checksum bytes.
#[test]
fn stripped_checksum_rejects_out_of_bounds_ranges() {
    for codec in codecs() {
        let SourceStep::Strip { prefix, suffix } = codec.source_step() else {
            panic!("{codec:?} does not strip its checksum");
        };
        let source = ByteSource::memory(CowBytes::from(encoded(codec.as_ref())))
            .strip(prefix, suffix)
            .unwrap();
        for range in [
            ByteRange::FromStart(30, Some(6)),
            ByteRange::FromStart(32, Some(4)),
            ByteRange::FromStart(0, Some(36)),
            ByteRange::FromStart(33, None),
            ByteRange::Suffix(34),
            ByteRange::Suffix(36),
            ByteRange::Suffix(u64::MAX),
        ] {
            assert!(
                source.read_inline(&[range], false).is_err(),
                "{codec:?} {range:?}"
            );
        }
    }
}
