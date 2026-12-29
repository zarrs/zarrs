//! Regression tests for lossy array-to-array codecs during partial decode and partial encode.
#![allow(missing_docs)]

use std::sync::Arc;

use zarrs::array::codec::FixedScaleOffsetCodec;
use zarrs::array::{ArrayBuilder, ArrayBytes, ArraySubset, Resources, data_type};
use zarrs::metadata_ext::codec::fixedscaleoffset::FixedScaleOffsetCodecConfiguration;
use zarrs::storage::store::MemoryStore;
use zarrs_codec::CodecOptions;

fn fixed_scale_offset_f32_to_i32() -> Arc<FixedScaleOffsetCodec> {
    let config: FixedScaleOffsetCodecConfiguration =
        serde_json::from_str(r#"{"offset": 0.0, "scale": 1.0, "dtype": "f4", "astype": "i4"}"#)
            .unwrap();
    Arc::new(FixedScaleOffsetCodec::new_with_configuration(&config).unwrap())
}

#[test]
fn same_type_fixedscaleoffset_distinguishes_missing_and_stored_zeros() {
    let resources = Resources::default();
    let config = serde_json::from_str(r#"{"offset":-0.25,"scale":1,"dtype":"f4"}"#).unwrap();
    let codec = FixedScaleOffsetCodec::new_with_configuration(&config).unwrap();
    let array = ArrayBuilder::new(vec![8], vec![4], data_type::float32(), 0.0f32)
        .array_to_array_codecs(vec![Arc::new(codec)])
        .bytes_to_bytes_codecs(vec![])
        .build(Arc::new(MemoryStore::new()), "/array")
        .unwrap();
    // SAFETY: sixteen zero bytes encode four f32 elements with this codec chain.
    unsafe { array.store_encoded_chunk(&[1], vec![0; 16].into()).unwrap() };
    let subset = ArraySubset::new_with_ranges(&[1..3]);
    for (index, fill) in [(0, 0.0f32), (1, -0.25)] {
        let values: Vec<f32> = array
            .retrieve_partial_chunk(&[index], &subset, &resources)
            .unwrap();
        assert_eq!(values, [fill; 2]);
        let decoder = array.partial_decoder(&[index], &resources).unwrap();
        let values = decoder
            .partial_decode(&subset, array.codec_options(), &resources)
            .unwrap();
        assert_eq!(
            values.into_fixed().unwrap().as_ref(),
            fill.to_ne_bytes().repeat(2)
        );
    }
}

#[test]
fn fixedscaleoffset_missing_chunk_partial_decode_returns_outer_fill_value() {
    let resources = Resources::default();
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 0.5f32)
        .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")
        .unwrap();

    let whole: Vec<f32> = array.retrieve_chunk(&[0], &resources).unwrap();
    assert_eq!(whole, vec![0.5; 4]);

    let partial: Vec<f32> = array
        .retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..2]), &resources)
        .unwrap();
    assert_eq!(partial, vec![0.5; 2]);

    let decoder = array.partial_decoder(&[0], &resources).unwrap();
    let prepared_partial = decoder
        .partial_decode(
            &ArraySubset::new_with_ranges(&[0..2]),
            array.codec_options(),
            &resources,
        )
        .unwrap();
    assert_eq!(
        prepared_partial.into_fixed().unwrap().as_ref(),
        [0.5f32; 2]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>()
            .as_slice()
    );
}

#[cfg(feature = "pcodec")]
#[test]
fn fixedscaleoffset_distinguishes_missing_and_stored_fill_with_cached_decoder() {
    use zarrs::array::codec::PcodecCodec;

    let resources = Resources::default();
    let array = ArrayBuilder::new(vec![8], vec![4], data_type::float32(), 0.5f32)
        .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
        .array_to_bytes_codec(Arc::new(
            PcodecCodec::new_with_configuration(&Default::default()).unwrap(),
        ))
        .build(Arc::new(MemoryStore::new()), "/array")
        .unwrap()
        .with_codec_options(CodecOptions::default().with_store_empty_chunks(true));
    array
        .store_chunk(&[1], vec![0.5f32; 4], &resources)
        .unwrap();

    // Only the stored fill has been rounded to an integer by fixedscaleoffset.
    for (index, expected) in [(0, 0.5f32), (1, 0.0)] {
        let values: Vec<f32> = array
            .retrieve_partial_chunk(&[index], &ArraySubset::new_with_ranges(&[1..3]), &resources)
            .unwrap();
        assert_eq!(values, [expected; 2]);
    }
}

#[test]
fn fixedscaleoffset_partial_encode_non_fill_encoding_to_encoded_fill_not_erased() {
    let resources = Resources::default();
    let options = CodecOptions::default().with_experimental_partial_encoding(true);
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 0.5f32)
        .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")
        .unwrap()
        .with_codec_options(options);

    // 0.1f32 encodes to 0i32 (same as encoded fill value of 0.5f32), but is not the fill value.
    let encoder = array.partial_encoder(&[0], &resources).unwrap();
    let whole = ArraySubset::new_with_ranges(&[0..4]);
    let bytes = ArrayBytes::from(
        [0.1f32; 4]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    encoder
        .partial_encode(&whole, &bytes, &options, &resources)
        .unwrap();

    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_some());
    assert_eq!(
        array.retrieve_chunk::<Vec<f32>>(&[0], &resources).unwrap(),
        vec![0.0; 4]
    );
}

#[cfg(feature = "sharding")]
mod sharded {
    use std::num::NonZeroU64;

    use super::*;
    use zarrs::array::Array;
    use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;

    fn f32_bytes(elements: &[f32]) -> ArrayBytes<'static> {
        ArrayBytes::from(
            elements
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        )
    }

    /// A shard of two `int32` elements per subchunk.
    fn int32_sharding() -> ShardingCodecBuilder {
        ShardingCodecBuilder::new(vec![NonZeroU64::new(2).unwrap()], &data_type::int32())
    }

    /// A single chunk of eight `float32` elements with a fill value (0.5) that encodes to 0 and decodes to 0.0.
    ///
    /// The scaled integers are sharded, within outer subchunks of four elements if `nested`.
    fn array(nested: bool) -> Array<MemoryStore> {
        let options = CodecOptions::default().with_experimental_partial_encoding(true);
        let mut builder = ArrayBuilder::new(vec![8], vec![8], data_type::float32(), 0.5f32);
        if nested {
            let mut outer =
                ShardingCodecBuilder::new(vec![NonZeroU64::new(4).unwrap()], &data_type::float32());
            outer
                .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
                .array_to_bytes_codec(int32_sharding().build_arc());
            builder.array_to_bytes_codec(outer.build_arc());
        } else {
            builder
                .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
                .array_to_bytes_codec(int32_sharding().build_arc());
        }
        builder
            .bytes_to_bytes_codecs(vec![])
            .build(Arc::new(MemoryStore::new()), "/array")
            .unwrap()
            .with_codec_options(options)
    }

    fn partial_encode(array: &Array<MemoryStore>, start: u64, elements: &[f32]) {
        let resources = Resources::default();
        array
            .partial_encoder(&[0], &resources)
            .unwrap()
            .partial_encode(
                &ArraySubset::new_with_ranges(&[start..start + elements.len() as u64]),
                &f32_bytes(elements),
                array.codec_options(),
                &resources,
            )
            .unwrap();
    }

    fn retrieve(array: &Array<MemoryStore>) -> Vec<f32> {
        array.retrieve_chunk(&[0], &Resources::default()).unwrap()
    }

    #[test]
    #[ignore = "partial encoding of a shard loses values that encode to the encoded fill value"] // FIXME
    fn partial_encode_of_values_encoding_to_the_encoded_fill_is_stored() {
        let array_flat = array(false);
        partial_encode(&array_flat, 0, &[0.2; 2]);
        assert_eq!(retrieve(&array_flat), [0.0; 8]);

        // Part of, then all of, a missing outer subchunk
        for len in [2, 4] {
            let array_nested = array(true);
            partial_encode(&array_nested, 0, &vec![0.2; len]);
            assert_eq!(
                retrieve(&array_nested),
                [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5]
            );
        }
    }

    #[test]
    #[ignore = "partial encoding of a shard loses values that encode to the encoded fill value"] // FIXME
    fn partial_encode_of_the_fill_value_retains_untouched_elements() {
        for nested in [false, true] {
            let array = array(nested);
            array
                .store_chunk(&[0], vec![0.1f32; 8], &Resources::default())
                .unwrap();
            assert_eq!(retrieve(&array), [0.0; 8], "nested={nested}");
            partial_encode(&array, 0, &[0.5; 2]);
            assert_eq!(&retrieve(&array)[2..], [0.0; 6], "nested={nested}");
        }
    }

    #[test]
    fn partial_encode_of_the_fill_value_leaves_a_missing_chunk_absent() {
        for nested in [false, true] {
            let array = array(nested);
            partial_encode(&array, 0, &[0.5; 2]);
            assert!(
                array.retrieve_encoded_chunk(&[0]).unwrap().is_none(),
                "nested={nested}"
            );
        }
    }
}

#[cfg(feature = "bitround")]
#[test]
fn bitround_missing_chunk_partial_decode_and_partial_encode() {
    use zarrs::array::codec::BitroundCodec;

    let resources = Resources::default();
    let options = CodecOptions::default().with_experimental_partial_encoding(true);
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(vec![2], vec![2], data_type::float32(), 1.1f32)
        .array_to_array_codecs(vec![Arc::new(BitroundCodec::new(0))])
        .bytes_to_bytes_codecs(vec![])
        .build(store, "/array")
        .unwrap()
        .with_codec_options(options);

    // Missing chunk partial decode must return outer fill value (1.1), not encoded fill value (1.0).
    let partial: Vec<f32> = array
        .retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..1]), &resources)
        .unwrap();
    assert_eq!(partial, vec![1.1]);

    // Writing exact fill value to a subset of a missing chunk leaves it absent.
    let encoder = array.partial_encoder(&[0], &resources).unwrap();
    let fill_one = ArrayBytes::from(1.1f32.to_ne_bytes().to_vec());
    encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..1]),
            &fill_one,
            &options,
            &resources,
        )
        .unwrap();
    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_none());

    // Whole-chunk partial encode of non-fill [1.2, 1.2] (rounds to [1.0, 1.0]) must store the chunk.
    let non_fill_whole = ArrayBytes::from(
        [1.2f32; 2]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..2]),
            &non_fill_whole,
            &options,
            &resources,
        )
        .unwrap();
    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_some());
    assert_eq!(
        array.retrieve_chunk::<Vec<f32>>(&[0], &resources).unwrap(),
        vec![1.0, 1.0]
    );

    // Whole-chunk partial encode of exact fill value [1.1, 1.1] erases the chunk.
    let fill_whole = ArrayBytes::from(
        [1.1f32; 2]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    encoder
        .partial_encode(
            &ArraySubset::new_with_ranges(&[0..2]),
            &fill_whole,
            &options,
            &resources,
        )
        .unwrap();
    assert!(array.retrieve_encoded_chunk(&[0]).unwrap().is_none());
}

#[cfg(feature = "async")]
mod r#async {
    use super::*;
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

    fn async_memory_store() -> Arc<SyncToAsyncStorageAdapter<MemoryStore, TokioSpawnBlocking>> {
        Arc::new(SyncToAsyncStorageAdapter::new(
            Arc::new(MemoryStore::new()),
            TokioSpawnBlocking,
        ))
    }

    #[tokio::test]
    async fn async_fixedscaleoffset_missing_decode_and_partial_encode() {
        let resources = Resources::default();
        let options = CodecOptions::default().with_experimental_partial_encoding(true);
        let array = ArrayBuilder::new(vec![4], vec![4], data_type::float32(), 0.5f32)
            .array_to_array_codecs(vec![fixed_scale_offset_f32_to_i32()])
            .bytes_to_bytes_codecs(vec![])
            .build(async_memory_store(), "/array")
            .unwrap()
            .with_codec_options(options);

        let partial: Vec<f32> = array
            .async_retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..2]), &resources)
            .await
            .unwrap();
        assert_eq!(partial, vec![0.5; 2]);

        let encoder = array.async_partial_encoder(&[0], &resources).await.unwrap();
        let bytes = ArrayBytes::from(
            [0.1f32; 4]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..4]),
                &bytes,
                &options,
                &resources,
            )
            .await
            .unwrap();
        assert!(
            array
                .async_retrieve_encoded_chunk(&[0])
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(
            array
                .async_retrieve_chunk::<Vec<f32>>(&[0], &resources)
                .await
                .unwrap(),
            vec![0.0; 4]
        );
    }

    #[cfg(feature = "bitround")]
    #[tokio::test]
    async fn async_bitround_missing_decode_and_partial_encode() {
        use zarrs::array::codec::BitroundCodec;

        let resources = Resources::default();
        let options = CodecOptions::default().with_experimental_partial_encoding(true);
        let array = ArrayBuilder::new(vec![2], vec![2], data_type::float32(), 1.1f32)
            .array_to_array_codecs(vec![Arc::new(BitroundCodec::new(0))])
            .bytes_to_bytes_codecs(vec![])
            .build(async_memory_store(), "/array")
            .unwrap()
            .with_codec_options(options);

        let partial: Vec<f32> = array
            .async_retrieve_partial_chunk(&[0], &ArraySubset::new_with_ranges(&[0..1]), &resources)
            .await
            .unwrap();
        assert_eq!(partial, vec![1.1]);

        let encoder = array.async_partial_encoder(&[0], &resources).await.unwrap();
        let non_fill_whole = ArrayBytes::from(
            [1.2f32; 2]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        encoder
            .partial_encode(
                &ArraySubset::new_with_ranges(&[0..2]),
                &non_fill_whole,
                &options,
                &resources,
            )
            .await
            .unwrap();
        assert!(
            array
                .async_retrieve_encoded_chunk(&[0])
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(
            array
                .async_retrieve_chunk::<Vec<f32>>(&[0], &resources)
                .await
                .unwrap(),
            vec![1.0, 1.0]
        );
    }
}
