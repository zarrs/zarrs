//! Codec options for encoding and decoding.

/// Per-operation codec options for encoding and decoding.
///
/// These are passed at each encode/decode call and control runtime behaviour such as checksum validation, storing empty chunks, and partial encoding.
/// They are distinct from [`CodecSpecificOptions`](super::CodecSpecificOptions), which carry codec-specific configuration,
/// and [`ComputeResources`](super::ComputeResources), which set the compute resources an operation may use.
///
/// The default values are:
/// - `validate_checksums`: [`ValidateChecksums::Always`]
/// - `store_empty_chunks`: `false`
/// - `experimental_partial_encoding`: `false`
#[derive(Debug, Clone, Copy, Default)]
pub struct CodecOptions {
    validate_checksums: ValidateChecksums,
    store_empty_chunks: bool,
    experimental_partial_encoding: bool,
}

/// How checksums are validated when decoding.
///
/// Checksum codecs (e.g. `crc32c`, `fletcher32`, `adler32`) store a checksum alongside the encoded
/// data. Validating a whole chunk is cheap relative to decoding it, but validating a partial read
/// requires the entire encoded chunk to be decoded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ValidateChecksums {
    /// Validate checksums whenever a chunk is decoded, including partial reads.
    ///
    /// A partial read decodes and validates the entire encoded chunk before returning the requested
    /// byte ranges.
    #[default]
    Always,
    /// Validate checksums only when a whole chunk is decoded.
    ///
    /// A partial read strips the checksum without validating it.
    /// An array partial decoder read covering the whole chunk is validated.
    WholeChunks,
    /// Never validate checksums.
    Never,
}

impl ValidateChecksums {
    /// Return whether a whole chunk decode should validate the checksum.
    #[must_use]
    pub fn validate_whole_chunk(self) -> bool {
        !matches!(self, Self::Never)
    }

    /// Return whether a partial read should validate the checksum.
    #[must_use]
    pub fn validate_partial_read(self) -> bool {
        matches!(self, Self::Always)
    }
}

impl CodecOptions {
    /// Return the validate checksums setting.
    #[must_use]
    pub fn validate_checksums(&self) -> ValidateChecksums {
        self.validate_checksums
    }

    /// Set how checksums are validated.
    pub fn set_validate_checksums(&mut self, validate_checksums: ValidateChecksums) -> &mut Self {
        self.validate_checksums = validate_checksums;
        self
    }

    /// Set how checksums are validated.
    #[must_use]
    pub fn with_validate_checksums(mut self, validate_checksums: ValidateChecksums) -> Self {
        self.validate_checksums = validate_checksums;
        self
    }

    /// Return the store empty chunks setting.
    #[must_use]
    pub fn store_empty_chunks(&self) -> bool {
        self.store_empty_chunks
    }

    /// Set whether or not to store empty chunks.
    pub fn set_store_empty_chunks(&mut self, store_empty_chunks: bool) -> &mut Self {
        self.store_empty_chunks = store_empty_chunks;
        self
    }

    /// Set whether or not to store empty chunks.
    #[must_use]
    pub fn with_store_empty_chunks(mut self, store_empty_chunks: bool) -> Self {
        self.store_empty_chunks = store_empty_chunks;
        self
    }

    /// Return the experimental partial encoding setting.
    #[must_use]
    pub fn experimental_partial_encoding(&self) -> bool {
        self.experimental_partial_encoding
    }

    /// Set whether or not to use experimental partial encoding.
    pub fn set_experimental_partial_encoding(
        &mut self,
        experimental_partial_encoding: bool,
    ) -> &mut Self {
        self.experimental_partial_encoding = experimental_partial_encoding;
        self
    }

    /// Set whether or not to use experimental partial encoding.
    #[must_use]
    pub fn with_experimental_partial_encoding(
        mut self,
        experimental_partial_encoding: bool,
    ) -> Self {
        self.experimental_partial_encoding = experimental_partial_encoding;
        self
    }
}

/// Options for codec metadata.
#[derive(Debug, Clone, Copy)]
pub struct CodecMetadataOptions {
    codec_store_metadata_if_encode_only: bool,
}

impl Default for CodecMetadataOptions {
    fn default() -> Self {
        Self {
            codec_store_metadata_if_encode_only: true,
        }
    }
}

impl CodecMetadataOptions {
    /// Return the store metadata if encode only setting.
    #[must_use]
    pub fn codec_store_metadata_if_encode_only(&self) -> bool {
        self.codec_store_metadata_if_encode_only
    }

    /// Set the store metadata if encode only setting.
    #[must_use]
    pub fn with_codec_store_metadata_if_encode_only(mut self, enabled: bool) -> Self {
        self.codec_store_metadata_if_encode_only = enabled;
        self
    }

    /// Set the codec store metadata if encode only setting.
    pub fn set_codec_store_metadata_if_encode_only(&mut self, enabled: bool) -> &mut Self {
        self.codec_store_metadata_if_encode_only = enabled;
        self
    }
}
