//! Array to bytes codecs.

#[cfg(all(test, feature = "pcodec"))]
mod decode_into_test_util;

pub mod bytes;
pub mod codec_chain {
    //! Re-exports [`CodecChain`] and [`CodecChainBound`] from [`zarrs_codec`].

    pub use zarrs_codec::{CodecChain, CodecChainBound};
}
pub mod optional;
pub mod packbits;
pub mod vlen;
pub mod vlen_array;
pub mod vlen_bytes;
pub mod vlen_utf8;
pub mod vlen_v2;

#[cfg(feature = "pcodec")]
pub mod pcodec;
pub mod sharding;
#[cfg(feature = "zfp")]
pub mod zfp;
#[cfg(feature = "zfp")]
pub mod zfpy;
