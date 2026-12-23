//! The items of each codec variant shared by [`sync_prelude`](crate::sync_prelude) and `async_prelude`.

/// The [`prelude`](crate::prelude) and array-to-array codec items.
pub(crate) mod array_to_array {
    pub use crate::prelude::*;
    #[doc(no_inline)]
    pub use crate::{
        ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayPartialDecoderNoSubchunkingTraits,
        ArrayToArrayCodecDecodeIntoExt, ArrayToArrayCodecDirectDecodeTraits,
        ArrayToArrayCodecGeometryIdentityTraits, ArrayToArrayCodecGeometryTraits,
        ArrayToArrayCodecTraits, ChunkGridDecoded, ChunkGridDecodedRef, ChunkGridEncoded,
        ChunkGridEncodedRef, UnboundArrayToArrayCodecTraits,
    };
}

/// The [`prelude`](crate::prelude) and array-to-bytes codec items.
pub(crate) mod array_to_bytes {
    pub use crate::prelude::*;
    #[doc(no_inline)]
    pub use crate::{
        ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayPartialDecoderNoSubchunkingTraits,
        ArrayToBytesCodecDecodeIntoExt, ArrayToBytesCodecDirectDecodeTraits,
        ArrayToBytesCodecSubchunkingTraits, ArrayToBytesCodecTraits, BytesDecodeInput,
        BytesRepresentation, ChunkGridDecoded, ChunkGridDecodedRef, UnboundArrayToBytesCodecTraits,
    };
}

/// The [`prelude`](crate::prelude) and bytes-to-bytes codec items.
pub(crate) mod bytes_to_bytes {
    pub use crate::prelude::*;
    #[doc(no_inline)]
    pub use crate::{
        BytesRepresentation, BytesToBytesCodecDirectDecodeTraits, BytesToBytesCodecTraits,
    };
}
