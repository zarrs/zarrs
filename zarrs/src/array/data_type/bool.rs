//! The `bool` data type.

use zarrs_data_type::prelude::*;
use zarrs_metadata::FillValueMetadata;

use super::macros::register_data_type_plugin;

/// The `bool` data type.
#[derive(Debug, Clone, Copy)]
pub struct BoolDataType;
register_data_type_plugin!(BoolDataType);
zarrs_plugin::impl_extension_aliases!(BoolDataType,
    v3: "bool", [],
    v2: "|b1", ["|b1"]
);

impl FixedDataTypeTraits for BoolDataType {
    fn size(&self) -> usize {
        1
    }
}

impl DataTypeTraits for BoolDataType {
    fn into_data_type(self: std::sync::Arc<Self>) -> DataType {
        DataType::Fixed(self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(&self, _version: zarrs_plugin::ZarrVersion) -> zarrs_metadata::Configuration {
        zarrs_metadata::Configuration::default()
    }

    fn fill_value(
        &self,
        fill_value_metadata: &FillValueMetadata,
        version: zarrs_plugin::ZarrVersion,
    ) -> Result<FillValue, DataTypeFillValueMetadataError> {
        // V2 compatibility: 0/1 integers are accepted as false/true, null -> false
        if let Some(b) = fill_value_metadata.as_bool() {
            Ok(FillValue::from(b))
        } else if matches!(version, zarrs_plugin::ZarrVersion::V2) {
            // V2: accept 0/1 as false/true, null -> false
            if fill_value_metadata.is_null() {
                Ok(FillValue::from(false))
            } else {
                match fill_value_metadata.as_u64() {
                    Some(0) => Ok(FillValue::from(false)),
                    Some(1) => Ok(FillValue::from(true)),
                    _ => Err(DataTypeFillValueMetadataError),
                }
            }
        } else {
            Err(DataTypeFillValueMetadataError)
        }
    }

    fn metadata_fill_value(
        &self,
        fill_value: &FillValue,
    ) -> Result<FillValueMetadata, DataTypeFillValueError> {
        let bytes: [u8; 1] = fill_value
            .as_ne_bytes()
            .try_into()
            .map_err(|_| DataTypeFillValueError)?;
        Ok(FillValueMetadata::from(bytes[0] != 0))
    }

    fn compatible_element_types(&self) -> &'static [std::any::TypeId] {
        const TYPES: [std::any::TypeId; 1] = [std::any::TypeId::of::<bool>()];
        &TYPES
    }
}

zarrs_data_type::codec_traits::impl_bytes_data_type_traits!(BoolDataType, 1);
zarrs_data_type::codec_traits::impl_pack_bits_data_type_traits!(BoolDataType, 1, unsigned, 1);
