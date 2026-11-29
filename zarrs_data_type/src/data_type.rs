use std::any::Any;
use std::borrow::Cow;
use std::fmt::Debug;
use std::sync::Arc;

use zarrs_metadata::v2::DataTypeMetadataV2;
use zarrs_metadata::v3::MetadataV3;
use zarrs_metadata::{Configuration, FillValueMetadata};
use zarrs_plugin::{ExtensionName, MaybeSend, MaybeSync, ZarrVersion};

use crate::{
    DATA_TYPE_RUNTIME_REGISTRY_V2, DATA_TYPE_RUNTIME_REGISTRY_V3, DataTypeCreateError,
    DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypePluginV2, DataTypePluginV3,
    FillValue, OptionalDataType,
};

/// A data type implementing [`DataTypeTraits`].
#[non_exhaustive]
#[derive(Debug, Clone, derive_more::From)]
pub enum DataType {
    /// A fixed-size data type.
    Fixed(Arc<dyn FixedDataTypeTraits>),
    /// A variable-size data type.
    Variable(Arc<dyn VariableDataTypeTraits>),
    /// An optional data type with a validity mask and dense inner data.
    Optional(Arc<dyn OptionalDataTypeTraits>),
}

impl std::ops::Deref for DataType {
    type Target = dyn DataTypeTraits;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Fixed(data_type) => data_type.as_ref(),
            Self::Variable(data_type) => data_type.as_ref(),
            Self::Optional(data_type) => data_type.as_ref(),
        }
    }
}

impl AsRef<dyn DataTypeTraits> for DataType {
    fn as_ref(&self) -> &(dyn DataTypeTraits + 'static) {
        std::ops::Deref::deref(self)
    }
}

impl PartialEq for DataType {
    fn eq(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
            && self.as_ref().eq(other.as_ref())
    }
}

impl Eq for DataType {}

impl std::fmt::Display for DataType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v3_name = self.name(ZarrVersion::V3);
        let v2_name = self.name(ZarrVersion::V2);

        match (v3_name, v2_name) {
            (Some(v3), Some(v2)) if v3 != v2 => write!(f, "{v3} / {v2}"),
            (Some(name), _) | (_, Some(name)) => write!(f, "{name}"),
            (None, None) => write!(f, "<unknown data type>"),
        }
    }
}

impl<T: DataTypeTraits + 'static> From<Arc<T>> for DataType {
    fn from(data_type: Arc<T>) -> Self {
        data_type.into_data_type()
    }
}

impl From<Arc<dyn DataTypeTraits>> for DataType {
    fn from(data_type: Arc<dyn DataTypeTraits>) -> Self {
        data_type.into_data_type()
    }
}

impl ExtensionName for DataType {
    fn name(&self, version: ZarrVersion) -> Option<Cow<'static, str>> {
        self.as_ref().name(version)
    }
}

/// Data type metadata for different Zarr versions.
#[derive(Debug, Clone, Copy, derive_more::From)]
pub enum DataTypeMetadata<'a> {
    /// Zarr V3 metadata.
    V3(&'a MetadataV3),
    /// Zarr V2 metadata.
    V2(&'a DataTypeMetadataV2),
}

maybe_send_sync::cfg_send! {
    /// [`Any`] with the [`Send`] and [`Sync`] bounds of [`DataTypeTraits`].
    type ErasedDataType = dyn Any + Send + Sync;

    /// Downcast a data type to `T`.
    fn downcast_erased_arc<T: DataTypeTraits>(any: Arc<ErasedDataType>) -> Option<Arc<T>> {
        any.downcast::<T>().ok()
    }
}

maybe_send_sync::cfg_not_send! {
    /// [`Any`], as [`DataTypeTraits`] does not require [`Send`] and [`Sync`] here.
    type ErasedDataType = dyn Any;

    /// Downcast a data type to `T`.
    ///
    /// `Arc::downcast` requires `dyn Any + Send + Sync`, so cast the pointer instead.
    fn downcast_erased_arc<T: DataTypeTraits>(any: Arc<ErasedDataType>) -> Option<Arc<T>> {
        if !(*any).is::<T>() {
            return None;
        }
        let ptr = Arc::into_raw(any).cast::<T>();
        // SAFETY: The check above used the concrete type of this same allocation.
        Some(unsafe { Arc::from_raw(ptr) })
    }
}

impl DataType {
    /// Create a data type.
    pub fn new<T: DataTypeTraits + 'static>(data_type: T) -> Self {
        Arc::new(data_type).into()
    }

    /// Create a data type from metadata.
    ///
    /// # Errors
    /// Returns [`DataTypeCreateError`] if the metadata is invalid or not associated with a registered data type plugin.
    pub fn from_metadata<'a>(
        metadata: impl Into<DataTypeMetadata<'a>>,
    ) -> Result<Self, DataTypeCreateError> {
        match metadata.into() {
            DataTypeMetadata::V2(metadata) => Self::from_metadata_v2(metadata),
            DataTypeMetadata::V3(metadata) => Self::from_metadata_v3(metadata),
        }
    }

    /// Create a data type from V3 metadata.
    ///
    /// # Errors
    ///
    /// Returns a [`DataTypeCreateError`] if the metadata is invalid or not associated with a registered data type plugin.
    fn from_metadata_v3(metadata: &MetadataV3) -> Result<Self, DataTypeCreateError> {
        // Validate must_understand for V3
        if !metadata.must_understand() {
            return Err(DataTypeCreateError::Other(
                r#"data type must not have `"must_understand": false`"#.to_string(),
            ));
        }

        let name = metadata.name();

        // Check runtime registry first (higher priority)
        {
            let result = DATA_TYPE_RUNTIME_REGISTRY_V3.with_plugins(|plugins| {
                for plugin in plugins {
                    if plugin.match_name(name) {
                        return Some(plugin.create(metadata));
                    }
                }
                None
            });
            if let Some(result) = result {
                return result;
            }
        }

        // Fall back to compile-time registered plugins
        for plugin in inventory::iter::<DataTypePluginV3> {
            if plugin.match_name(name) {
                return plugin.create(metadata);
            }
        }
        Err(DataTypeCreateError::Unsupported {
            name: name.to_string(),
        })
    }

    /// Create a data type from V2 metadata.
    ///
    /// # Errors
    ///
    /// Returns a [`DataTypeCreateError`] if the metadata is invalid or not associated with a registered data type plugin.
    fn from_metadata_v2(metadata: &DataTypeMetadataV2) -> Result<Self, DataTypeCreateError> {
        let name = match metadata {
            DataTypeMetadataV2::Simple(s) => s.as_str(),
            DataTypeMetadataV2::Structured(_) => "structured_v2", // special case name for V2 structured types
        };

        // Check runtime registry first (higher priority)
        {
            let result = DATA_TYPE_RUNTIME_REGISTRY_V2.with_plugins(|plugins| {
                for plugin in plugins {
                    if plugin.match_name(name) {
                        return Some(plugin.create(metadata));
                    }
                }
                None
            });
            if let Some(result) = result {
                return result;
            }
        }

        // Fall back to compile-time registered plugins
        for plugin in inventory::iter::<DataTypePluginV2> {
            if plugin.match_name(name) {
                return plugin.create(metadata);
            }
        }
        Err(DataTypeCreateError::Unsupported {
            name: name.to_string(),
        })
    }

    /// Returns true if this data type is of type `T`.
    #[must_use]
    pub fn is<T>(&self) -> bool
    where
        T: 'static,
    {
        self.as_ref().as_any().is::<T>()
    }

    /// Downcast this data type to type `T`.
    #[must_use]
    pub fn downcast_ref<T>(&self) -> Option<&T>
    where
        T: 'static,
    {
        self.as_ref().as_any().downcast_ref::<T>()
    }

    /// Downcast this data type to a shared `Arc<T>`, without cloning the data type.
    ///
    /// Returns [`None`] if this data type is not of type `T`.
    #[must_use]
    pub fn downcast_arc<T: DataTypeTraits>(&self) -> Option<Arc<T>> {
        let any: Arc<ErasedDataType> = match self {
            Self::Fixed(data_type) => data_type.clone(),
            Self::Variable(data_type) => data_type.clone(),
            Self::Optional(data_type) => data_type.clone(),
        };
        downcast_erased_arc(any)
    }

    /// Returns `true` for [`DataType::Fixed`].
    #[must_use]
    pub fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed(_))
    }

    /// Returns `true` for [`DataType::Variable`].
    #[must_use]
    pub fn is_variable(&self) -> bool {
        matches!(self, Self::Variable(_))
    }

    /// Returns true if this is an optional data type.
    #[must_use]
    pub fn is_optional(&self) -> bool {
        matches!(self, Self::Optional(_))
    }

    /// Returns the fixed-size traits if this is a fixed-size data type.
    #[must_use]
    pub fn as_fixed(&self) -> Option<&dyn FixedDataTypeTraits> {
        match self {
            Self::Fixed(data_type) => Some(data_type.as_ref()),
            Self::Variable(_) | Self::Optional(_) => None,
        }
    }

    /// Returns the variable-size traits if this is a variable-size data type.
    #[must_use]
    pub fn as_variable(&self) -> Option<&dyn VariableDataTypeTraits> {
        match self {
            Self::Variable(data_type) => Some(data_type.as_ref()),
            Self::Fixed(_) | Self::Optional(_) => None,
        }
    }

    /// Returns the optional type wrapper if this is an optional data type.
    #[must_use]
    pub fn as_optional(&self) -> Option<&dyn OptionalDataTypeTraits> {
        match self {
            Self::Optional(data_type) => Some(data_type.as_ref()),
            Self::Fixed(_) | Self::Variable(_) => None,
        }
    }

    /// For optional types: returns the inner data type.
    ///
    /// Returns `None` if this is not an optional type.
    #[must_use]
    pub fn optional_inner(&self) -> Option<&DataType> {
        self.as_optional().map(OptionalDataTypeTraits::data_type)
    }

    /// Wrap this data type in an optional type.
    #[must_use]
    pub fn to_optional(&self) -> DataType {
        Arc::new(OptionalDataType::new(self.clone())).into()
    }
}

/// Trait for creating a data type from Zarr V3 metadata.
///
/// Types implementing this trait can be registered as V3 data type plugins via [`DataTypePluginV3`](crate::DataTypePluginV3).
pub trait DataTypeTraitsV3 {
    /// Create a data type from Zarr V3 metadata.
    ///
    /// # Errors
    /// Returns [`DataTypeCreateError`] if the plugin cannot be created.
    fn create(metadata: &MetadataV3) -> Result<DataType, DataTypeCreateError>
    where
        Self: Sized;
}

/// Trait for creating a data type from Zarr V2 metadata.
///
/// Types implementing this trait can be registered as V2 data type plugins via [`DataTypePluginV2`](crate::DataTypePluginV2).
pub trait DataTypeTraitsV2 {
    /// Create a data type from Zarr V2 metadata.
    ///
    /// # Errors
    /// Returns [`DataTypeCreateError`] if the plugin cannot be created.
    fn create(metadata: &DataTypeMetadataV2) -> Result<DataType, DataTypeCreateError>
    where
        Self: Sized;
}

/// Traits for a data type extension.
///
/// The in-memory size of a data type can differ between its associated Rust structure and the *serialised* [`ArrayBytes`](https://docs.rs/zarrs/latest/zarrs/array/enum.ArrayBytes.html) passed into the codec pipeline.
/// For example, a Rust struct that has padding bytes can be converted to tightly packed bytes before it is passed into the codec pipeline for encoding, and vice versa for decoding.
///
/// It is recommended to define a concrete structure representing a single element of a custom data type that implements [`Element`](https://docs.rs/zarrs/latest/zarrs/array/trait.Element.html) and [`ElementOwned`](https://docs.rs/zarrs/latest/zarrs/array/trait.ElementOwned.html).
/// These traits have `into_array_bytes` and `from_array_bytes` methods for this purpose that enable custom data types to be used with the generic [`Array`](https://docs.rs/zarrs/latest/zarrs/array/struct.Array.html) store and retrieve methods.
/// These methods should encode data to and from native endianness if endianness is applicable, unless the endianness should be explicitly fixed.
/// Note that codecs that act on numerical data typically expect the data to be in native endianness.
///
/// A custom data type must also directly handle conversion of fill value metadata to fill value bytes, and vice versa.
pub trait DataTypeTraits: Any + ExtensionName + Debug + MaybeSend + MaybeSync {
    /// Wrap this shared instance in its [`DataType`] variant.
    fn into_data_type(self: Arc<Self>) -> DataType;

    /// The configuration of the data type.
    fn configuration(&self, version: ZarrVersion) -> Configuration;

    /// The Zarr V3 configuration of the data type.
    fn configuration_v3(&self) -> Configuration {
        self.configuration(ZarrVersion::V3)
    }

    /// The Zarr V2 configuration of the data type.
    fn configuration_v2(&self) -> Configuration {
        self.configuration(ZarrVersion::V2)
    }

    /// Create a fill value from metadata.
    ///
    /// # Errors
    /// Returns [`DataTypeFillValueMetadataError`] if the fill value is incompatible with the data type.
    fn fill_value(
        &self,
        fill_value_metadata: &FillValueMetadata,
        version: ZarrVersion,
    ) -> Result<FillValue, DataTypeFillValueMetadataError>;

    /// Create a fill value from Zarr V2 metadata.
    ///
    /// # Errors
    /// Returns [`DataTypeFillValueMetadataError`] if the fill value is incompatible with the data type.
    fn fill_value_v2(
        &self,
        fill_value_metadata: &FillValueMetadata,
    ) -> Result<FillValue, DataTypeFillValueMetadataError> {
        self.fill_value(fill_value_metadata, ZarrVersion::V2)
    }

    /// Create a fill value from Zarr V3 metadata.
    ///
    /// # Errors
    /// Returns [`DataTypeFillValueMetadataError`] if the fill value is incompatible with the data type.
    fn fill_value_v3(
        &self,
        fill_value_metadata: &FillValueMetadata,
    ) -> Result<FillValue, DataTypeFillValueMetadataError> {
        self.fill_value(fill_value_metadata, ZarrVersion::V3)
    }

    /// Create fill value metadata.
    ///
    /// # Errors
    /// Returns a [`DataTypeFillValueError`] if the metadata cannot be created from the fill value.
    ///
    /// An implementation must return an error if the fill value is invalid for the data type, including if its length differs from a fixed [`size`](FixedDataTypeTraits::size).
    /// Array builders and wrapping data types (e.g. `optional`) rely on this to validate fill values.
    fn metadata_fill_value(
        &self,
        fill_value: &FillValue,
    ) -> Result<FillValueMetadata, DataTypeFillValueError>;

    /// Compare this data type with another for equality.
    ///
    /// The default implementation compares type via [`TypeId`](std::any::TypeId) and configuration.
    /// Custom data types may override this for more efficient comparison.
    fn eq(&self, other: &dyn DataTypeTraits) -> bool {
        self.as_any().type_id() == other.as_any().type_id()
            && self.configuration(ZarrVersion::V3) == other.configuration(ZarrVersion::V3)
    }

    /// Returns self as `Any` for downcasting.
    ///
    /// This enables accessing concrete type-specific methods (like `OptionalDataType::data_type()`).
    fn as_any(&self) -> &dyn Any;

    /// Returns the set of Rust element types this data type is compatible with.
    ///
    /// `Element` implementations use this to check compatibility without needing to know about every specific data type.
    /// Custom data types can override this to declare compatibility with existing `Element` implementations.
    ///
    /// Returns an empty slice by default (no automatic compatibility).
    fn compatible_element_types(&self) -> &'static [std::any::TypeId] {
        &[]
    }
}

/// A data type represented by fixed-size element bytes.
pub trait FixedDataTypeTraits: DataTypeTraits {
    /// The element size in bytes in the codec pipeline, which may differ from its Rust size.
    fn size(&self) -> usize;
}

/// A data type represented by element bytes and variable-length offsets.
pub trait VariableDataTypeTraits: DataTypeTraits {}

/// A data type represented by dense inner data and one validity mask per optional layer.
///
/// Internal fill values are `[0]` for null, or an inner fill value followed by `1` for present.
pub trait OptionalDataTypeTraits: DataTypeTraits {
    /// The inner data type.
    fn data_type(&self) -> &DataType;

    /// Returns whether the fill value is null.
    fn is_fill_value_null(&self, fill_value: &FillValue) -> bool {
        fill_value.as_ne_bytes().last() == Some(&0)
    }

    /// The inner fill value bytes, without the optional suffix.
    fn fill_value_inner_bytes<'a>(&self, fill_value: &'a FillValue) -> &'a [u8] {
        fill_value
            .as_ne_bytes()
            .split_last()
            .map_or(&[], |(_, inner)| inner)
    }
}
