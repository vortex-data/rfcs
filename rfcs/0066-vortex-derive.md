- Start Date: 2026-12-27
- Authors: @v1gnesh
- RFC PR: TBD (renumber this file to match the PR)

# Vortex Derive

## Summary

Introduce vortex-derive and its proc-macro companion vortex-derive-macros, re-exported behind an opt-in derive feature on the top-level vortex crate. Together they derive Vortex logical data types, allocator-aware columnar builders, and bulk host-resident canonical readers (supporting both zero-copy borrowed views and owned row extraction) from Rust structs and enums.

## Motivation

Converting typed Rust records to and from Vortex arrays currently requires repetitive column-by-column boilerplate. For example, ManifestEntry in vortex-table/src/manifest.rs builds each column by hand, constructs a throwaway empty array just to compare schemas on read, and allocates a buffer and String per row to extract paths.

Rust applications working with structured records (nested structs, optional sub-records, lists, maps, fixed-width byte fields, decimals, and enums) benefit from a derive API built around Vortex's execution and memory model:

- Logical schema derivation from Rust types, enforcing invariants such as non-nullable map keys and non-nested nullability at compile time.
- Direct columnar building through explicit buffer allocators, without routing rows through recursive scalar objects or requiring Default on domain types.
- Bulk execution through an execution context on read, handling compressed, chunked, filtered, or device-resident inputs uniformly and exposing both zero-copy views and owned materialization.

## Design

### Example

```rust
use vortex::derive::{
    FixedBytes, Vortex, VortexReader, builder_for, read_vortex_array, to_vortex_array,
};

#[derive(Copy, Clone, Vortex)]
#[vortex(repr = "utf8")] // explicit: "utf8" | "u8" | "u16" | "u32" | "enum" | "union"
enum Status {
    Active,
    Suspended,
}

#[derive(Vortex)]
enum Payload {
    Click { x: f64, y: f64 }, // tag 0
    #[vortex(tag = 5)]
    Code(u32),                // tag 5
    Empty,                    // tag 6 (auto-increments from previous tag)
}

#[derive(Vortex)]
struct Record {
    id: u64,
    status: Status,
    digest: FixedBytes<16>,
    payload: Option<Payload>,
    tags: Vec<String>,
}

// Write: builds canonical columns directly with an explicit allocator.
let array = to_vortex_array(&records)?;
// Or stream chunks with a reusable builder:
// let mut builder = builder_for::<Record>(1024, &allocator);

// Read: executes columns, transfers buffers to host, and materializes masks once.
let reader = RecordReader::from_array(array, &mut ctx)?;
for i in 0..reader.len() {
    let view: RecordView<'_> = reader.view(i)?;
    let _digest: &[u8; 16] = view.digest;
    if let Some(PayloadView::Code(code)) = view.payload {
        let _ = code;
    }
}
let owned: Vec<Record> = read_vortex_array(array2, &mut ctx)?;
```

### Crate Structure and Dependencies

Because a Rust proc-macro crate cannot export runtime traits, the implementation uses two top-level sibling crates matching the published vortex-array and vortex-array-macros precedent:

- vortex-derive defines the runtime traits, composable schema wrappers, and built-in implementations, and re-exports the derive macros. Its base dependencies are vortex-derive-macros, vortex-array, vortex-buffer, vortex-mask, vortex-error, and hashbrown (the backing type of vortex_utils::aliases::HashMap).
- vortex-derive-macros is a proc-macro crate depending only on the workspace syn, quote, and proc-macro2 crates.
- Optional Cargo features on vortex-derive enable built-in extension crates without bloating the base dependency tree: `enum` (depends on vortex-enum and gates `#[vortex(repr = "enum")]`), `uuid` (depends on vortex-uuid and uuid), and `temporal` (depends on vortex-temporal and jiff).
- The top-level vortex facade re-exports vortex-derive behind an opt-in derive feature so external users keep a single dependency.
- Macro output defaults to `::vortex::derive` and supports `#[vortex(crate = "...")]` so internal workspace crates and direct vortex-derive consumers do not require proc-macro-crate.

### Core Traits

Type identity, encoding, and decoding are decoupled into three orthogonal layers so `#[derive(VortexType)]`, `#[derive(VortexEncode)]`, and `#[derive(VortexDecode)]` work independently, and write-only borrowed types such as `&str` and `&[T]` can implement encoding without decoding. `#[derive(Vortex)]` bundles all three.

```rust
// Layer 1: Logical schema (independent of Encode and Decode)
pub trait KeyOrder<K: ?Sized>: sealed::Sealed {
    const SORTED: bool;
}
pub struct Sorted;   // impl<K: VortexOrderedKey> KeyOrder<K> for Sorted { SORTED = true }
pub struct Unsorted; // impl<K: ?Sized> KeyOrder<K> for Unsorted { SORTED = false }

/// Sealed marker for types whose Rust Ord matches Vortex logical key ordering.
pub trait VortexOrderedKey: sealed::Sealed + Ord {}

pub trait VortexType {
    fn dtype() -> DType;
}

/// Marker for non-nullable types. Intentionally omitted for Option<T> and ().
/// Derived types always emit `type KeyOrder = Unsorted;`.
pub trait NonNullVortexType: VortexType {
    type KeyOrder: KeyOrder<Self>;
}

// Layer 2: Columnar encoding (independent of Decode)
pub trait VortexBuilder: Send {
    type Value: ?Sized;
    type Array: IntoArray;

    fn with_capacity_in(capacity: usize, allocator: &BufferAllocatorRef) -> Self;
    fn append(&mut self, value: &Self::Value) -> VortexResult<()>;
    fn append_defaults(&mut self, n: usize);
    fn reserve(&mut self, additional: usize);
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn finish_typed(&mut self) -> VortexResult<Self::Array>;
    fn finish(&mut self) -> VortexResult<ArrayRef> {
        Ok(self.finish_typed()?.into_array())
    }
}

/// Non-nullable column builders that can finalize with an external Validity mask
/// into a canonical nullable array (used by OptionBuilder).
pub trait NullableVortexBuilder: VortexBuilder {
    fn finish_with_validity(&mut self, validity: Validity) -> VortexResult<Self::Array>;
}

pub trait NonNullVortexEncode: NonNullVortexType {
    type NonNullBuilder: NullableVortexBuilder<Value = Self>;
}

pub trait VortexEncode: VortexType {
    type Builder: VortexBuilder<Value = Self>;
}

// Layer 3: Host-resident canonical decoding (independent of Encode)
pub trait VortexReader: Sized + 'static {
    type Owned;
    type View<'a>: Copy;

    fn from_array(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn view(&self, index: usize) -> VortexResult<Self::View<'_>>;
    fn owned(&self, index: usize) -> VortexResult<Self::Owned>;
}

/// Non-nullable readers that can also unpack an incoming nullable array into
/// an unmasked inner reader plus its materialized outer Mask (used by OptionReader).
pub trait NullableVortexReader: VortexReader {
    fn from_nullable_array(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<(Self, Mask)>;
}

pub trait NonNullVortexDecode: NonNullVortexType + Sized + 'static {
    type NonNullReader: NullableVortexReader<Owned = Self>;
}

pub trait VortexDecode: VortexType + Sized + 'static {
    type Reader: VortexReader<Owned = Self>;
}
```

Unified blanket implementations connect all three layers without coherence overlap because `Option<T>` and `()` do not implement the non-nullable traits:

- VortexType is implemented for `Option<T: NonNullVortexType>` and unit.
- VortexEncode is implemented for non-nullable encodable types, optional values via OptionBuilder, and unit via NullColumnBuilder.
- VortexDecode is implemented for non-nullable decodable types, optional values via OptionReader, and unit via NullColumnReader.
- Convenience functions provide `builder_for`, `to_vortex_array`, `to_vortex_array_in`, and `read_vortex_array`.

Key design invariants:

- **Compile-time nullability enforcement.** Because Option and unit omit NonNullVortexType, nested `Option<Option<T>>`, `Option<()>`, and nullable map keys are rejected at compile time.
- **Canonical nullable construction.** OptionBuilder tracks validity with LazyBitBufferBuilder, pushes column-level placeholders via append_defaults on None (requiring no Default bound on user types), and finalizes through `finish_with_validity`. Each concrete builder places validity where its canonical array expects it: the validity slot for primitive, bool, struct, list, and fixed-size arrays; the type IDs array for unions; the entries list for maps; and both the extension dtype and storage array for extensions.
- **Builder error contract.** Matching ArrayBuilder in vortex-array, if a fallible append returns an error, the builder is in an unspecified state and must be discarded rather than reused or finished.
- **Host residency and UTF-8 soundness on read.** Canonical execution in vortex-array does not transfer device buffers to host, so every reader explicitly moves backing buffer handles to host via `try_to_host_sync()` during reader construction (for BoolArray, using `BoolData::into_parts` and `try_into_host_sync()` rather than `into_bit_buffer()`), avoiding panics on GPU arrays. For VarBinView arrays, readers store owned host view and data buffers rather than borrowing ResolvedViews, bounds-check view offsets, and validate UTF-8 with `std::str::from_utf8` in `view` rather than using unchecked conversion (closing the soundness gap left by safe unvalidated VarBinView constructors).
- **Recursive schema validation and safe masking.** Reader construction validates structural dtype compatibility recursively through child readers (enforcing exact nullability, field names, and union tags while ignoring the producer-hint `keys_sorted` flag on map dtypes so maps written by BTreeMap, HashMap, Arrow, Parquet, and DuckDB interoperate cleanly). Each column and outer validity mask is executed once, and option and union readers always check outer validity or active type tags before reading child columns so masked or inactive placeholder slots are never decoded.
- **Arbitrary list offset widths.** Incoming ListView arrays may use any integer primitive type for offsets and sizes; list readers dispatch across all integer primitive types and reject negative or out-of-bounds offsets.
- **Projection hook.** Non-transparent derived structs expose a static `FIELD_NAMES` slice for scan projection.

### Zero-Copy Views and Generic Types

Container readers expose lightweight `Copy` view handles (ListView, FixedSizeListView, MapView) providing length checks, fallible indexed lookup, and iteration.

Generated views avoid unused-lifetime errors (E0392), private-field destructuring hazards, and spurious `T: Copy` bounds on generics:

- **Unit-only enums and fieldless structs** require `Copy` and use `Self` as their view type, emitting no separate view definition. Structs whose fields are all marked `#[vortex(skip)]` also map to an empty struct dtype and emit a zero-sized `Copy` unit view (without requiring `Self: Copy`).
- **Non-empty structs and data-carrying enums** both generate a hidden generic type parameterized by one type parameter per non-skipped field (`NameViewStruct<...>` or `NameViewEnum<...>`) with derived `Copy` and `Clone`, plus a public lifetime-parameterized type alias (`pub type NameView<'a> = ...`). This supports exhaustive destructuring on named structs (`let RecordView { id, status, digest, payload, tags } = view;`), field access and indexed patterns on tuple structs (`view.0`, `let PairView { 0: a, 1: b } = view;`), and exhaustive matching on enums (`PayloadView::Code(code)`), while compiling cleanly even when no field borrows `'a` and emitting no spurious `T: Copy` bounds on generic parameters.

### Type Mapping, Wrappers, and Attributes

Schema choices carrying type parameters (binary vs byte list, fixed-size binary, decimals, temporal units and time zones, duplicate-preserving maps) are represented as composable wrapper types rather than field-only attributes. Wrappers compose inside Option, Vec, fixed-size arrays, maps, and tuple enum variants without syntactic Option peeling.

| Rust Type | Vortex Logical Type | Canonical Array |
| --- | --- | --- |
| `bool` | Bool | BoolArray |
| `u8..u64`, `i8..i64`, `half::f16`, `f32`, `f64` | Primitive (usize and isize rejected) | PrimitiveArray |
| `()` | Null (always nullable) | NullArray |
| `String`, `BufferString`, `Box<str>`, `&str` (encode only) | Utf8 | VarBinViewArray |
| `ByteBuffer`, `Binary<T>` (default `Vec<u8>`) | Binary | VarBinViewArray |
| `FixedBytes<N>` (`N <= u32::MAX`) | FixedSizeBinary (Preview edition) | FixedSizeBinaryArray |
| `Vec<T>`, `Box<[T]>`, `&[T]` (encode only) | List | ListViewArray |
| `[T; N]` (`N <= u32::MAX`, including `N = 0`) | FixedSizeList | FixedSizeListArray |
| `BTreeMap`, `HashMap`, `hashbrown::HashMap`, `MapEntries` | Map (non-nullable keys) | MapArray |
| Named, tuple (fields `"0"`, `"1"`, ...), and fieldless structs | Struct | StructArray |
| `Decimal<P, S, T>` (`1 <= P <= 76`, `S <= P`, canonical `T`) | Decimal (range-checked) | DecimalArray |
| Feature `uuid`: `uuid::Uuid` | Extension vortex.uuid (Core) | ExtensionArray |
| Feature `temporal`: DateDays, DateMillis, Time*, `Timestamp<Unit, Tz>`, `Duration<Unit>` | Temporal extensions (fallible jiff conversions) | ExtensionArray |

Specific type rules:

- **No slice coherence overlap.** Slices map to List consistently with Vec and NativeDType (`&[u8]` is a list of u8). Binary data uses ByteBuffer or `Binary<T>`.
- **Map ordering and duplicates.** Without requiring specialization, BTreeMap reads `K::KeyOrder::SORTED` from NonNullVortexType. Only types whose Rust Ord is guaranteed to match Vortex logical order implement the sealed VortexOrderedKey marker: integers, bool, String, BufferString, ByteBuffer, `Binary<T>` (which implements Ord directly by comparing `as_ref()` byte slices rather than delegating to `T::Ord`, making `Sorted` sound for any `T: AsRef<[u8]>` without overlap), FixedBytes, Decimal, and temporal wrappers. Derived structs, enums, and arbitrary custom types default to `Unsorted` (`keys_sorted = false`). Decoding duplicate keys into BTreeMap or HashMap keeps the last entry; MapEntries wraps a Vec of key-value pairs for lossless duplicate preservation.
- **Fixed-size bounds.** FixedBytes and `[T; N]` enforce `N <= u32::MAX` via inline `const` assertion, and FixedSizeList builders and readers guard `len.checked_mul(N)` against overflow.
- **Decimal safety.** `Decimal<P, S, T>` enforces `P` in 1..=76 and canonical integer width `T` (excluding isize) via a sealed `CanonicalDecimalRepr<P>` trait, and enforces `S <= P` (allowing negative scales) via an inline `const` assertion. Appends validate bounds with `PrecisionScale::is_valid` before writing and finalize safely through `DecimalArray::try_new_handle_from_trusted_values` without requiring an execution context or `new_unchecked`.
- **Temporal wrappers (`temporal` feature).** `Timestamp<Unit, Tz>` uses sealed `TimeUnitTag` markers (Seconds, Millis, Micros, Nanos) and a `TimeZoneTag` trait (Naive, Utc, or user-defined static IANA or fixed-offset zone strings; invalid user zone strings panic in `dtype()`, matching vortex-temporal). `Duration<Unit>` uses `TimeUnitTag` (Unstable edition). Time wrappers enforce `check_time_of_day`, and conversions to and from jiff types are fallible (`TryFrom` returning VortexResult) so out-of-range storage values or nanosecond overflows return errors instead of panicking.
- **Custom codecs.** For third-party types or custom extensions that callers cannot wrap directly, fields may specify `#[vortex(codec = MyCodec)]`. Codecs mirror the three-layer trait split so `OptionCodec<C>` supports canonical nullable arrays, rejects nested `OptionCodec<OptionCodec<C>>`, and preserves independent VortexType, VortexEncode, and VortexDecode derives:

```rust
pub trait VortexTypeCodec<T: ?Sized> {
    fn dtype() -> DType;
}
pub trait NonNullVortexTypeCodec<T: ?Sized>: VortexTypeCodec<T> {}

pub trait VortexEncodeCodec<T: ?Sized>: VortexTypeCodec<T> {
    type Builder: VortexBuilder<Value = T>;
}
pub trait NonNullVortexEncodeCodec<T: ?Sized>: NonNullVortexTypeCodec<T> {
    type NonNullBuilder: NullableVortexBuilder<Value = T>;
}

pub trait VortexDecodeCodec<T: Sized + 'static>: VortexTypeCodec<T> {
    type Reader: VortexReader<Owned = T>;
}
pub trait NonNullVortexDecodeCodec<T: Sized + 'static>: NonNullVortexTypeCodec<T> {
    type NonNullReader: NullableVortexReader<Owned = T>;
}

// Attributes:
// Container: #[vortex(rename_all = "...", transparent, repr = "...", crate = "...")]
// Field:     #[vortex(rename = "...", skip, codec = MyCodec)]
// Variant:   #[vortex(rename = "...", tag = 5)]
```

- `rename_all` supports `lowercase`, `UPPERCASE`, `snake_case`, `SCREAMING_SNAKE_CASE`, `camelCase`, `PascalCase`, and `kebab-case`.
- `#[vortex(transparent)]` applies only to structs with exactly one non-skipped field whose type is non-nullable (rejecting `Option<T>` and `()` at compile time). It adopts that field's dtype and view directly (omitting `FIELD_NAMES`) and wraps the inner builder and reader in thin adapters for `Self`.
- `#[vortex(skip)]` omits a field from the schema and view, reconstructing it with Default in `owned()` (requiring Default only when deriving VortexDecode).

### Rust Enums

Zero-variant (uninhabited) enums are rejected at compile time (matching UnionVariants and non-nullable vortex.enum).

1. **Unit-only enums** require an explicit `#[vortex(repr = "utf8" | "u8" | "u16" | "u32" | "enum" | "union")]` attribute. Requiring an explicit choice prevents unexpected edition failures while vortex.enum is in the Unstable edition and prevents a future default change from silently altering wire schemas. Integer representations require a matching Rust `#[repr(...)]`, encode discriminant values, and return an error on unknown discriminants during decode. The `"enum"` representation requires the `enum` Cargo feature. The `"union"` representation supports explicit tags via `#[vortex(tag = u8)]` or `#[repr(u8)]`.
2. **Data-carrying enums** map to Union (1 to 256 variants, distinct variant names preserved). Type IDs start at 0 and auto-increment (`prev + 1`) after any explicit `#[vortex(tag = u8)]` attribute (matching Rust discriminant numbering; duplicates or overflow past 255 are compile errors). Alternatively, `#[repr(u8)]` with integer literal discriminants may be used, and mixing `#[repr(u8)]` with `#[vortex(tag = ...)]` is a compile error. Unit variants map to Null, single-field tuple variants unwrap directly to their inner type, and named variants (including single-field named variants) as well as multi-field tuple variants map to an inline struct. Outer optional enums work natively through UnionArray's nullable type-ID array.

### Alignment with Existing RFCs

| RFC | Status | Relationship to vortex-derive |
| --- | --- | --- |
| 0015 / 0058 (Variant and VariantGet) | Accepted | Supports variant columns via a wrapper or custom codec traits, preserving outer null vs variant-null semantics. |
| 0024 (Fixed-Shape Tensor) | Accepted | Tensor and vector extensions integrate via custom codec traits or optional feature impls without touching core traits. |
| 0027 (Patched Array) | Accepted | Readers execute through Executable, remaining transparent to physical encodings such as patched arrays. |
| 0005 (Extension Types) | Proposed | Extension types compose over ExtensionArray via optional feature impls and custom codec traits. |
| 0019 (Array Execution) | Proposed | Readers require an ExecutionCtx and execute arrays through the scheduler rather than assuming flat buffers. |
| 0029 / 0055 (Type System) | Proposed | Maps Rust types to logical DType equivalence classes rather than a single physical layout. |
| 0034 (Scan API) | Proposed | Exposes FIELD_NAMES for scan projection; typed scan wrappers can layer on once RFC 0034 settles. |
| 0054 (Push-based File Writer) | Proposed | Reusable finish_typed builders pair directly with push-based chunk writing. |
| 0056 (Scalar Values) | Proposed | Avoids recursive scalar rows and scalar-based builders entirely, aligning with scalar row deprecation. |
| TBD (DTypes, Extensions, and Execution Layouts) | Proposed | Generated code constructs field dtypes via trait calls, insulating macro output if Utf8, Decimal, FixedSizeList, or Map become extensions. |
| 0062 (Column and File Metadata) | Proposed | Keeps DType structural; a future metadata attribute can target the separate per-column metadata carrier. |
| 0065 (Allocator-aware Buffers) | Proposed | Threads BufferAllocatorRef through all builders via with_capacity_in. |

### Workspace and Lint Conventions

Both crates follow repository standards (edition 2024, MSRV 1.95, workspace lints, SPDX headers, and path-only workspace dev-dependencies). Generated public items emit doc comments for missing_docs and propagate errors with VortexResult rather than unwrap or panic. Inside vortex-derive, the standard-library HashMap implementation carries an expected disallowed-type annotation to satisfy clippy.toml while supporting external callers. Generated code avoids triggering cognitive_complexity, unused_lifetimes, and redundant_lifetimes. Round-trip tests use Hegel property tests and array equality assertions across canonical, compressed, chunked (for types supporting chunked canonicalization), and filtered arrays.

## Compatibility

This proposal is purely additive and makes no changes to existing file formats, wire formats, or public APIs.

Two existing Vortex boundaries apply:

- **Editions:** Writing Vortex files containing FixedSizeBinary (Preview edition), vortex.enum (Unstable edition), or vortex.duration (Unstable edition) requires enabling those editions on the session.
- **Union file I/O:** Single-array union encoding, decoding, filtering, and slicing work against today's UnionArray. However, vortex.union is not yet in any built-in edition (core, preview, or unstable), so all file writes containing Union columns are currently rejected under built-in editions. Full file round-tripping for data-carrying enums depends on upstream union edition membership, UnionBuilder, and chunked union canonicalization.

## Drawbacks

- Hosting runtime traits in vortex-derive means built-in extension implementations live behind optional Cargo features in vortex-derive (pulling in their extension crates when enabled) rather than inside each extension crate.
- Defaulting macro paths to `::vortex::derive` optimizes for single-dependency vortex users, but direct vortex-derive consumers (including workspace crates such as vortex-table and vortex-derive's own tests) must specify `#[vortex(crate = "vortex_derive")]`.
- Constructing ListViewArray and VarBinViewArray (with external validity attached) without an execution context relies on unchecked constructors with locally verified invariants encapsulated inside vortex-derive, never emitted into user macro output.
- Requiring an explicit repr attribute on unit-only enums and wrapper types for Binary, FixedBytes, Decimal, and temporal units adds minor verbosity compared to implicit heuristics.
- Borrowed write-only structs (`struct Row<'a>`) bind a single lifetime `'a` on their generated builder, so rows borrowed from loop-local buffers cannot be streamed into one long-lived builder instance.
- Validating UTF-8 in Utf8 readers until vortex-array seals its unvalidated safe VarBinView constructors adds a small read-time check per accessed string.

## Alternatives

- **Place runtime traits inside vortex-array (or evolve NativeDType).** Lets extension crates implement traits directly, but expands vortex-array's public surface, risks breaking NativeDType callers, and adds compile time for crates that do not use derive macros. Traits can be promoted into vortex-array later if adoption warrants it.
- **Field attributes instead of wrapper types.** Avoids wrapping field values in Rust, but cannot compose cleanly with Option, Vec, fixed-size arrays, maps, or type aliases without fragile syntactic Option peeling in the proc macro.
- **Build and read through Scalar and append_scalar.** Less generated code, but allocates recursive scalar trees per row, violates STYLE.md hot-loop guidance, and conflicts with RFC 0056.
- **Provide a serde row serializer and deserializer.** Avoids custom derives, but loses static Vortex schema fidelity (nullability, fixed-size lists, decimals, union tags, zero-copy views) and incurs dynamic dispatch per field per row.

## Prior Art

- [narrow](https://github.com/mbrobbel/narrow) (by Matthijs Brobbel, targeting Arrow arrays): an independent Rust library demonstrating both the trade-offs of v0.16's coherence workaround and Default bounds and the unreleased main rewrite's cleaner non-nullable layout separation and Copy views (narrow-derive on main is currently empty and Struct, Union, and String layouts are not yet implemented). Because narrow binds each Rust type to one fixed Arrow buffer layout, Vortex requires an execution-aware logical-type design instead.
- [serde_arrow](https://github.com/chmp/serde_arrow): bridges Rust structs to Arrow via serde, trading static schema precision and zero-copy views for serde ecosystem reuse.
- vortex-array-macros: published sibling proc-macro crate in this repository, establishing the workspace pattern for zero-extra-dependency syn, quote, and proc-macro2 macros and expansion unit tests.

## Unresolved Questions

- Should vortex-derive expose a small convenience adapter for vortex-file push writers behind a files feature, or keep file and scan adapters outside vortex-derive?
- Should the derive feature on the top-level vortex crate remain opt-in or join default features?
- Should generated macro paths default to `::vortex::derive` (favoring external single-dependency users) or `::vortex_derive` (favoring direct crate consumers)?
- Should vortex-array seal UTF-8 validation on VarBinViewBuilder::append_value and VarBinViewArray::try_new_handle in a separate PR so vortex-derive can eventually read UTF-8 views without re-validating?

## Future Possibilities

- Typed scan projection and filter expression helpers once RFC 0034 (Scan API) stabilizes.
- Chunked typed push-writer wrapper over RFC 0054's push-based file writer.
- Per-column metadata attributes targeting RFC 0062's metadata carrier.
- Optional feature support for vortex-json, vortex-tensor, vortex-spatial, and external decimal crates.
- Replacing manual ManifestEntry serialization in vortex-table/src/manifest.rs with `#[derive(Vortex)]`.
