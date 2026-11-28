TOOLCHAIN := "stable"
export RUST_BACKTRACE := "0"

# Display the available recipes
help:
    @just --list --unsorted

# Build (cargo check) with all / default / no default features
build:
    cargo +{{TOOLCHAIN}} check --quiet
    cargo +{{TOOLCHAIN}} check --quiet --all-features
    cargo +{{TOOLCHAIN}} check --quiet --no-default-features

# Test with all features
test *args:
    cargo +{{TOOLCHAIN}} test --quiet --all-features {{args}}
    cargo +{{TOOLCHAIN}} test --quiet --all-features --examples {{args}}

# Run ignored tests
test_ignored:
    cargo +{{TOOLCHAIN}} test --quiet --all-features -- --ignored

# Format with rustfmt
fmt:
    cargo +nightly fmt --quiet --all

# Lint with clippy
clippy:
    cargo +{{TOOLCHAIN}} clippy --quiet --all-features --all-targets -- -D warnings -A clippy::pedantic

# Generate documentation
doc:
    RUSTDOCFLAGS="-D warnings --cfg docsrs" cargo +nightly doc -Z unstable-options -Z rustdoc-scrape-examples --quiet --all-features --no-deps

# Build/test/clippy/doc/check formatting - recommended before a PR
check: build test clippy doc
    cargo +nightly fmt --quiet --all -- --check

# Build (WASM): Send/Sync are relaxed on wasm32-unknown-unknown and required on wasm32-wasip1-threads
build_wasm:
    cargo check -p zarrs --target wasm32-unknown-unknown --no-default-features --features "ndarray crc32c gzip transpose async"
    cargo check -p zarrs_storage --target wasm32-unknown-unknown --features async --test not_send_store
    cargo check -p zarrs --target wasm32-wasip1-threads --no-default-features --features "ndarray crc32c gzip transpose async"

# Build/clippy (WASM)
check_wasm: build_wasm
    cargo clippy -p zarrs --target wasm32-unknown-unknown --no-default-features --features "ndarray crc32c gzip transpose async" -- -A clippy::arc_with_non_send_sync
    cargo clippy -p zarrs_storage --target wasm32-unknown-unknown --features async --test not_send_store -- -D warnings -A clippy::pedantic
    cargo clippy -p zarrs --target wasm32-wasip1-threads --no-default-features --features "ndarray crc32c gzip transpose async"
    # Run the !Send store test natively by forcing the relaxed bounds
    cargo +{{TOOLCHAIN}} test --quiet -p zarrs_storage --features async,maybe_send_sync/not_send --test not_send_store

# Run clippy with extra lints
_clippy_extra:
    cargo +{{TOOLCHAIN}} clippy --quiet --all-features -- -D warnings -W clippy::nursery -A clippy::significant-drop-tightening -A clippy::significant-drop-in-scrutinee

_miri:
    MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-ignore-leaks -Zmiri-tree-borrows" cargo +{{TOOLCHAIN}} miri test -p zarrs --all-features

_coverage_install:
    cargo install cargo-llvm-cov --locked

_coverage_report:
    cargo +{{TOOLCHAIN}} llvm-cov --all-features --doctests --html

_coverage_file:
    cargo +{{TOOLCHAIN}} llvm-cov --all-features --doctests --lcov --output-path lcov.info

# Test data compatibility with the latest zarrs release (as in CI)
regression *args:
    cargo +{{TOOLCHAIN}} run -p zarrs_regression_testing -- {{args}}

# Determine how far back data compatibility extends across all tested zarrs releases
regression_all *args: (regression "--all" args)

# Write the results of data compatibility testing as JSON (pass --all to include all releases), e.g. for a report by zarr_compatibility (https://github.com/zarrs/zarr_compatibility)
regression_json *args:
    -cargo +{{TOOLCHAIN}} run -p zarrs_regression_testing -- --json target/zarrs_regression_testing/results.json {{args}}

# Remove regression testing helpers and work directories
regression_clean:
    rm -rf target/zarrs_regression_testing
