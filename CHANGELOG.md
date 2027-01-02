# Changelog

All notable changes to this project are documented in this file.

## 1.0.1 - 2027-01-02

### Added

- Added `Buffer::raw` for access to an owned OpenGL buffer handle.
- Added front/back ranged writes and clear operations to `PingPong`.

### Changed

- Added a Rust 1.86 minimum supported Rust version and MSRV CI coverage.
- Added release-build, Clippy, rustdoc, formatting, and semver checks to CI.
- Expanded the documentation landing page and example correctness guidance.
- Updated example output and documentation for CPU-reference validation.

### Fixed

- Fixed the ping-pong diffusion example to validate GPU results against a clamped CPU reference.

## 1.0.0 - 2026-12-22

### Added

- Added owned, pollable asynchronous buffer readbacks.
- Added `try_wait`, `wait`, and `flush` operations for GPU readback synchronization.
- Added ranged asynchronous readback support.
- Added `ComputeDevice::from_context` for existing `glow::Context` values.

### Changed

- Moved windowing and context-creation dependencies to development-only dependencies.
- Made debug callback and object-label operations return descriptive errors instead of silent status results.
- Documented context-thread confinement and resource lifetime, report context loss explicitly, and made synchronization calls fallible.

## 0.3.0 - 2026-12-17

### Added

- Added atomic counter buffer allocation, binding, read, write, and reset support.
- Added 2D and 3D storage image allocations and image-unit bindings.
- Added image format and access enums.
- Added atomic and image support to compute dispatches.

## 0.2.0 - 2026-12-09

### Changed

- Refactored uniform setting into typed uniform handles.
- Added uniform caching and improved buffer binding behavior.
- Added OpenGL error draining to reduce stale error state.
- Improved dispatch and kernel documentation.

### Fixed

- Fixed `try_bind_buffer` buffer binding behavior.

## 0.1.1 - 2026-12-05

### Added

- Added OpenGL ES support.
- Added kernel creation from shader files.
- Added support for 2D and 3D dispatches, uniform locations, local workgroup sizes, and barriers.
- Added allocation and binding error reporting.
- Added more examples, including ping-pong.
- Added synchronization and mapped-buffer documentation.

### Changed

- Updated examples and README documentation.
- Applied Rust formatting and lint cleanup.

### Fixed

- Fixed deprecated raw-window-handle usage.

## 0.1.0 - 2026-12-04

### Added

- Initial release of `gl-compute`, a lightweight OpenGL compute shader library built on `glow`.
- Added compute device detection and capability queries.
- Added typed shader storage buffers.
- Added compute kernel compilation and dispatch.
- Added buffer binding, uniforms, workgroup dispatch, and readback support.
- Added tests and examples.
- Added README and MIT license.
