# gl-compute

`gl-compute` is a Rust library for compiling and dispatching OpenGL compute
shaders. It builds on [`glow`](https://crates.io/crates/glow) and works with a
current OpenGL context supplied by your application; it does not create a
window or event loop.

[API reference](https://docs.rs/gl-compute) · [Repository README](../README.md)

## What it includes

- Typed shader-storage buffers, CPU uploads/readback, range binding, copies,
  mapping, and asynchronous readback.
- GLSL compute kernels, reflected uniform metadata, and 1D/2D/3D dispatch.
- 2D and 3D storage images, atomic-counter buffers, and reusable ping-pong
  buffers.
- Explicit memory barriers and device capability queries.

## Examples

Run these commands from the repository root. Each example creates a hidden
window and an OpenGL context using `winit` and `glutin`.

| Example | Demonstrates | Correctness check | Command |
| --- | --- | --- | --- |
| [Matrix multiplication](../gl-compute/examples/matrix_multiplication.rs) | 64x64 GPU matrix multiplication | Compares every output against a CPU result; maximum difference must be below `1e-4`. | `cargo run --example matrix` |
| [Ping-pong diffusion](../gl-compute/examples/ping_pong.rs) | 20 iterations of a 1D diffusion simulation over 1,024 elements, alternating two GPU buffers | Compares every final value with a CPU simulation (maximum absolute difference below `1e-4`). | `cargo run --example ping_pong` |
| [Reduction](../gl-compute/examples/reduction.rs) | Reduces 16,384 inputs to per-workgroup sums | Adds the GPU partial sums on the CPU and compares with a CPU sum; difference must be below `1e-2`. | `cargo run --example reduction` |
| [2D grid](../gl-compute/examples/grid_2d.rs) | 2D dispatch across a 300x200 grid | Compares every output against a CPU result; maximum difference must be below `1e-4`. | `cargo run --example grid_2d` |
| [SAXPY](../gl-compute/examples/saxpy.rs) | `y = alpha * x + y` over 10,000 elements | Compares GPU output with a CPU result; maximum difference must be below `1e-4`. | `cargo run --example saxpy` |

These are small correctness and API demonstrations, not performance
benchmarks. In particular, the reduction example performs one GPU pass and
finishes the final sum on the CPU.

## Context setup with winit, glutin, and glow

The application owns context creation and lifetime. A typical setup is:

1. Use `winit` for the event loop and window, and `glutin` /
   `glutin-winit` to choose a configuration and create the GL context and
   surface.
2. Make the context current on the thread that will use the device.
3. Keep the window, display, surface, and current context alive for as long
   as the device or any resource created from it is alive.
4. Create the device from the active context's function loader:

```rust,ignore
use gl_compute::ComputeDevice;
use std::ffi::CString;

// `display` is the glutin display for the context that is current on this thread.
let device = unsafe {
    ComputeDevice::from_loader_function(|symbol| {
        let symbol = CString::new(symbol).expect("invalid GL symbol name");
        display.get_proc_address(&symbol).cast()
    })?
};
```

If the application already owns a `glow::Context`, it can instead pass that
context to `ComputeDevice::from_context`. Both constructors are unsafe because
the caller must guarantee that the matching context is current for every
device/resource operation and drop. The complete setup used by the examples is
in [`grid_2d.rs`](../gl-compute/examples/grid_2d.rs) and
[`matrix_multiplication.rs`](../gl-compute/examples/matrix_multiplication.rs).
`glutin`, `glutin-winit`, and `winit` are example/test dependencies, not runtime
dependencies of the library.

## Rendering interop and synchronization

Compute and rendering can run on the same OpenGL context. Dispatches issue a
default barrier for shader-storage buffers, buffer updates, atomic counters,
shader images, texture fetches, and indirect commands, so chained library
dispatches can consume earlier results without manually inserting a barrier.
For a custom access pattern, `DispatchBuilder::barrier` selects the barrier
bits, and `ComputeDevice::memory_barrier` issues a barrier for GL work managed
outside a dispatch. Use the barrier bit that matches the next consumer, such as
`Barrier::TEXTURE_FETCH` before sampling a texture written by shader image
access.

The current public API does **not** expose the GL names of its buffers or
storage images, nor does it import externally created GL resources. As a
result, it does not yet provide direct zero-copy binding of a `gl-compute`
resource as a render target, vertex buffer, or sampled texture. Exchange data
through the provided upload/readback APIs, or use application-owned GL
resources for rendering. `read_vec()` and image `download()` are synchronous
CPU readbacks; buffer `read_async()` can queue a snapshot and be polled or
waited on later.

`ComputeDevice::finish()` blocks until all previously issued GL commands
complete. It is useful when an application needs an explicit whole-context
completion point, but is generally unnecessary just to read a buffer: the
buffer read methods synchronize the relevant buffer access. Avoid frequent
readbacks in a compute/render loop because they stall CPU/GPU overlap.

## OpenGL and GLES support

| Context | Minimum version | Status and notes |
| --- | --- | --- |
| Desktop OpenGL | 4.3 | Supported. |
| OpenGL ES | 3.1 | Supported. Use ES-compatible shader source; `create_kernel_portable` prepends `#version 310 es` on GLES and `#version 430 core` on desktop GL. |
| macOS OpenGL | — | Not supported: the system OpenGL implementation is limited to 4.1, below the required compute version. |
| WebAssembly | — | Not a supported target. |

The GLES test suite exercises portable compute dispatch, mapped and
synchronous/asynchronous buffer readback, and storage-image upload/download and
copy. The 2D image copy implementation is portable to GLES 3.1 but currently
passes through CPU readback rather than doing a GPU-only copy. Desktop examples
that embed `#version 430 core` shader strings are not automatically GLES
portable; use GLES-compatible GLSL or omit the version line and use
`create_kernel_portable`.

## Known limitations

- The application must create and manage a supported native GL context; this
  crate does not manage windows, event loops, or context recreation.
- `Buffer` and `StorageImage` own their GL resources. Raw GL handles are not
  exposed for direct interoperation with an application's renderer.
- Storage-image `copy_from` uses a CPU readback/transfer path. Synchronous
  readbacks and frequent CPU mapping can stall the GPU.
- A lost GL context makes resources created from it stale. Create a new device
  and recreate those resources; old resources cannot be reused.
- Debug output and object labels depend on debug support from the active
  context and may return an unsupported-feature error.
- Compute support is required: desktop GL 4.3+ or GLES 3.1+. macOS's system GL
  does not meet that requirement.

## Thread and context model

`ComputeDevice` and every resource created from it are confined to the thread
where the context is current; they are neither `Send` nor `Sync`. Keep that
same context current during every library operation and while dropping devices,
buffers, images, kernels, and readbacks. Do not move these values to another
thread or drop them after unbinding/destroying their context. If the context is
lost, fallible operations report `ComputeError::ContextLost`; create a new
context and device, then recreate the resources.
