# gl-compute

A lightweight OpenGL compute shader library for Rust, built on [`glow`](https://crates.io/crates/glow).

[Documentation landing page](docs/index.md) · [API reference](https://docs.rs/gl-compute) · [Examples](gl-compute/examples/)

## Features

- **Compute device**: checks the context version and queries compute limits.
- **Buffers**: typed shader storage buffers, created from a slice or uninitialized, with readback, range binding, GPU copies, and clear/reset operations.
- **Kernels**: compile GLSL compute shaders, cache reflected uniform and uniform-block metadata, and include source context in compiler diagnostics.
- **Dispatch**: builder for binding storage/uniform buffers, setting scalar/vector and array uniforms, and running workgroups directly or through indirect commands.
- **Shader source**: register named includes and compile-time definitions to share source and specialize kernels portably.
- **Storage images**: 2D/3D texture allocations, image-unit bindings, upload/download, copies, and clear/reset operations.
- **Atomic counters**: typed atomic counter buffer allocations and bindings.

## Requirements

- OpenGL 4.3+ or OpenGL ES 3.1+. macOS stops at OpenGL 4.1, so it is not supported.
- A native (non-WebAssembly) target.
- An OpenGL context that you create (for example with `glutin`) and keep current on the thread using the library. It must outlive the device and everything created from it.

## Context and thread lifetime

`ComputeDevice` and all resources created from it are confined to the thread
where the context is made current; they are neither `Send` nor `Sync`. Keep
that context current for every library operation and while dropping resources,
including buffers, images, kernels, and readbacks. No library operation,
including resource destruction, is supported while the context is not current.
If OpenGL reports `GL_CONTEXT_LOST`, fallible operations return
`ComputeError::ContextLost`; resources belonging to that context are then stale
and must not be used. Create a new context and device and recreate those resources.

## Installation

```toml
[dependencies]
gl-compute = "1"
```

## Usage

`get_proc_address` below stands for the function loader of your windowing or EGL library.

```rust,ignore
use gl_compute::{BufferUsage, ComputeDevice};

const DOUBLE: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Data { float data[]; };
uniform uint len;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < len) data[i] *= 2.0;
}
"#;

// SAFETY: the context is current on this thread and the loader belongs to it.
let device = unsafe {
    ComputeDevice::from_loader_function(|name| get_proc_address(name))
}?;

let buf = device.buffer_from_slice(&[1.0f32, 2.0, 3.0, 4.0], BufferUsage::ReadWrite)?;
let kernel = device.create_kernel_from_glsl(DOUBLE)?;

kernel
    .dispatch()
    .bind_buffer(0, &buf)
    .set_uniform("len", 4u32)
    .run_1d(4)?; // element count, not workgroup count

device.finish()?;
assert_eq!(buf.read_vec()?, [2.0, 4.0, 6.0, 8.0]);
```

Uniform arrays, `std140` uniform blocks, and compile-time shader definitions can
be used together. Buffer element types should match the GLSL block layout.
For example, `vec4` uses a 16-byte Rust element:

```rust,ignore
use gl_compute::{BufferUsage, ShaderSource};

let source = ShaderSource::new(r#"
#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Output { float values[]; };
uniform float weights[3];
layout(std140, binding = 1) uniform Params { vec4 scale; };
#include "math.glsl"
void main() {
    uint i = gl_GlobalInvocationID.x;
    values[i] = multiply(weights[i], scale.x);
}
"#)
.with_name("weighted.comp")
.define("FACTOR", "2.0")
.include("math.glsl", "float multiply(float x, float y) { return x * y * FACTOR; }");

let kernel = device.create_kernel_from_source(&source)?;
let output = device.buffer_from_slice(&[0.0_f32; 3], BufferUsage::ReadWrite)?;
let params = device.buffer_from_slice(&[[1.5_f32, 0.0, 0.0, 0.0]], BufferUsage::ReadOnly)?;
kernel
    .dispatch()
    .bind_buffer(0, &output)
    .bind_uniform_block("Params", &params)
    .set_uniform_array("weights", &[1.0_f32, 2.0, 3.0])
    .run_1d(3)?;
```

`ShaderSource::define` inserts GLSL `#define`s after `#version`; these are
compile-time specializations rather than GL 4.6/SPIR-V specialization constants.
Includes are supplied by name using `ShaderSource::include`. The linked
`kernel.metadata()` exposes cached uniform types, array lengths, uniform-block
bindings/sizes, and workgroup size. `bind_uniform_block_range` can bind a
validated byte range when a larger buffer contains multiple structures.

For pollable readback, queue an owned snapshot and explicitly flush it before
polling. `try_wait` returns `None` while the GPU transfer is pending; `wait`
flushes and blocks until the data is available.

```rust,ignore
let mut readback = buf.read_async()?;
readback.flush()?;
if let Some(values) = readback.try_wait()? {
    println!("{values:?}");
} else {
    let values = readback.wait()?;
    println!("{values:?}");
}
```

`read_range_async(offset, len)` queues only the requested elements. The
readback owns a GPU-side snapshot, so the source buffer can be reused while
the transfer is pending.

Buffers can be copied without a CPU round trip, cleared, or reset to zero.
`copy_from` offsets and lengths are in elements. `bind_buffer_range` uses
element offsets and lengths too, and validates both the storage-buffer offset
alignment and the maximum block size. For indirect dispatch, store the
three workgroup counts in a buffer:

```rust,ignore
let command = device.buffer_from_slice(&[[4u32, 1, 1]], BufferUsage::ReadOnly)?;
kernel.dispatch().run_indirect(&command, 0)?;
```

If a compute shader writes the indirect command, issue
`device.memory_barrier(Barrier::COMMAND)` before calling `run_indirect`.

Storage images support full-image `upload` and `download` as tightly packed,
native-endian pixel bytes. `ImageFormat` determines each pixel's layout;
`clear` accepts one pixel's bytes and `reset` clears to zero. Image copies
validate matching formats and dimensions and are portable to GLES 3.1, though
they currently pass through CPU readback.

## Examples

Complete programs, including context setup, are in `examples/`:

| Example | Demonstrates | CPU reference validation | Run |
| --- | --- | --- | --- |
| `saxpy` | SAXPY (`y = alpha * x + y`) over 10,000 elements | Compares GPU output with the CPU result (maximum difference below `1e-4`) | `cargo run --example saxpy` |
| `grid_2d` | A 2D dispatch over a 300x200 grid | Compares GPU output with the CPU result (maximum difference below `1e-4`) | `cargo run --example grid_2d` |
| `matrix` | 64x64 matrix multiplication | Compares GPU output with the CPU result (maximum difference below `1e-4`) | `cargo run --example matrix` |
| `reduction` | Parallel sum reduction over 16,384 elements | Sums the GPU workgroup partials on the CPU and compares with the CPU sum (difference below `1e-2`) | `cargo run --example reduction` |
| `ping_pong` | A 1D diffusion simulation using two alternating buffers | Compares the final GPU values with a CPU simulation (maximum absolute difference below `1e-4`) | `cargo run --example ping_pong` |

## Roadmap

- Procedural macros for simpler pipeline bindings.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
