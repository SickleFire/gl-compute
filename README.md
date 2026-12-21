# gl-compute

A lightweight OpenGL compute shader library for Rust, built on [`glow`](https://crates.io/crates/glow).

## Features

- **Compute device**: checks the context version and queries compute limits.
- **Buffers**: typed shader storage buffers, created from a slice or uninitialized, with readback, range binding, GPU copies, and clear/reset operations.
- **Kernels**: compile complete GLSL compute shaders, with the workgroup size read from the linked program.
- **Dispatch**: builder for binding buffers, setting uniforms, and running workgroups directly or through indirect commands.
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
gl-compute = { path = "gl-compute" }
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
    .set_uniform("len", 4u32)?
    .run_1d(4)?; // element count

device.finish()?;
assert_eq!(buf.read_vec()?, [2.0, 4.0, 6.0, 8.0]);
```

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

```bash
cargo run --example saxpy    # y = alpha * x + y over 10,000 elements
cargo run --example grid_2d  # 2D dispatch over a 300x200 grid
```

Both compare the GPU output against a CPU reference.

## Roadmap

- Procedural macros for simpler kernel compilation and pipeline bindings.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).