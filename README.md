# gl-compute

A lightweight OpenGL compute shader library for Rust, built on [`glow`](https://crates.io/crates/glow).

## Features

- **Compute device**: checks the context version and queries compute limits.
- **Buffers**: typed shader storage buffers, created from a slice or uninitialized, with synchronous and asynchronous readback.
- **Kernels**: compile complete GLSL compute shaders, with the workgroup size read from the linked program.
- **Dispatch**: builder for binding buffers, setting uniforms and running workgroups.
- **Storage images**: 2D/3D texture allocations and image-unit bindings.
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