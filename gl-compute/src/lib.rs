//! A lightweight, thread-confined OpenGL compute shader library built on [`glow`].
//!
//! Start with [`ComputeDevice`], create [`Buffer`] or [`StorageImage`] resources,
//! compile a [`Kernel`], and configure dispatches through [`Kernel::dispatch`].
//! The active OpenGL context must remain current on the creating thread for every
//! operation and for the lifetime of the returned resources.
//!
//! # Quick example
//! ```no_run
//! use gl_compute::{BufferUsage, ComputeDevice};
//! # fn get_proc_address(_name: &str) -> *const std::ffi::c_void { std::ptr::null() }
//!
//! // SAFETY: the context is current on this thread and the loader belongs to it.
//! let device = unsafe {
//!     ComputeDevice::from_loader_function(get_proc_address)
//! }.unwrap();
//! let buffer = device.buffer_from_slice(&[1.0_f32, 2.0, 3.0], BufferUsage::ReadWrite).unwrap();
//! let kernel = device.create_kernel_portable(r#"
//! layout(local_size_x = 64) in;
//! layout(std430, binding = 0) buffer Data { float values[]; };
//! uniform uint len;
//! void main() {
//!     uint i = gl_GlobalInvocationID.x;
//!     if (i < len) values[i] *= 2.0;
//! }
//! "#).unwrap();
//! kernel.dispatch()
//!     .bind_buffer(0, &buffer)
//!     .set_uniform("len", 3u32)
//!     .run_1d(3)
//!     .unwrap();
//! ```
//!
//! ## Thread and context lifetime
//!
//! Devices and resources are neither [`Send`] nor [`Sync`]. Keep the context
//! current while using or dropping resources. If the context is lost, fallible
//! operations return [`ComputeError::ContextLost`] and existing resources become stale.
//!
//! ```compile_fail
//! use gl_compute::ComputeDevice;
//!
//! fn require_send<T: Send>() {}
//! require_send::<ComputeDevice>();
//! ```

mod atomic;
mod buffer;
mod device;
mod error;
mod image;
mod kernel;
mod mapped;
mod ping_pong;
mod readback;
mod shader_source;

pub use atomic::AtomicCounterBuffer;
pub use buffer::{Buffer, BufferUsage, GpuPod};
pub use device::{ComputeDevice, DeviceCaps};
pub use error::{ComputeError, Result};
pub use image::{ImageAccess, ImageFormat, StorageImage};
pub use kernel::{
    Barrier, DispatchBuilder, Kernel, KernelMetadata, Uniform, UniformArrayValue,
    UniformBlockMetadata, UniformMetadata, UniformValue,
};
pub use mapped::{MappedRead, MappedReadWrite, MappedWrite};
pub use ping_pong::PingPong;
pub use readback::Readback;
pub use shader_source::ShaderSource;
