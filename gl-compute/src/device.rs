use glow::HasContext;

use crate::buffer::{Buffer, BufferUsage, GpuPod};
use crate::error::Result;
use crate::kernel::Kernel;
use crate::Barrier;
use crate::AtomicCounterBuffer;
use crate::ComputeError;

use std::rc::Rc;
use std::path::Path;

#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCaps {
    pub max_work_group_size: [u32; 3],
    pub max_work_group_count: [u32; 3],
    pub max_work_group_invocations: u32,
    pub max_shader_storage_buffer_bindings: u32,
    pub max_image_units: u32,
    pub max_atomic_counter_buffer_bindings: u32,
}

#[derive(Clone)]
pub struct ComputeDevice {
    pub(crate) gl: Rc<glow::Context>,
    pub(crate) caps: DeviceCaps,
    pub(crate) embedded: bool,
}

impl ComputeDevice {
    /// Creates a device from an existing `glow::Context` and queries its limits.
    ///
    /// # Safety
    /// The context must be current on this thread and remain current while this
    /// device or any resource created from it is used.
    pub unsafe fn from_context(context: glow::Context) -> Result<Self> {
        Self::new(context)
    }

    /// Creates a `ComputeDevice` from an active `glow::Context` and queries limits.
    fn new(gl: glow::Context) -> Result<Self> {
        let ver = gl.version();
        let supported = if ver.is_embedded {
            ver.major > 3 || (ver.major == 3 && ver.minor >= 1)
        } else {
            ver.major > 4 || (ver.major == 4 && ver.minor >= 3)
        };

        let embedded = ver.is_embedded;

        if !supported {
            let kind = if ver.is_embedded {
                "OpenGL ES"
            } else {
                "OpenGL"
            };
            return Err(crate::ComputeError::UnsupportedContext {
                found: format!("{kind} {}.{}", ver.major, ver.minor),
            });
        }

        let caps = unsafe {
            let max_work_group_size = [
                gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_SIZE, 0) as u32,
                gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_SIZE, 1) as u32,
                gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_SIZE, 2) as u32,
            ];
            let max_work_group_count = [
                gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_COUNT, 0) as u32,
                gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_COUNT, 1) as u32,
                gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_COUNT, 2) as u32,
            ];
            let max_work_group_invocations =
                gl.get_parameter_i32(glow::MAX_COMPUTE_WORK_GROUP_INVOCATIONS) as u32;
            let max_shader_storage_buffer_bindings =
                gl.get_parameter_i32(glow::MAX_SHADER_STORAGE_BUFFER_BINDINGS) as u32;
            let max_image_units = gl.get_parameter_i32(glow::MAX_IMAGE_UNITS) as u32;
            let max_atomic_counter_buffer_bindings =
                gl.get_parameter_i32(glow::MAX_ATOMIC_COUNTER_BUFFER_BINDINGS) as u32;

            DeviceCaps {
                max_work_group_size,
                max_work_group_count,
                max_work_group_invocations,
                max_shader_storage_buffer_bindings,
                max_image_units,
                max_atomic_counter_buffer_bindings,
            }
        };

        Ok(Self {
            gl: Rc::new(gl),
            caps,
            embedded,
        })
    }

    /// Creates a device from a GL function loader.
    ///
    /// # Safety
    /// The GL context must be current on this thread, and `loader`
    /// must return valid function pointers for it.
    pub unsafe fn from_loader_function<F>(mut loader: F) -> Result<Self>
    where
        F: FnMut(&str) -> *const std::ffi::c_void,
    {
        gl::load_with(|name| loader(name) as *const _);
        let context = unsafe { glow::Context::from_loader_function(|name| loader(name)) };
        Self::new(context)
    }

    /// Sends GL debug messages to `callback`.
    ///
    /// Returns an error if debug output is unsupported or the device has clones
    /// or live resources, or if OpenGL rejects the setup.
    pub fn set_debug_callback<F>(&mut self, callback: F) -> Result<()>
    where
        F: Fn(u32, u32, u32, u32, &str) + Send + Sync + 'static,
    {
        let Some(gl) = Rc::get_mut(&mut self.gl) else {
            return Err(ComputeError::DebugCallbackRequiresUniqueDevice);
        };
        if !gl.supports_debug() {
            return Err(ComputeError::DebugOutputUnsupported);
        }
        crate::buffer::drain_gl_errors(gl);
        unsafe {
            gl.enable(glow::DEBUG_OUTPUT);
            gl.enable(glow::DEBUG_OUTPUT_SYNCHRONOUS);
            gl.debug_message_callback(callback);
        }
        let error = unsafe { gl.get_error() };
        if error != glow::NO_ERROR {
            return Err(ComputeError::GlError(format!(
                "failed to enable GL debug output (error {error:#x})"
            )));
        }
        Ok(())
    }

    /// Returns queried OpenGL compute capability limits.
    pub fn caps(&self) -> DeviceCaps {
        self.caps
    }

    /// Allocates a GPU buffer and uploads initial elements from `data`.
    pub fn buffer_from_slice<T: GpuPod>(
        &self,
        data: &[T],
        usage: BufferUsage,
    ) -> Result<Buffer<T>> {
        Buffer::from_slice(self.clone(), data, usage)
    }

    /// Allocates an uninitialized GPU buffer with room for `len` elements of `T`.
    pub fn buffer_uninit<T: GpuPod>(&self, len: usize, usage: BufferUsage) -> Result<Buffer<T>> {
        Buffer::uninit(self.clone(), len, usage)
    }

    pub fn create_storage_image_2d(
        &self,
        width: u32,
        height: u32,
        format: crate::ImageFormat,
    ) -> Result<crate::StorageImage> {
        crate::StorageImage::from_2d(self.clone(), width, height, format)
    }

    pub fn create_storage_image_3d(
        &self,
        width: u32,
        height: u32,
        depth: u32,
        format: crate::ImageFormat,
    ) -> Result<crate::StorageImage> {
        crate::StorageImage::from_3d(self.clone(), width, height, depth, format)
    }

    pub fn atomic_counter_buffer(&self, len: usize) -> Result<AtomicCounterBuffer> {
        AtomicCounterBuffer::new(self.clone(), len)
    }

    /// Compiles and links a GLSL compute shader source string.
    pub fn create_kernel_from_glsl(&self, glsl_source: &str) -> Result<Kernel> {
        Kernel::from_glsl(self.clone(), glsl_source)
    }

    /// Reads a GLSL compute shader from a `.comp` file, then compiles and links it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn create_kernel_from_file<P: AsRef<Path>>(&self, path: P) -> Result<Kernel> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path).map_err(|e| crate::ComputeError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        self.create_kernel_from_glsl(&source)
    }

    /// True when running on OpenGL ES rather than desktop OpenGL.
    pub fn is_gles(&self) -> bool {
        self.embedded
    }

    /// The `#version` line matching this context.
    pub fn glsl_version_header(&self) -> &'static str {
        if self.embedded {
            "#version 310 es\n"
        } else {
            "#version 430 core\n"
        }
    }

    /// Compiles a compute shader written *without* a `#version` line,
    /// prepending the right one for this context.
    pub fn create_kernel_portable(&self, body: &str) -> Result<Kernel> {
        // `#line 1` keeps compiler error line numbers matching `body`.
        let src = format!("{}#line 1\n{body}", self.glsl_version_header());
        self.create_kernel_from_glsl(&src)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn create_kernel_portable_from_file<P: AsRef<std::path::Path>>(&self, path: P) -> Result<Kernel> {
        let path = path.as_ref();
        let body = std::fs::read_to_string(path).map_err(|e| crate::ComputeError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        self.create_kernel_portable(&body)
    }

    /// Issues a memory barrier for earlier dispatches.
    pub fn memory_barrier(&self, barrier: Barrier) {
        // SAFETY: the device's context is current.
        unsafe { self.gl.memory_barrier(barrier.bits()) }
    }

    /// Blocks until all previously issued OpenGL commands complete.
    ///
    /// # When `device.finish()` is necessary vs. automatic
    ///
    /// - **Automatic Synchronization:** Read operations (`read_vec()`, `read_into()`) and map guards
    ///   (`map_read()`) automatically synchronize with the specific GPU operations targeting that buffer.
    ///   Explicitly calling `device.finish()` is not required for correctness when simply reading back results.
    /// - **Why `device.finish()` is used in examples:** Calling `device.finish()` explicitly flushes
    ///   and drains the entire GPU command pipeline. This is useful for separating compute pipeline
    ///   timing/profiling from transfer overhead and ensuring all dispatches across multi-pass pipelines
    ///   are fully settled before CPU inspection.
    pub fn finish(&self) {
        unsafe {
            self.gl.finish();
        }
    }
}

pub(crate) fn set_object_label(
    gl: &glow::Context,
    identifier: u32,
    object: u32,
    label: &str,
) -> Result<()> {
    if !gl.supports_debug() {
        return Err(ComputeError::DebugOutputUnsupported);
    }
    crate::buffer::drain_gl_errors(gl);
    unsafe {
        gl.object_label(identifier, object, Some(label));
        let error = gl.get_error();
        if error != glow::NO_ERROR {
            return Err(ComputeError::GlError(format!(
                "failed to label GL object (error {error:#x})"
            )));
        }
    }
    Ok(())
}
