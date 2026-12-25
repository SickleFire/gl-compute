use glow::HasContext;

use crate::buffer::{Buffer, BufferUsage, GpuPod};
use crate::error::{from_gl_error, Result};
use crate::kernel::Kernel;
use crate::AtomicCounterBuffer;
use crate::Barrier;
use crate::ComputeError;

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

const MAX_DRAINED_GL_ERRORS: usize = 16;

#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Queried limits and alignments for the active OpenGL context.
pub struct DeviceCaps {
    /// Maximum workgroup size on the X, Y, and Z axes.
    pub max_work_group_size: [u32; 3],
    /// Maximum dispatch workgroup count on the X, Y, and Z axes.
    pub max_work_group_count: [u32; 3],
    /// Maximum total local invocations in one workgroup.
    pub max_work_group_invocations: u32,
    /// Maximum shader-storage-buffer binding points.
    pub max_shader_storage_buffer_bindings: u32,
    /// Maximum bytes allowed in one shader-storage block.
    pub max_shader_storage_block_size: u64,
    /// Required alignment for shader-storage-buffer range offsets, in bytes.
    pub shader_storage_buffer_offset_alignment: u32,
    /// Maximum uniform-buffer binding points.
    pub max_uniform_buffer_bindings: u32,
    /// Maximum bytes allowed in one uniform block.
    pub max_uniform_block_size: u64,
    /// Required alignment for uniform-buffer range offsets, in bytes.
    pub uniform_buffer_offset_alignment: u32,
    /// Maximum image-unit binding points.
    pub max_image_units: u32,
    /// Maximum atomic-counter-buffer binding points.
    pub max_atomic_counter_buffer_bindings: u32,
}

#[derive(Clone)]
/// A compute-capable OpenGL context wrapper.
///
/// Devices and their resources are confined to the thread where they are created:
/// they are neither `Send` nor `Sync`. The OpenGL context must remain current on
/// that thread for every operation and when resources are dropped.
pub struct ComputeDevice {
    pub(crate) gl: Rc<glow::Context>,
    pub(crate) context_lost: Rc<Cell<bool>>,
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
            let max_shader_storage_block_size =
                gl.get_parameter_i64(glow::MAX_SHADER_STORAGE_BLOCK_SIZE) as u64;
            let shader_storage_buffer_offset_alignment =
                gl.get_parameter_i32(glow::SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT) as u32;
            let max_uniform_buffer_bindings =
                gl.get_parameter_i32(glow::MAX_UNIFORM_BUFFER_BINDINGS) as u32;
            let max_uniform_block_size = gl.get_parameter_i64(glow::MAX_UNIFORM_BLOCK_SIZE) as u64;
            let uniform_buffer_offset_alignment =
                gl.get_parameter_i32(glow::UNIFORM_BUFFER_OFFSET_ALIGNMENT) as u32;
            let max_image_units = gl.get_parameter_i32(glow::MAX_IMAGE_UNITS) as u32;
            let max_atomic_counter_buffer_bindings =
                gl.get_parameter_i32(glow::MAX_ATOMIC_COUNTER_BUFFER_BINDINGS) as u32;
            let error = gl.get_error();
            if error != glow::NO_ERROR {
                return Err(from_gl_error(error));
            }

            DeviceCaps {
                max_work_group_size,
                max_work_group_count,
                max_work_group_invocations,
                max_shader_storage_buffer_bindings,
                max_shader_storage_block_size,
                shader_storage_buffer_offset_alignment,
                max_uniform_buffer_bindings,
                max_uniform_block_size,
                uniform_buffer_offset_alignment,
                max_image_units,
                max_atomic_counter_buffer_bindings,
            }
        };

        Ok(Self {
            gl: Rc::new(gl),
            context_lost: Rc::new(Cell::new(false)),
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
        self.drain_gl_errors()?;
        let Some(gl) = Rc::get_mut(&mut self.gl) else {
            return Err(ComputeError::DebugCallbackRequiresUniqueDevice);
        };
        if !gl.supports_debug() {
            return Err(ComputeError::DebugOutputUnsupported);
        }
        unsafe {
            gl.enable(glow::DEBUG_OUTPUT);
            gl.enable(glow::DEBUG_OUTPUT_SYNCHRONOUS);
            gl.debug_message_callback(callback);
        }
        let error = unsafe { gl.get_error() };
        if error != glow::NO_ERROR {
            if error == glow::CONTEXT_LOST {
                self.context_lost.set(true);
            }
            return Err(from_gl_error(error));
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

    /// Creates a 2D storage image with the requested dimensions and format.
    pub fn create_storage_image_2d(
        &self,
        width: u32,
        height: u32,
        format: crate::ImageFormat,
    ) -> Result<crate::StorageImage> {
        crate::StorageImage::from_2d(self.clone(), width, height, format)
    }

    /// Creates a 3D storage image with the requested dimensions and format.
    pub fn create_storage_image_3d(
        &self,
        width: u32,
        height: u32,
        depth: u32,
        format: crate::ImageFormat,
    ) -> Result<crate::StorageImage> {
        crate::StorageImage::from_3d(self.clone(), width, height, depth, format)
    }

    /// Creates an atomic-counter buffer containing `len` counters.
    pub fn atomic_counter_buffer(&self, len: usize) -> Result<AtomicCounterBuffer> {
        AtomicCounterBuffer::new(self.clone(), len)
    }

    /// Compiles and links a GLSL compute shader source string.
    pub fn create_kernel_from_glsl(&self, glsl_source: &str) -> Result<Kernel> {
        self.create_kernel_from_source(&crate::ShaderSource::new(glsl_source))
    }

    /// Compiles a shader after resolving registered includes and definitions.
    pub fn create_kernel_from_source(&self, source: &crate::ShaderSource) -> Result<Kernel> {
        Kernel::from_glsl(self.clone(), source.process()?)
    }

    /// Reads a GLSL compute shader from a `.comp` file, then compiles and links it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn create_kernel_from_file<P: AsRef<Path>>(&self, path: P) -> Result<Kernel> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path).map_err(|e| crate::ComputeError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        self.create_kernel_from_source(
            &crate::ShaderSource::new(source).with_name(path.to_string_lossy()),
        )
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
    pub fn create_kernel_portable_from_file<P: AsRef<std::path::Path>>(
        &self,
        path: P,
    ) -> Result<Kernel> {
        let path = path.as_ref();
        let body = std::fs::read_to_string(path).map_err(|e| crate::ComputeError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let source = format!("{}#line 1\n{body}", self.glsl_version_header());
        self.create_kernel_from_source(
            &crate::ShaderSource::new(source).with_name(path.to_string_lossy()),
        )
    }

    /// Issues a memory barrier for earlier dispatches.
    ///
    /// Returns an error if the context has been lost or OpenGL reports an error.
    pub fn memory_barrier(&self, barrier: Barrier) -> Result<()> {
        self.drain_gl_errors()?;
        // SAFETY: the device's context is current.
        unsafe {
            self.gl.memory_barrier(barrier.bits());
            let error = self.gl.get_error();
            if error == glow::NO_ERROR {
                Ok(())
            } else {
                Err(self.gl_error(error))
            }
        }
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
    ///
    /// Returns an error if the context has been lost or OpenGL reports an error.
    pub fn finish(&self) -> Result<()> {
        self.drain_gl_errors()?;
        unsafe {
            self.gl.finish();
            let error = self.gl.get_error();
            if error == glow::NO_ERROR {
                Ok(())
            } else {
                Err(self.gl_error(error))
            }
        }
    }

    pub(crate) fn gl_error(&self, error: u32) -> ComputeError {
        if error == glow::CONTEXT_LOST {
            self.context_lost.set(true);
            ComputeError::ContextLost
        } else {
            from_gl_error(error)
        }
    }

    pub(crate) fn drain_gl_errors(&self) -> Result<()> {
        if self.context_lost.get() {
            return Err(ComputeError::ContextLost);
        }
        for _ in 0..MAX_DRAINED_GL_ERRORS {
            let error = unsafe { self.gl.get_error() };
            if error == glow::NO_ERROR {
                return Ok(());
            }
            if error == glow::CONTEXT_LOST {
                self.context_lost.set(true);
                return Err(ComputeError::ContextLost);
            }
        }
        Ok(())
    }
}

pub(crate) fn set_object_label(
    device: &ComputeDevice,
    identifier: u32,
    object: u32,
    label: &str,
) -> Result<()> {
    device.drain_gl_errors()?;
    let gl = &device.gl;
    if !gl.supports_debug() {
        return Err(ComputeError::DebugOutputUnsupported);
    }
    unsafe {
        gl.object_label(identifier, object, Some(label));
        let error = gl.get_error();
        if error != glow::NO_ERROR {
            return Err(device.gl_error(error));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ComputeDevice;
    use crate::ComputeError;
    use std::{ffi::c_void, ptr};

    unsafe extern "system" fn get_string(_name: u32) -> *const u8 {
        c"4.3 Mock".as_ptr().cast()
    }

    unsafe extern "system" fn get_integer(name: u32, value: *mut i32) {
        *value = if name == glow::NUM_EXTENSIONS { 0 } else { 1 };
    }

    unsafe extern "system" fn get_indexed_integer(_name: u32, _index: u32, value: *mut i32) {
        *value = 1;
    }

    unsafe extern "system" fn get_integer64(_name: u32, value: *mut i64) {
        *value = 1;
    }

    unsafe extern "system" fn get_error() -> u32 {
        glow::NO_ERROR
    }

    fn test_device() -> ComputeDevice {
        let gl = unsafe {
            glow::Context::from_loader_function(|name| match name {
                "glGetString" => get_string as *const () as *const c_void,
                "glGetIntegerv" => get_integer as *const () as *const c_void,
                "glGetIntegeri_v" => get_indexed_integer as *const () as *const c_void,
                "glGetInteger64v" => get_integer64 as *const () as *const c_void,
                "glGetError" => get_error as *const () as *const c_void,
                _ => ptr::null(),
            })
        };
        ComputeDevice::new(gl).expect("mock OpenGL 4.3 context should initialize")
    }

    #[test]
    fn context_loss_is_sticky_and_shared_with_device_clones() {
        let device = test_device();
        let clone = device.clone();

        assert!(matches!(
            device.gl_error(glow::CONTEXT_LOST),
            ComputeError::ContextLost
        ));
        assert!(matches!(clone.finish(), Err(ComputeError::ContextLost)));
    }
}
