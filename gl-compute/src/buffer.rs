use crate::device::ComputeDevice;
use crate::error::ComputeError;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};
use glow::{HasContext, SHADER_STORAGE_BUFFER};
use std::marker::PhantomData;

/// Marker trait for plain-old-data types safe to transfer to GPU storage buffers.
///
/// Implementors should ensure layout compatibility with GLSL `std430` rules
/// (for example, using `[f32; 4]` instead of `[f32; 3]` where 16-byte alignment applies).
pub trait GpuPod: Pod + Zeroable + Copy + 'static {}

impl<T: Pod + Zeroable + Copy + 'static> GpuPod for T {}

/// Hints to the driver on buffer usage patterns (`DYNAMIC_DRAW` vs `DYNAMIC_COPY`).
///
/// **Note:** This enum does **not** govern CPU mapping permissions, nor does it restrict
/// GPU shader read/write access (`readonly` or `writeonly` qualifiers in GLSL compute shaders
/// are entirely controlled by the GLSL shader source code, not `BufferUsage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferUsage {
    /// Read-only storage buffer (`GL_DYNAMIC_DRAW` / `GL_STATIC_DRAW`).
    ReadOnly,
    /// Read/write storage buffer (`GL_DYNAMIC_COPY`).
    ReadWrite,
}

impl BufferUsage {
    fn to_gl_usage(self) -> u32 {
        match self {
            BufferUsage::ReadOnly => glow::DYNAMIC_DRAW,
            BufferUsage::ReadWrite => glow::DYNAMIC_COPY,
        }
    }
}

/// A GPU storage buffer owned by its [`ComputeDevice`](crate::ComputeDevice).
///
/// The buffer is thread-confined with its device. Its context must be current
/// during all operations and when the buffer is dropped.
pub struct Buffer<T: GpuPod> {
    pub(crate) device: ComputeDevice,
    pub(crate) id: glow::Buffer,
    pub(crate) len: usize,
    pub(crate) usage: BufferUsage,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<T: GpuPod> Buffer<T> {
    /// Returns the underlying OpenGL buffer handle.
    ///
    /// The handle remains owned by this `Buffer`. Do not delete it or use it
    /// after this `Buffer` is dropped, and only use it while its OpenGL context
    /// is current. This does not bind the buffer or change OpenGL state; callers
    /// are responsible for managing any state they change.
    ///
    /// When accessing data written by a compute shader, callers are also
    /// responsible for issuing the appropriate memory barrier before the
    /// subsequent access (for example, `glow::SHADER_STORAGE_BARRIER_BIT` for
    /// a later shader storage buffer access).
    pub fn raw(&self) -> glow::Buffer {
        self.id
    }

    /// Returns the number of `T` elements in the buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer holds zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the size of the buffer in bytes.
    pub fn byte_len(&self) -> usize {
        self.len.saturating_mul(std::mem::size_of::<T>())
    }

    /// Replaces every element with `value`.
    pub fn clear(&mut self, value: T) -> Result<()> {
        self.write(0, &vec![value; self.len])
    }

    /// Replaces every element with its zero value.
    pub fn reset(&mut self) -> Result<()> {
        self.clear(T::zeroed())
    }

    /// Copies `len` elements from `source` into this buffer.
    ///
    /// Offsets and `len` are measured in elements. The buffers must belong to
    /// the same device, and both ranges must be in bounds.
    pub fn copy_from(
        &mut self,
        source: &Buffer<T>,
        source_offset: usize,
        destination_offset: usize,
        len: usize,
    ) -> Result<()> {
        if !std::rc::Rc::ptr_eq(&self.device.gl, &source.device.gl) {
            return Err(ComputeError::DeviceMismatch);
        }
        validate_range(source_offset, len, source.len)?;
        validate_range(destination_offset, len, self.len)?;
        if len == 0 {
            return Ok(());
        }

        let source_byte_offset = gl_size::<T>(source_offset)?;
        let destination_byte_offset = gl_size::<T>(destination_offset)?;
        let byte_len = gl_size::<T>(len)?;
        self.device.drain_gl_errors()?;
        let gl = &self.device.gl;
        unsafe {
            gl.memory_barrier(glow::BUFFER_UPDATE_BARRIER_BIT);
            gl.bind_buffer(glow::COPY_READ_BUFFER, Some(source.id));
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(self.id));
            gl.copy_buffer_sub_data(
                glow::COPY_READ_BUFFER,
                glow::COPY_WRITE_BUFFER,
                source_byte_offset,
                destination_byte_offset,
                byte_len,
            );
            let error = gl.get_error();
            gl.bind_buffer(glow::COPY_READ_BUFFER, None);
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
            if error != glow::NO_ERROR {
                return Err(self.device.gl_error(error));
            }
        }
        Ok(())
    }

    /// Writes `data` starting at element `offset` (not byte offset).
    pub fn write(&mut self, offset: usize, data: &[T]) -> Result<()> {
        validate_range(offset, data.len(), self.len)?;

        if data.is_empty() {
            return Ok(());
        }

        let byte_offset = gl_size::<T>(offset)?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let gl = &self.device.gl;
        self.device.drain_gl_errors()?;
        unsafe {
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(self.id));
            gl.buffer_sub_data_u8_slice(glow::SHADER_STORAGE_BUFFER, byte_offset, bytes);
            let error = gl.get_error();
            gl.bind_buffer(SHADER_STORAGE_BUFFER, None);
            if error != glow::NO_ERROR {
                return Err(self.device.gl_error(error));
            }
        }

        Ok(())
    }

    /// Reads all elements back into a newly allocated `Vec<T>`.
    ///
    /// # Synchronization & Performance Note
    ///
    /// Calling `read_vec()` (or [`read_into()`](Self::read_into), [`map_read()`](Buffer::map_read))
    /// inherently **blocks the CPU** until the GPU work already submitted for that buffer
    /// has finished.
    ///
    /// - **Barriers are required:** a read only sees a dispatch's writes if a memory
    ///   barrier was issued after that dispatch. Dispatches do this by default
    ///   (`SHADER_STORAGE | BUFFER_UPDATE`). If you used `no_barrier()` or a custom
    ///   barrier without `BUFFER_UPDATE`, issue one yourself before reading, or the
    ///   read may return stale data.
    /// - **Pipeline Stalling:** Frequent readbacks or mapping active compute buffers force CPU-GPU
    ///   serialization, stalling the GPU pipeline. Keep intermediate data on the GPU across multiple
    ///   passes (e.g. using `PingPong` or chained dispatches) and only read back at the end of a
    ///   frame or simulation.
    pub fn read_vec(&self) -> Result<Vec<T>> {
        let mut out = vec![T::zeroed(); self.len];
        self.read_into(&mut out)?;
        Ok(out)
    }

    /// Reads all elements into an existing mutable slice of matching length.
    ///
    /// # Synchronization & Performance Note
    ///
    /// Like [`Self::read_vec`], calling `read_into()` blocks the CPU until preceding GPU operations
    /// on this buffer finish, and it only sees a dispatch's writes if a barrier was issued
    /// after that dispatch (see [`Self::read_vec`]). Frequent readbacks cause CPU-GPU
    /// synchronization bottlenecks and stall the GPU pipeline. Prefer keeping intermediate
    /// data on the GPU across passes.
    pub fn read_into(&self, out: &mut [T]) -> Result<()> {
        if out.len() != self.len {
            return Err(ComputeError::OutOfBounds {
                offset: 0,
                len: out.len(),
                capacity: self.len,
            });
        }
        self.read_mapped(0, out)
    }

    pub(crate) fn from_slice(
        device: ComputeDevice,
        data: &[T],
        usage: BufferUsage,
    ) -> Result<Buffer<T>> {
        let size = gl_size::<T>(data.len())?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let id = Self::alloc_buffer(&device, size, Some(bytes), usage.to_gl_usage())?;
        Ok(Self {
            device,
            id,
            len: data.len(),
            usage,
            _marker: PhantomData,
        })
    }

    pub(crate) fn uninit(device: ComputeDevice, len: usize, usage: BufferUsage) -> Result<Self> {
        let size = gl_size::<T>(len)?;
        let id = Self::alloc_buffer(&device, size, None, usage.to_gl_usage())?;

        Ok(Self {
            device,
            id,
            len,
            usage,
            _marker: PhantomData,
        })
    }

    fn alloc_buffer(
        device: &ComputeDevice,
        size: i32,
        init_bytes: Option<&[u8]>,
        gl_usage: u32,
    ) -> Result<glow::Buffer> {
        let gl = &device.gl;
        unsafe {
            device.drain_gl_errors()?;
            let id = match gl.create_buffer() {
                Ok(id) => id,
                Err(error) => {
                    device.drain_gl_errors()?;
                    return Err(ComputeError::GlError(error));
                }
            };

            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(id));
            match init_bytes {
                Some(bytes) => {
                    gl.buffer_data_u8_slice(glow::SHADER_STORAGE_BUFFER, bytes, gl_usage)
                }
                None => gl.buffer_data_size(glow::SHADER_STORAGE_BUFFER, size, gl_usage),
            }
            let error = gl.get_error();
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);
            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(device.gl_error(error));
                }
                gl.delete_buffer(id);
                return Err(ComputeError::AllocationFailed(error));
            }
            Ok(id)
        }
    }

    /// Reads `len` elements starting at element `offset`.
    pub fn read_range(&self, offset: usize, len: usize) -> Result<Vec<T>> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(ComputeError::OutOfBounds {
                offset,
                len,
                capacity: self.len,
            });
        }
        let mut out = vec![T::zeroed(); len];
        self.read_mapped(offset, &mut out)?;
        Ok(out)
    }

    /// Queues an asynchronous readback of the entire buffer.
    ///
    /// The returned readback owns a snapshot, so this buffer may be reused while the
    /// transfer is pending. Call [`crate::Readback::flush`] to submit the queued transfer,
    /// [`crate::Readback::try_wait`] to poll it, or [`crate::Readback::wait`] to block for it.
    pub fn read_async(&self) -> Result<crate::Readback<T>> {
        self.read_range_async(0, self.len)
    }

    /// Queues an asynchronous readback of `len` elements starting at `offset`.
    pub fn read_range_async(&self, offset: usize, len: usize) -> Result<crate::Readback<T>> {
        crate::Readback::new(self, offset, len)
    }

    /// Names this buffer in debug messages and tools such as RenderDoc.
    /// Returns an error if debug labeling is unsupported or the GL call fails.
    pub fn set_label(&self, label: &str) -> Result<()> {
        crate::device::set_object_label(&self.device, glow::BUFFER, self.id.0.get(), label)
    }

    /// Copies `out.len()` elements starting at element `offset` into `out`.
    /// Maps instead of `glGetBufferSubData`, which doesn't exist in GLES.
    fn read_mapped(&self, offset: usize, out: &mut [T]) -> Result<()> {
        let Some(ptr) = crate::mapped::map_range(self, offset, out.len(), glow::MAP_READ_BIT)?
        else {
            return Ok(()); // zero-length
        };
        // SAFETY: the mapping covers exactly `out.len()` elements until `unmap`.
        let src = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), out.len()) };
        out.copy_from_slice(src);
        crate::mapped::unmap(self);
        Ok(())
    }
}

fn validate_range(offset: usize, len: usize, capacity: usize) -> Result<()> {
    if offset.checked_add(len).is_none_or(|end| end > capacity) {
        return Err(ComputeError::OutOfBounds {
            offset,
            len,
            capacity,
        });
    }
    Ok(())
}

impl<T: GpuPod> Drop for Buffer<T> {
    fn drop(&mut self) {
        if !self.device.context_lost.get() {
            unsafe {
                self.device.gl.delete_buffer(self.id);
            }
        }
    }
}

pub(crate) fn gl_size<T>(len: usize) -> Result<i32> {
    len.checked_mul(std::mem::size_of::<T>())
        .and_then(|n| i32::try_from(n).ok())
        .ok_or(ComputeError::BufferTooLarge)
}
