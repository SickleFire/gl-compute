use crate::device::ComputeDevice;
use crate::error::{ComputeError, Result};
use bytemuck::{Pod, Zeroable};
use glow::{HasContext, SHADER_STORAGE_BUFFER};
use std::marker::PhantomData;

/// Marker trait for plain-old-data types safe to transfer to GPU storage buffers.
///
/// Implementors should ensure layout compatibility with GLSL `std430` rules
/// (for example, using `[f32; 4]` instead of `[f32; 3]` where 16-byte alignment applies).
pub trait GpuPod: Pod + Zeroable + Copy + 'static {}

impl<T: Pod + Zeroable + Copy + 'static> GpuPod for T {}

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

pub struct Buffer<T: GpuPod> {
    pub(crate) device: ComputeDevice,
    pub(crate) id: glow::Buffer,
    pub(crate) len: usize,
    pub(crate) usage: BufferUsage,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<T: GpuPod> Buffer<T> {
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

    /// Writes `data` starting at element `offset` (not byte offset).
    pub fn write(&mut self, offset: usize, data: &[T]) -> Result<()> {
        let end = offset.saturating_add(data.len());
        if end > self.len {
            return Err(ComputeError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len,
            });
        }

        if data.is_empty() {
            return Ok(());
        }

        let byte_offset = gl_size::<T>(offset)?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let gl = &self.device.gl;
        unsafe {
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(self.id));
            gl.buffer_sub_data_u8_slice(glow::SHADER_STORAGE_BUFFER, byte_offset, bytes);
            gl.bind_buffer(SHADER_STORAGE_BUFFER, None);
        }

        Ok(())
    }

    /// Reads all elements back into a newly allocated `Vec<T>`.
    pub fn read_vec(&self) -> Result<Vec<T>> {
        let mut out = vec![T::zeroed(); self.len];
        self.read_into(&mut out)?;
        Ok(out)
    }

    /// Reads all elements into an existing mutable slice of matching length.
    pub fn read_into(&self, out: &mut [T]) -> Result<()> {
        if out.len() != self.len {
            return Err(ComputeError::OutOfBounds {
                offset: 0,
                len: out.len(),
                capacity: self.len,
            });
        }

        if self.len == 0 {
            return Ok(());
        }

        let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(out);
        let gl = &self.device.gl;

        // SAFETY: `out_bytes` matches `self.byte_len()` and `self.id` is a live storage buffer.
        unsafe {
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(self.id));
            gl.get_buffer_sub_data(glow::SHADER_STORAGE_BUFFER, 0, out_bytes);
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);
        }

        Ok(())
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
            let id = gl.create_buffer().map_err(ComputeError::GlError)?;

            while gl.get_error() != glow::NO_ERROR {}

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
        if len == 0 {
            return Ok(out);
        }

        let byte_offset = gl_size::<T>(offset)?;
        let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        let gl = &self.device.gl;

        // SAFETY: the range was checked to lie within this live buffer.
        unsafe {
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(self.id));
            gl.get_buffer_sub_data(glow::SHADER_STORAGE_BUFFER, byte_offset, out_bytes);
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);
        }

        Ok(out)
    }

    /// Names this buffer in debug messages and tools such as RenderDoc.
    pub fn set_label(&self, label: &str) {
        let gl = &self.device.gl;
        if gl.supports_debug() {
            unsafe { gl.object_label(glow::BUFFER, self.id.0.get(), Some(label)) }
        }
    }
}

impl<T: GpuPod> Drop for Buffer<T> {
    fn drop(&mut self) {
        unsafe {
            self.device.gl.delete_buffer(self.id);
        }
    }
}

fn gl_size<T>(len: usize) -> Result<i32> {
    len.checked_mul(std::mem::size_of::<T>())
        .and_then(|n| i32::try_from(n).ok())
        .ok_or(ComputeError::BufferTooLarge)
}
