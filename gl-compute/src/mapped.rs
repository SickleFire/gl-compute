use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use glow::HasContext;

use crate::buffer::{gl_size, Buffer, GpuPod};
use crate::error::{ComputeError, Result};

pub(crate) fn map_range<T: GpuPod>(
    buffer: &Buffer<T>,
    offset: usize,
    len: usize,
    access: u32,
) -> Result<Option<NonNull<T>>> {
    if offset.checked_add(len).is_none_or(|end| end > buffer.len) {
        return Err(ComputeError::OutOfBounds {
            offset,
            len,
            capacity: buffer.len,
        });
    }
    if len == 0 {
        return Ok(None);
    }
    let byte_offset = gl_size::<T>(offset)?;
    let byte_len = gl_size::<T>(len)?;
    let gl = &buffer.device.gl;

    buffer.device.drain_gl_errors()?;
    unsafe {
        gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(buffer.id));
        let ptr = gl.map_buffer_range(glow::SHADER_STORAGE_BUFFER, byte_offset, byte_len, access);
        let error = gl.get_error();
        gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);

        if error == glow::CONTEXT_LOST {
            return Err(buffer.device.gl_error(error));
        }
        match NonNull::new(ptr.cast::<T>()) {
            Some(p) => {
                debug_assert_eq!(p.as_ptr() as usize % std::mem::align_of::<T>(), 0);
                Ok(Some(p))
            }
            None if error != glow::NO_ERROR => Err(buffer.device.gl_error(error)),
            None => Err(ComputeError::MapFailed(error)),
        }
    }
}

/// Maps the whole buffer. Returns `None` for zero-length buffers, since
/// `glMapBufferRange` rejects a length of 0.
fn map<T: GpuPod>(buffer: &Buffer<T>, access: u32) -> Result<Option<NonNull<T>>> {
    if buffer.len == 0 {
        return Ok(None);
    }
    let size = gl_size::<T>(buffer.len)?;
    let gl = &buffer.device.gl;

    buffer.device.drain_gl_errors()?;
    unsafe {
        gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(buffer.id));
        let ptr = gl.map_buffer_range(glow::SHADER_STORAGE_BUFFER, 0, size, access);
        let error = gl.get_error();
        gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);

        if error == glow::CONTEXT_LOST {
            return Err(buffer.device.gl_error(error));
        }
        match NonNull::new(ptr.cast::<T>()) {
            Some(p) => {
                debug_assert_eq!(p.as_ptr() as usize % std::mem::align_of::<T>(), 0);
                Ok(Some(p))
            }
            None if error != glow::NO_ERROR => Err(buffer.device.gl_error(error)),
            None => Err(ComputeError::MapFailed(error)),
        }
    }
}

/// Rebinds before unmapping, because other buffer methods unbind
/// `SHADER_STORAGE_BUFFER` when they finish.
pub(crate) fn unmap<T: GpuPod>(buffer: &Buffer<T>) {
    if buffer.device.context_lost.get() {
        return;
    }
    let gl = &buffer.device.gl;
    unsafe {
        gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(buffer.id));
        gl.unmap_buffer(glow::SHADER_STORAGE_BUFFER);
        gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);
    }
}

/// Read-only view of a mapped buffer. Unmaps on drop.
pub struct MappedRead<'a, T: GpuPod> {
    buffer: &'a Buffer<T>,
    ptr: Option<NonNull<T>>,
}

impl<T: GpuPod> Deref for MappedRead<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self.ptr {
            // SAFETY: the mapping covers `buffer.len` elements until drop.
            Some(p) => unsafe { std::slice::from_raw_parts(p.as_ptr(), self.buffer.len) },
            None => &[],
        }
    }
}

impl<T: GpuPod> Drop for MappedRead<'_, T> {
    fn drop(&mut self) {
        if self.ptr.is_some() {
            unmap(self.buffer);
        }
    }
}

/// Write-oriented view of a mapped buffer. Unmaps on drop.
///
/// Reading through this guard is allowed by Rust but can be very slow
/// (write-combined memory); use [`MappedReadWrite`] if you need to read.
pub struct MappedWrite<'a, T: GpuPod> {
    buffer: &'a mut Buffer<T>,
    ptr: Option<NonNull<T>>,
}

impl<T: GpuPod> MappedWrite<'_, T> {
    /// Returns the mapped buffer contents as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self.ptr {
            // SAFETY: exclusive borrow of the buffer; mapping covers `len` elements.
            Some(p) => unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), self.buffer.len) },
            None => &mut [],
        }
    }

    /// Copies `data` into the buffer starting at element `offset`.
    pub fn write(&mut self, offset: usize, data: &[T]) -> Result<()> {
        let len = self.buffer.len;
        if offset.checked_add(data.len()).is_none_or(|end| end > len) {
            return Err(ComputeError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: len,
            });
        }
        self.as_mut_slice()[offset..offset + data.len()].copy_from_slice(data);
        Ok(())
    }
}

impl<T: GpuPod> Drop for MappedWrite<'_, T> {
    fn drop(&mut self) {
        if self.ptr.is_some() {
            unmap(self.buffer);
        }
    }
}

/// Read/write view of a mapped buffer. Unmaps on drop.
pub struct MappedReadWrite<'a, T: GpuPod> {
    buffer: &'a mut Buffer<T>,
    ptr: Option<NonNull<T>>,
}

impl<T: GpuPod> Deref for MappedReadWrite<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self.ptr {
            Some(p) => unsafe { std::slice::from_raw_parts(p.as_ptr(), self.buffer.len) },
            None => &[],
        }
    }
}

impl<T: GpuPod> DerefMut for MappedReadWrite<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self.ptr {
            Some(p) => unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), self.buffer.len) },
            None => &mut [],
        }
    }
}

impl<T: GpuPod> Drop for MappedReadWrite<'_, T> {
    fn drop(&mut self) {
        if self.ptr.is_some() {
            unmap(self.buffer);
        }
    }
}

impl<T: GpuPod> Buffer<T> {
    /// Maps the buffer for reading. The guard derefs to `&[T]`.
    pub fn map_read(&self) -> Result<MappedRead<'_, T>> {
        let ptr = map(self, glow::MAP_READ_BIT)?;
        Ok(MappedRead { buffer: self, ptr })
    }

    /// Maps the buffer for writing. Existing contents are preserved.
    pub fn map_write(&mut self) -> Result<MappedWrite<'_, T>> {
        let ptr = map(self, glow::MAP_WRITE_BIT)?;
        Ok(MappedWrite { buffer: self, ptr })
    }

    /// Maps the buffer for writing and tells the driver the old contents
    /// are no longer needed, so it can skip synchronization. Anything you
    /// don't overwrite is undefined afterwards. Good for streaming uploads.
    pub fn map_write_discard(&mut self) -> Result<MappedWrite<'_, T>> {
        let ptr = map(self, glow::MAP_WRITE_BIT | glow::MAP_INVALIDATE_BUFFER_BIT)?;
        Ok(MappedWrite { buffer: self, ptr })
    }

    /// Maps the buffer for reading and writing. The guard derefs to `&mut [T]`.
    pub fn map_read_write(&mut self) -> Result<MappedReadWrite<'_, T>> {
        let ptr = map(self, glow::MAP_READ_BIT | glow::MAP_WRITE_BIT)?;
        Ok(MappedReadWrite { buffer: self, ptr })
    }
}
