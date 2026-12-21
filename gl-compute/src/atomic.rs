use glow::HasContext;

use crate::device::ComputeDevice;
use crate::error::{ComputeError, Result};

/// A GPU atomic-counter buffer owned by its [`ComputeDevice`](crate::ComputeDevice).
///
/// Its context must be current during all operations and when the buffer is dropped.
pub struct AtomicCounterBuffer {
    pub(crate) device: ComputeDevice,
    pub(crate) id: glow::Buffer,
    pub(crate) len: usize,
}

impl AtomicCounterBuffer {
    pub(crate) fn new(device: ComputeDevice, len: usize) -> Result<Self> {
        let byte_len = len
            .checked_mul(4)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or(ComputeError::BufferTooLarge)?;
        let gl = &device.gl;
        device.drain_gl_errors()?;
        let id;
        unsafe {
            id = match gl.create_buffer() {
                Ok(id) => id,
                Err(error) => {
                    device.drain_gl_errors()?;
                    return Err(ComputeError::GlError(error));
                }
            };
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, Some(id));
            gl.buffer_data_size(glow::ATOMIC_COUNTER_BUFFER, byte_len, glow::DYNAMIC_COPY);
            let error = gl.get_error();
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, None);
            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(device.gl_error(error));
                }
                gl.delete_buffer(id);
                return Err(ComputeError::AllocationFailed(error));
            }
        }
        Ok(Self { device, id, len })
    }

    /// Returns the number of `u32` counters in the buffer.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Returns `true` if the buffer has no counters.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads all counter values back into a newly allocated `Vec<u32>`.
    pub fn read(&self) -> Result<Vec<u32>> {
        let mut values = vec![0u32; self.len];
        if values.is_empty() {
            return Ok(values);
        }
        let byte_len = i32::try_from(self.len * 4).map_err(|_| ComputeError::BufferTooLarge)?;
        let gl = &self.device.gl;
        self.device.drain_gl_errors()?;
        unsafe {
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, Some(self.id));
            let ptr =
                gl.map_buffer_range(glow::ATOMIC_COUNTER_BUFFER, 0, byte_len, glow::MAP_READ_BIT);
            let error = gl.get_error();
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, None);
            if error != glow::NO_ERROR {
                return Err(self.device.gl_error(error));
            }
            if ptr.is_null() {
                return Err(ComputeError::MapFailed(error));
            }
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, Some(self.id));
            let src = std::slice::from_raw_parts(ptr.cast::<u32>(), self.len);
            values.copy_from_slice(src);
            gl.unmap_buffer(glow::ATOMIC_COUNTER_BUFFER);
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, None);
        }
        Ok(values)
    }

    /// Resets every counter to zero.
    pub fn reset(&mut self) -> Result<()> {
        self.clear(0)
    }

    /// Sets every counter to `value`.
    pub fn clear(&mut self, value: u32) -> Result<()> {
        self.write(&vec![value; self.len])
    }

    /// Replaces the counter values; `values` must contain exactly [`len`](Self::len) entries.
    pub fn write(&mut self, values: &[u32]) -> Result<()> {
        if values.len() != self.len {
            return Err(ComputeError::OutOfBounds {
                offset: 0,
                len: values.len(),
                capacity: self.len,
            });
        }
        if values.is_empty() {
            return Ok(());
        }
        let bytes = bytemuck::cast_slice(values);
        let gl = &self.device.gl;
        self.device.drain_gl_errors()?;
        unsafe {
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, Some(self.id));
            gl.buffer_sub_data_u8_slice(glow::ATOMIC_COUNTER_BUFFER, 0, bytes);
            let error = gl.get_error();
            gl.bind_buffer(glow::ATOMIC_COUNTER_BUFFER, None);
            if error != glow::NO_ERROR {
                return Err(self.device.gl_error(error));
            }
        }
        Ok(())
    }

    /// Returns an error if debug labeling is unsupported or the GL call fails.
    pub fn set_label(&self, label: &str) -> Result<()> {
        crate::device::set_object_label(&self.device, glow::BUFFER, self.id.0.get(), label)
    }
}

impl Drop for AtomicCounterBuffer {
    fn drop(&mut self) {
        if !self.device.context_lost.get() {
            unsafe { self.device.gl.delete_buffer(self.id) }
        }
    }
}
