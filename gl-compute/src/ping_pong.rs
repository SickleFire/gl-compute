use crate::Buffer;
use crate::BufferUsage;
use crate::ComputeError;
use crate::GpuPod;

/// A pair of equally sized read/write buffers for alternating dispatch passes.
pub struct PingPong<T: GpuPod> {
    buffers: [Buffer<T>; 2],
    front: usize, // index of the buffer currently holding "current" data
}

impl<T: GpuPod> PingPong<T> {
    /// Creates a ping-pong pair from two same-device, same-length buffers.
    pub fn new(a: Buffer<T>, b: Buffer<T>) -> Result<Self, ComputeError> {
        if !std::rc::Rc::ptr_eq(&a.device.gl, &b.device.gl) {
            return Err(ComputeError::DeviceMismatch);
        }
        if a.usage != BufferUsage::ReadWrite || b.usage != BufferUsage::ReadWrite {
            for b in [&a, &b] {
                if b.usage != BufferUsage::ReadWrite {
                    return Err(ComputeError::BufferInvalidUsage {
                        usage: format!("{:?}", b.usage),
                    });
                }
            }
        }
        if a.len() != b.len() {
            return Err(ComputeError::BufferLengthMismatch {
                front: a.len(),
                back: b.len(),
            });
        }
        Ok(Self {
            buffers: [a, b],
            front: 0,
        })
    }

    /// Returns the buffer currently designated as the front buffer.
    pub fn front(&self) -> &Buffer<T> {
        &self.buffers[self.front]
    }

    /// Returns the buffer not currently designated as the front buffer.
    pub fn back(&self) -> &Buffer<T> {
        &self.buffers[self.front ^ 1]
    }

    /// Writes elements into the front buffer at an element offset.
    ///
    /// Returns an error if the requested range is out of bounds or the GL
    /// operation fails.
    pub fn write_front(&mut self, offset: usize, data: &[T]) -> Result<(), ComputeError> {
        self.buffers[self.front].write(offset, data)
    }

    /// Writes elements into the back buffer at an element offset.
    ///
    /// Returns an error if the requested range is out of bounds or the GL
    /// operation fails.
    pub fn write_back(&mut self, offset: usize, data: &[T]) -> Result<(), ComputeError> {
        self.buffers[self.front ^ 1].write(offset, data)
    }

    /// Replaces every element in the front buffer with `value`.
    pub fn clear_front(&mut self, value: T) -> Result<(), ComputeError> {
        self.buffers[self.front].clear(value)
    }

    /// Replaces every element in the back buffer with `value`.
    pub fn clear_back(&mut self, value: T) -> Result<(), ComputeError> {
        self.buffers[self.front ^ 1].clear(value)
    }

    /// Exchanges the front and back buffers.
    pub fn swap(&mut self) {
        self.front ^= 1
    }
}
