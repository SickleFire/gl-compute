use crate::Buffer;
use crate::BufferUsage;
use crate::ComputeError;
use crate::GpuPod;
pub struct PingPong<T: GpuPod> {
    buffers: [Buffer<T>; 2],
    front: usize, // index of the buffer currently holding "current" data
}

impl<T: GpuPod> PingPong<T> {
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

    pub fn front(&self) -> &Buffer<T> {
        &self.buffers[self.front]
    }

    pub fn back(&self) -> &Buffer<T> {
        &self.buffers[self.front ^ 1]
    }

    pub fn swap(&mut self) {
        self.front ^= 1
    }
}
