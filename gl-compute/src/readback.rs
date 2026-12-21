use crate::buffer::{gl_size, Buffer, GpuPod};
use crate::device::ComputeDevice;
use crate::error::{ComputeError, Result};
use glow::HasContext;

/// An owned GPU snapshot that can be polled or waited on before reading its data.
///
/// The transfer is queued when this value is created. Call [`flush`](Self::flush)
/// before polling if the queued commands need to be submitted to the driver.
/// A buffer-update memory barrier is issued before the copy so preceding shader
/// writes are visible to the transfer. It is thread-confined and its context
/// must be current during operations and when the readback is dropped.
pub struct Readback<T: GpuPod> {
    device: ComputeDevice,
    buffer: Option<glow::Buffer>,
    fence: Option<glow::Fence>,
    len: usize,
    result: Option<Vec<T>>,
}

impl<T: GpuPod> Readback<T> {
    pub(crate) fn new(source: &Buffer<T>, offset: usize, len: usize) -> Result<Self> {
        if offset.checked_add(len).is_none_or(|end| end > source.len) {
            return Err(ComputeError::OutOfBounds {
                offset,
                len,
                capacity: source.len,
            });
        }

        if len == 0 {
            return Ok(Self {
                device: source.device.clone(),
                buffer: None,
                fence: None,
                len,
                result: Some(Vec::new()),
            });
        }

        let src_offset = gl_size::<T>(offset)?;
        let byte_len = gl_size::<T>(len)?;
        let gl = &source.device.gl;
        source.device.drain_gl_errors()?;

        let staging = match unsafe { gl.create_buffer() } {
            Ok(staging) => staging,
            Err(error) => {
                source.device.drain_gl_errors()?;
                return Err(ComputeError::GlError(error));
            }
        };
        unsafe {
            gl.bind_buffer(glow::COPY_READ_BUFFER, Some(source.id));
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(staging));
            gl.buffer_data_size(glow::COPY_WRITE_BUFFER, byte_len, glow::STREAM_READ);
            gl.memory_barrier(glow::BUFFER_UPDATE_BARRIER_BIT);
            gl.copy_buffer_sub_data(
                glow::COPY_READ_BUFFER,
                glow::COPY_WRITE_BUFFER,
                src_offset,
                0,
                byte_len,
            );
            let error = gl.get_error();
            gl.bind_buffer(glow::COPY_READ_BUFFER, None);
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);

            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(source.device.gl_error(error));
                }
                gl.delete_buffer(staging);
                return Err(source.device.gl_error(error));
            }
        }

        let fence = match unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) } {
            Ok(fence) => fence,
            Err(error) => {
                unsafe { gl.delete_buffer(staging) };
                let gl_error = unsafe { gl.get_error() };
                return Err(if gl_error == glow::NO_ERROR {
                    ComputeError::GlError(error)
                } else {
                    source.device.gl_error(gl_error)
                });
            }
        };

        Ok(Self {
            device: source.device.clone(),
            buffer: Some(staging),
            fence: Some(fence),
            len,
            result: None,
        })
    }

    /// Flushes queued commands so the readback transfer can make progress.
    ///
    /// Returns an error if OpenGL reports a context loss or another GL error.
    pub fn flush(&self) -> Result<()> {
        self.device.drain_gl_errors()?;
        unsafe {
            self.device.gl.flush();
            let error = self.device.gl.get_error();
            if error == glow::NO_ERROR {
                Ok(())
            } else {
                Err(self.device.gl_error(error))
            }
        }
    }

    /// Returns the data if the transfer has completed, or `None` without blocking.
    ///
    /// This does not flush the command stream. Call [`flush`](Self::flush) first
    /// when required by the application's submission strategy.
    pub fn try_wait(&mut self) -> Result<Option<&[T]>> {
        self.device.drain_gl_errors()?;
        if self.result.is_none() && self.poll(0)? {
            self.read_staging()?;
        }
        Ok(self.result.as_deref())
    }

    /// Flushes queued commands and blocks until the data is available.
    pub fn wait(&mut self) -> Result<&[T]> {
        self.flush()?;
        while self.result.is_none() {
            if self.poll(i32::MAX)? {
                self.read_staging()?;
            }
        }
        self.result
            .as_deref()
            .ok_or_else(|| ComputeError::GlError("completed readback has no data".to_owned()))
    }

    fn poll(&self, timeout_ns: i32) -> Result<bool> {
        self.device.drain_gl_errors()?;
        let Some(fence) = self.fence else {
            return Ok(true);
        };
        let status = unsafe { self.device.gl.client_wait_sync(fence, 0, timeout_ns) };
        match status {
            glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => Ok(true),
            glow::TIMEOUT_EXPIRED => Ok(false),
            glow::WAIT_FAILED => {
                let error = unsafe { self.device.gl.get_error() };
                if error == glow::NO_ERROR {
                    Err(ComputeError::GlError(
                        "glClientWaitSync failed (GL_WAIT_FAILED)".to_owned(),
                    ))
                } else {
                    Err(self.device.gl_error(error))
                }
            }
            _ => Err(ComputeError::GlError(format!(
                "glClientWaitSync returned unexpected status {status:#x}"
            ))),
        }
    }

    fn read_staging(&mut self) -> Result<()> {
        if self.result.is_some() {
            return Ok(());
        }
        let staging = self
            .buffer
            .expect("non-empty readback has a staging buffer");
        let byte_len = gl_size::<T>(self.len)?;
        let gl = &self.device.gl;
        self.device.drain_gl_errors()?;

        let ptr = unsafe {
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(staging));
            let ptr = gl.map_buffer_range(glow::COPY_WRITE_BUFFER, 0, byte_len, glow::MAP_READ_BIT);
            let error = gl.get_error();
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);

            if ptr.is_null() || error != glow::NO_ERROR {
                if !ptr.is_null() {
                    gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(staging));
                    gl.unmap_buffer(glow::COPY_WRITE_BUFFER);
                    gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
                }
                return Err(if error == glow::NO_ERROR {
                    ComputeError::MapFailed(error)
                } else {
                    self.device.gl_error(error)
                });
            }
            ptr.cast::<T>()
        };

        // SAFETY: the completed transfer initialized `len` elements in the mapped staging buffer.
        let values = unsafe { std::slice::from_raw_parts(ptr, self.len) }.to_vec();
        unsafe {
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(staging));
            gl.unmap_buffer(glow::COPY_WRITE_BUFFER);
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
        }

        if let Some(fence) = self.fence.take() {
            unsafe { gl.delete_sync(fence) };
        }
        self.result = Some(values);
        Ok(())
    }
}

impl<T: GpuPod> Drop for Readback<T> {
    fn drop(&mut self) {
        if self.device.context_lost.get() {
            return;
        }
        unsafe {
            if let Some(fence) = self.fence.take() {
                self.device.gl.delete_sync(fence);
            }
            if let Some(buffer) = self.buffer.take() {
                self.device.gl.delete_buffer(buffer);
            }
        }
    }
}
