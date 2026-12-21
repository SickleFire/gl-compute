use glow::HasContext;

use crate::device::ComputeDevice;
use crate::error::{ComputeError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Rgba8,
    R32ui,
    Rgba32f,
    Rgba32i,
    Rgba32ui,
}

impl ImageFormat {
    pub(crate) fn internal_format(self) -> u32 {
        match self {
            Self::Rgba8 => glow::RGBA8,
            Self::R32ui => glow::R32UI,
            Self::Rgba32f => glow::RGBA32F,
            Self::Rgba32i => glow::RGBA32I,
            Self::Rgba32ui => glow::RGBA32UI,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAccess {
    ReadOnly,
    WriteOnly,
    ReadWrite,
}

impl ImageAccess {
    pub(crate) fn to_gl(self) -> u32 {
        match self {
            Self::ReadOnly => glow::READ_ONLY,
            Self::WriteOnly => glow::WRITE_ONLY,
            Self::ReadWrite => glow::READ_WRITE,
        }
    }
}

/// A GPU storage image owned by its [`ComputeDevice`](crate::ComputeDevice).
///
/// Its context must be current during all operations and when the image is dropped.
pub struct StorageImage {
    pub(crate) device: ComputeDevice,
    pub(crate) id: glow::Texture,
    pub(crate) format: ImageFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
}

impl StorageImage {
    pub(crate) fn from_2d(
        device: ComputeDevice,
        width: u32,
        height: u32,
        format: ImageFormat,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidImageDimensions);
        }
        let width_i32 = i32::try_from(width).map_err(|_| ComputeError::BufferTooLarge)?;
        let height_i32 = i32::try_from(height).map_err(|_| ComputeError::BufferTooLarge)?;
        let gl = &device.gl;
        device.drain_gl_errors()?;
        let id;
        unsafe {
            id = match gl.create_texture() {
                Ok(id) => id,
                Err(error) => {
                    device.drain_gl_errors()?;
                    return Err(ComputeError::GlError(error));
                }
            };
            gl.bind_texture(glow::TEXTURE_2D, Some(id));
            gl.tex_storage_2d(
                glow::TEXTURE_2D,
                1,
                format.internal_format(),
                width_i32,
                height_i32,
            );
            let error = gl.get_error();
            gl.bind_texture(glow::TEXTURE_2D, None);
            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(device.gl_error(error));
                }
                gl.delete_texture(id);
                return Err(ComputeError::AllocationFailed(error));
            }
        }
        Ok(Self {
            device,
            id,
            format,
            width,
            height,
            depth: 1,
        })
    }

    pub(crate) fn from_3d(
        device: ComputeDevice,
        width: u32,
        height: u32,
        depth: u32,
        format: ImageFormat,
    ) -> Result<Self> {
        if width == 0 || height == 0 || depth == 0 {
            return Err(ComputeError::InvalidImageDimensions);
        }
        let width_i32 = i32::try_from(width).map_err(|_| ComputeError::BufferTooLarge)?;
        let height_i32 = i32::try_from(height).map_err(|_| ComputeError::BufferTooLarge)?;
        let depth_i32 = i32::try_from(depth).map_err(|_| ComputeError::BufferTooLarge)?;
        let gl = &device.gl;
        device.drain_gl_errors()?;
        let id;
        unsafe {
            id = match gl.create_texture() {
                Ok(id) => id,
                Err(error) => {
                    device.drain_gl_errors()?;
                    return Err(ComputeError::GlError(error));
                }
            };
            gl.bind_texture(glow::TEXTURE_3D, Some(id));
            gl.tex_storage_3d(
                glow::TEXTURE_3D,
                1,
                format.internal_format(),
                width_i32,
                height_i32,
                depth_i32,
            );
            let error = gl.get_error();
            gl.bind_texture(glow::TEXTURE_3D, None);
            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(device.gl_error(error));
                }
                gl.delete_texture(id);
                return Err(ComputeError::AllocationFailed(error));
            }
        }
        Ok(Self {
            device,
            id,
            format,
            width,
            height,
            depth,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn depth(&self) -> u32 {
        self.depth
    }
    pub fn format(&self) -> ImageFormat {
        self.format
    }

    /// Returns an error if debug labeling is unsupported or the GL call fails.
    pub fn set_label(&self, label: &str) -> Result<()> {
        crate::device::set_object_label(&self.device, glow::TEXTURE, self.id.0.get(), label)
    }
}

impl Drop for StorageImage {
    fn drop(&mut self) {
        if !self.device.context_lost.get() {
            unsafe { self.device.gl.delete_texture(self.id) }
        }
    }
}
