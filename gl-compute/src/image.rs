use glow::HasContext;

use crate::device::ComputeDevice;
use crate::error::{ComputeError, Result};
use glow::{PixelPackData, PixelUnpackData};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Internal pixel format for a storage image.
pub enum ImageFormat {
    /// Four 8-bit unsigned channels.
    Rgba8,
    /// One 32-bit unsigned red channel.
    R32ui,
    /// Four 32-bit floating-point channels.
    Rgba32f,
    /// Four 32-bit signed-integer channels.
    Rgba32i,
    /// Four 32-bit unsigned-integer channels.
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

    fn transfer_format(self) -> (u32, u32, usize) {
        match self {
            Self::Rgba8 => (glow::RGBA, glow::UNSIGNED_BYTE, 4),
            Self::R32ui => (glow::RED_INTEGER, glow::UNSIGNED_INT, 4),
            Self::Rgba32f => (glow::RGBA, glow::FLOAT, 16),
            Self::Rgba32i => (glow::RGBA_INTEGER, glow::INT, 16),
            Self::Rgba32ui => (glow::RGBA_INTEGER, glow::UNSIGNED_INT, 16),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// How a shader may access a bound storage image.
pub enum ImageAccess {
    /// Shader access is read-only.
    ReadOnly,
    /// Shader access is write-only.
    WriteOnly,
    /// Shader access is read/write.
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
    target: u32,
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
            target: glow::TEXTURE_2D,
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
            target: glow::TEXTURE_3D,
        })
    }

    /// Returns the image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }
    /// Returns the image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }
    /// Returns the image depth in pixels (always 1 for 2D images).
    pub fn depth(&self) -> u32 {
        self.depth
    }
    /// Returns the image's pixel format.
    pub fn format(&self) -> ImageFormat {
        self.format
    }

    /// Uploads the complete image from tightly packed, native-endian pixel bytes.
    pub fn upload(&self, pixels: &[u8]) -> Result<()> {
        let expected = self.byte_len()?;
        if pixels.len() != expected {
            return Err(ComputeError::ImageDataSizeMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        let (format, ty, _) = self.format.transfer_format();
        let gl = &self.device.gl;
        self.device.drain_gl_errors()?;
        unsafe {
            gl.memory_barrier(glow::TEXTURE_UPDATE_BARRIER_BIT);
            gl.bind_texture(self.target, Some(self.id));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            if self.target == glow::TEXTURE_2D {
                gl.tex_sub_image_2d(
                    self.target,
                    0,
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    format,
                    ty,
                    PixelUnpackData::Slice(Some(pixels)),
                );
            } else {
                gl.tex_sub_image_3d(
                    self.target,
                    0,
                    0,
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    self.depth as i32,
                    format,
                    ty,
                    PixelUnpackData::Slice(Some(pixels)),
                );
            }
            let error = gl.get_error();
            gl.bind_texture(self.target, None);
            if error != glow::NO_ERROR {
                return Err(self.device.gl_error(error));
            }
        }
        Ok(())
    }

    /// Downloads the complete image as tightly packed, native-endian pixel bytes.
    pub fn download(&self) -> Result<Vec<u8>> {
        let (format, ty, bytes_per_pixel) = self.format.transfer_format();
        let mut pixels = vec![0; self.byte_len()?];
        if pixels.is_empty() {
            return Ok(pixels);
        }

        self.device.drain_gl_errors()?;
        let gl = &self.device.gl;
        unsafe {
            gl.memory_barrier(
                glow::SHADER_IMAGE_ACCESS_BARRIER_BIT | glow::FRAMEBUFFER_BARRIER_BIT,
            );
        }
        let framebuffer = unsafe {
            match gl.create_framebuffer() {
                Ok(framebuffer) => framebuffer,
                Err(error) => {
                    self.device.drain_gl_errors()?;
                    return Err(ComputeError::GlError(error));
                }
            }
        };
        let result = unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_buffer(glow::COLOR_ATTACHMENT0);

            let mut result = Ok(());
            for layer in 0..self.depth {
                if self.target == glow::TEXTURE_2D {
                    gl.framebuffer_texture_2d(
                        glow::FRAMEBUFFER,
                        glow::COLOR_ATTACHMENT0,
                        self.target,
                        Some(self.id),
                        0,
                    );
                } else {
                    gl.framebuffer_texture_layer(
                        glow::FRAMEBUFFER,
                        glow::COLOR_ATTACHMENT0,
                        Some(self.id),
                        0,
                        layer as i32,
                    );
                }

                let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
                let error = gl.get_error();
                if error != glow::NO_ERROR {
                    result = Err(self.device.gl_error(error));
                    break;
                }
                if status != glow::FRAMEBUFFER_COMPLETE {
                    result = Err(ComputeError::GlError(format!(
                        "image readback framebuffer is incomplete ({status:#x})"
                    )));
                    break;
                }
                let start =
                    layer as usize * self.width as usize * self.height as usize * bytes_per_pixel;
                let end = start + self.width as usize * self.height as usize * bytes_per_pixel;
                gl.read_pixels(
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    format,
                    ty,
                    PixelPackData::Slice(Some(&mut pixels[start..end])),
                );
                let error = gl.get_error();
                if error != glow::NO_ERROR {
                    result = Err(self.device.gl_error(error));
                    break;
                }
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.delete_framebuffer(framebuffer);
            result
        };
        result?;
        Ok(pixels)
    }

    /// Copies all pixels from another image with matching dimensions and format.
    ///
    /// The copy is portable to GLES 3.1 but passes through a CPU readback.
    pub fn copy_from(&self, source: &StorageImage) -> Result<()> {
        if !std::rc::Rc::ptr_eq(&self.device.gl, &source.device.gl) {
            return Err(ComputeError::DeviceMismatch);
        }
        if self.width != source.width
            || self.height != source.height
            || self.depth != source.depth
            || self.target != source.target
            || self.format != source.format
        {
            return Err(ComputeError::ImageMismatch);
        }
        self.upload(&source.download()?)
    }

    /// Fills the complete image with one pixel value.
    pub fn clear(&self, pixel: &[u8]) -> Result<()> {
        let pixel_size = self.format.transfer_format().2;
        if pixel.len() != pixel_size {
            return Err(ComputeError::ImageDataSizeMismatch {
                expected: pixel_size,
                actual: pixel.len(),
            });
        }
        let mut pixels = vec![0; self.byte_len()?];
        for chunk in pixels.chunks_exact_mut(pixel_size) {
            chunk.copy_from_slice(pixel);
        }
        self.upload(&pixels)
    }

    /// Clears the complete image to zero bytes.
    pub fn reset(&self) -> Result<()> {
        let zero = vec![0; self.format.transfer_format().2];
        self.clear(&zero)
    }

    fn byte_len(&self) -> Result<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|pixels| pixels.checked_mul(self.depth as usize))
            .and_then(|pixels| pixels.checked_mul(self.format.transfer_format().2))
            .ok_or(ComputeError::BufferTooLarge)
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
