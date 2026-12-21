use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::atomic::AtomicCounterBuffer;
use crate::buffer::{Buffer, GpuPod};
use crate::device::ComputeDevice;
use crate::error::Result;
use crate::image::{ImageAccess, StorageImage};
use crate::shader_source::{format_diagnostics, ProcessedShader};
use crate::ComputeError;
use bitflags::bitflags;
use glow::{HasContext, UniformLocation, COMPUTE_SHADER};

/// Source of unique kernel ids. GL program names are recycled after deletion,
/// so they can't be used to tell kernels apart over time.
static NEXT_KERNEL_ID: AtomicU64 = AtomicU64::new(1);

bitflags! {
    /// Flags wrapping `glMemoryBarrier` bitmasks.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Barrier: u32 {
        const SHADER_STORAGE = glow::SHADER_STORAGE_BARRIER_BIT;
        const UNIFORM = glow::UNIFORM_BARRIER_BIT;
        const BUFFER_UPDATE = glow::BUFFER_UPDATE_BARRIER_BIT;
        const COMMAND = glow::COMMAND_BARRIER_BIT;
        const ATOMIC_COUNTER = glow::ATOMIC_COUNTER_BARRIER_BIT;
        const TEXTURE_FETCH = glow::TEXTURE_FETCH_BARRIER_BIT;
        const SHADER_IMAGE = glow::SHADER_IMAGE_ACCESS_BARRIER_BIT;
        const ALL = glow::ALL_BARRIER_BITS;
    }
}

/// Supported scalar/vector uniform values for `set_uniform`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum UniformValue {
    Float(f32),
    Int(i32),
    Uint(u32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    IVec2([i32; 2]),
    IVec3([i32; 3]),
    IVec4([i32; 4]),
    UVec2([u32; 2]),
    UVec3([u32; 3]),
    UVec4([u32; 4]),
    Bool(bool),
    Mat4([f32; 16]), // column-major
}

macro_rules! uniform_from {
    ($($ty:ty => $variant:ident),* $(,)?) => {
        $(impl From<$ty> for UniformValue {
            fn from(v: $ty) -> Self { Self::$variant(v) }
        })*
    };
}

uniform_from! {
    [i32; 2] => IVec2, [i32; 3] => IVec3, [i32; 4] => IVec4,
    [u32; 2] => UVec2, [u32; 3] => UVec3, [u32; 4] => UVec4,
    bool => Bool, [f32; 16] => Mat4,
}

impl From<f32> for UniformValue {
    fn from(v: f32) -> Self {
        Self::Float(v)
    }
}
impl From<i32> for UniformValue {
    fn from(v: i32) -> Self {
        Self::Int(v)
    }
}
impl From<u32> for UniformValue {
    fn from(v: u32) -> Self {
        Self::Uint(v)
    }
}
impl From<[f32; 4]> for UniformValue {
    fn from(v: [f32; 4]) -> Self {
        Self::Vec4(v)
    }
}
impl From<[f32; 2]> for UniformValue {
    fn from(v: [f32; 2]) -> Self {
        Self::Vec2(v)
    }
}
impl From<[f32; 3]> for UniformValue {
    fn from(v: [f32; 3]) -> Self {
        Self::Vec3(v)
    }
}

/// A Rust type that maps onto a GLSL uniform type.
///
/// Used by [`Kernel::uniform`] to check a handle's type against the shader
/// when the handle is created, rather than when it is first set.
pub trait UniformType: Into<UniformValue> {
    /// A representative value, used only to check compatibility with the
    /// shader's declared type.
    #[doc(hidden)]
    fn probe() -> UniformValue;
}

macro_rules! uniform_type {
    ($($ty:ty => $probe:expr),* $(,)?) => {
        $(impl UniformType for $ty {
            fn probe() -> UniformValue { $probe }
        })*
    };
}

uniform_type! {
    f32 => UniformValue::Float(0.0),
    i32 => UniformValue::Int(0),
    u32 => UniformValue::Uint(0),
    bool => UniformValue::Bool(false),
    [f32; 2] => UniformValue::Vec2([0.0; 2]),
    [f32; 3] => UniformValue::Vec3([0.0; 3]),
    [f32; 4] => UniformValue::Vec4([0.0; 4]),
    [i32; 2] => UniformValue::IVec2([0; 2]),
    [i32; 3] => UniformValue::IVec3([0; 3]),
    [i32; 4] => UniformValue::IVec4([0; 4]),
    [u32; 2] => UniformValue::UVec2([0; 2]),
    [u32; 3] => UniformValue::UVec3([0; 3]),
    [u32; 4] => UniformValue::UVec4([0; 4]),
    [f32; 16] => UniformValue::Mat4([0.0; 16]),
}

/// A strongly-typed, pre-cached uniform location handle, tied to the kernel that created it.
pub struct Uniform<T> {
    pub(crate) location: UniformLocation,
    /// Unique id of the creating kernel (not the GL program name, which GL may reuse).
    pub(crate) kernel_id: u64,
    pub(crate) name: Rc<str>,
    // fn() -> T: no Send/Sync/drop-check implications from T
    _marker: PhantomData<fn() -> T>,
}

// Manual impls: derive would add a `T: Clone` / `T: Debug` bound.
impl<T> Clone for Uniform<T> {
    fn clone(&self) -> Self {
        Self {
            location: self.location,
            kernel_id: self.kernel_id,
            name: Rc::clone(&self.name),
            _marker: PhantomData,
        }
    }
}

impl<T> std::fmt::Debug for Uniform<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Uniform").field("name", &self.name).finish()
    }
}

pub trait IntoUniform<T: Into<UniformValue>> {
    /// Name used for diagnostics and type lookup.
    fn name(&self) -> &str;
    fn resolve(&self, kernel: &Kernel) -> Result<UniformLocation>;
    fn is_present(&self, kernel: &Kernel) -> bool;
}

impl<T: Into<UniformValue>> IntoUniform<T> for &str {
    fn name(&self) -> &str {
        self
    }

    fn resolve(&self, kernel: &Kernel) -> Result<UniformLocation> {
        kernel
            .uniform_location(self)
            .ok_or_else(|| ComputeError::UniformNotFound {
                name: (*self).to_string(),
            })
    }

    fn is_present(&self, kernel: &Kernel) -> bool {
        kernel.has_uniform(self)
    }
}

impl<T: Into<UniformValue>> IntoUniform<T> for String {
    fn name(&self) -> &str {
        self
    }

    fn resolve(&self, kernel: &Kernel) -> Result<UniformLocation> {
        kernel
            .uniform_location(self)
            .ok_or_else(|| ComputeError::UniformNotFound { name: self.clone() })
    }

    fn is_present(&self, kernel: &Kernel) -> bool {
        kernel.has_uniform(self)
    }
}

impl<T: Into<UniformValue>> IntoUniform<T> for Uniform<T> {
    fn name(&self) -> &str {
        &self.name
    }

    fn resolve(&self, kernel: &Kernel) -> Result<UniformLocation> {
        if self.kernel_id != kernel.id {
            return Err(ComputeError::UniformKernelMismatch {
                name: self.name.to_string(),
            });
        }
        Ok(self.location)
    }

    fn is_present(&self, kernel: &Kernel) -> bool {
        self.kernel_id == kernel.id
    }
}

impl<T: Into<UniformValue>> IntoUniform<T> for &Uniform<T> {
    fn name(&self) -> &str {
        &self.name
    }

    fn resolve(&self, kernel: &Kernel) -> Result<UniformLocation> {
        (**self).resolve(kernel)
    }

    fn is_present(&self, kernel: &Kernel) -> bool {
        (**self).is_present(kernel)
    }
}

/// A linked compute program owned by its [`ComputeDevice`](crate::ComputeDevice).
///
/// Its context must be current during all operations and when the kernel is dropped.
pub struct Kernel {
    pub(crate) device: ComputeDevice,
    pub(crate) program: glow::Program,
    /// Unique for the lifetime of the process; see [`NEXT_KERNEL_ID`].
    pub(crate) id: u64,
    uniforms: RefCell<HashMap<String, Option<UniformLocation>>>,
    uniform_types: HashMap<String, u32>,
    uniform_array_sizes: HashMap<String, usize>,
    uniform_blocks: HashMap<String, UniformBlockMetadata>,
    metadata: KernelMetadata,
    local_size: [u32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Reflection data cached when a kernel is linked.
pub struct KernelMetadata {
    /// Local workgroup size as X, Y, Z dimensions.
    pub local_size: [u32; 3],
    /// Reflected default-block uniforms.
    pub uniforms: Vec<UniformMetadata>,
    /// Reflected uniform blocks.
    pub uniform_blocks: Vec<UniformBlockMetadata>,
}

/// Name, GLSL type, and active array length of a default-block uniform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformMetadata {
    pub name: String,
    pub glsl_type: String,
    pub array_size: usize,
}

/// Reflected std140 uniform block layout summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformBlockMetadata {
    pub name: String,
    pub binding: u32,
    pub byte_size: usize,
}

/// Rust value types supported by [`DispatchBuilder::set_uniform_array`].
pub trait UniformArrayValue: Copy + Into<UniformValue> {
    #[doc(hidden)]
    fn glsl_type() -> u32;

    #[doc(hidden)]
    fn upload(gl: &glow::Context, location: &UniformLocation, values: &[Self]);
}

macro_rules! uniform_array_scalar {
    ($ty:ty, $glsl:expr, $method:ident) => {
        impl UniformArrayValue for $ty {
            fn glsl_type() -> u32 {
                $glsl
            }

            fn upload(gl: &glow::Context, location: &UniformLocation, values: &[Self]) {
                unsafe { gl.$method(Some(location), values) }
            }
        }
    };
}

uniform_array_scalar!(f32, glow::FLOAT, uniform_1_f32_slice);
uniform_array_scalar!(i32, glow::INT, uniform_1_i32_slice);
uniform_array_scalar!(u32, glow::UNSIGNED_INT, uniform_1_u32_slice);

macro_rules! uniform_array_vector {
    ($ty:ty, $glsl:expr, $method:ident) => {
        impl UniformArrayValue for $ty {
            fn glsl_type() -> u32 {
                $glsl
            }

            fn upload(gl: &glow::Context, location: &UniformLocation, values: &[Self]) {
                let flattened: Vec<_> = values
                    .iter()
                    .flat_map(|value| value.iter().copied())
                    .collect();
                unsafe { gl.$method(Some(location), &flattened) }
            }
        }
    };
}

uniform_array_vector!([f32; 2], glow::FLOAT_VEC2, uniform_2_f32_slice);
uniform_array_vector!([f32; 3], glow::FLOAT_VEC3, uniform_3_f32_slice);
uniform_array_vector!([f32; 4], glow::FLOAT_VEC4, uniform_4_f32_slice);
uniform_array_vector!([i32; 2], glow::INT_VEC2, uniform_2_i32_slice);
uniform_array_vector!([i32; 3], glow::INT_VEC3, uniform_3_i32_slice);
uniform_array_vector!([i32; 4], glow::INT_VEC4, uniform_4_i32_slice);
uniform_array_vector!([u32; 2], glow::UNSIGNED_INT_VEC2, uniform_2_u32_slice);
uniform_array_vector!([u32; 3], glow::UNSIGNED_INT_VEC3, uniform_3_u32_slice);
uniform_array_vector!([u32; 4], glow::UNSIGNED_INT_VEC4, uniform_4_u32_slice);

impl UniformArrayValue for bool {
    fn glsl_type() -> u32 {
        glow::BOOL
    }

    fn upload(gl: &glow::Context, location: &UniformLocation, values: &[Self]) {
        let values: Vec<_> = values.iter().map(|value| i32::from(*value)).collect();
        unsafe { gl.uniform_1_i32_slice(Some(location), &values) }
    }
}

impl Kernel {
    /// Returns the shader's local workgroup size as X, Y, Z dimensions.
    pub fn local_size(&self) -> [u32; 3] {
        self.local_size
    }

    /// Returns cached uniform and uniform-block reflection for this program.
    pub fn metadata(&self) -> &KernelMetadata {
        &self.metadata
    }

    /// Look up and cache a uniform location by name at kernel initialization time.
    /// This catches typos, inactive uniforms and type mismatches (e.g. `f32` for a
    /// `vec3`) immediately, instead of when the uniform is first set.
    pub fn uniform<T: UniformType>(&self, name: &str) -> Result<Uniform<T>> {
        self.device.drain_gl_errors()?;
        let location = self.uniform_location(name);
        self.device.drain_gl_errors()?;
        let location = location.ok_or_else(|| ComputeError::UniformNotFound {
            name: name.to_string(),
        })?;

        if let Some(&ty) = self.uniform_types.get(name) {
            if coerce_uniform(ty, T::probe()).is_none() {
                return Err(ComputeError::UniformTypeMismatch {
                    name: name.to_string(),
                });
            }
        }

        Ok(Uniform {
            location,
            kernel_id: self.id,
            name: Rc::from(name),
            _marker: PhantomData,
        })
    }

    ///Return uniform location
    pub(crate) fn uniform_location(&self, name: &str) -> Option<UniformLocation> {
        let cached = self.uniforms.borrow().get(name).copied();
        if let Some(loc) = cached {
            return loc;
        }
        let loc = unsafe { self.device.gl.get_uniform_location(self.program, name) };
        self.uniforms.borrow_mut().insert(name.to_owned(), loc);
        loc
    }

    /// Check if name has uniform
    pub fn has_uniform(&self, name: &str) -> bool {
        self.uniform_location(name).is_some()
    }

    /// Starts configuring buffer bindings, uniforms, and dispatch dimensions.
    ///
    /// Builder methods never panic and never return errors themselves. The first
    /// problem (device mismatch, bad binding index, unknown uniform, wrong uniform
    /// type) is recorded, later configuration is skipped, and the error is returned
    /// by the `run_*` call that finishes the chain.
    pub fn dispatch(&self) -> DispatchBuilder<'_> {
        DispatchBuilder {
            kernel: self,
            barrier: Barrier::SHADER_STORAGE
                | Barrier::BUFFER_UPDATE
                | Barrier::ATOMIC_COUNTER
                | Barrier::SHADER_IMAGE
                | Barrier::TEXTURE_FETCH
                | Barrier::COMMAND,
            error: None,
        }
    }

    ///Start from glsl source
    pub(crate) fn from_glsl(device: ComputeDevice, processed: ProcessedShader) -> Result<Kernel> {
        let gl = &device.gl;
        device.drain_gl_errors()?;
        let glsl_source = &processed.source;
        unsafe {
            let shader = match gl.create_shader(COMPUTE_SHADER) {
                Ok(shader) => shader,
                Err(error) => {
                    device.drain_gl_errors()?;
                    return Err(ComputeError::GlError(error));
                }
            };
            gl.shader_source(shader, glsl_source);
            gl.compile_shader(shader);
            let error = gl.get_error();
            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(device.gl_error(error));
                }
                gl.delete_shader(shader);
                return Err(device.gl_error(error));
            }

            if !gl.get_shader_compile_status(shader) {
                let log = format_diagnostics(&gl.get_shader_info_log(shader), &processed.files);
                gl.delete_shader(shader);
                return Err(ComputeError::ShaderCompile(log));
            }

            let program = match gl.create_program() {
                Ok(p) => p,
                Err(e) => {
                    gl.delete_shader(shader);
                    let error = gl.get_error();
                    return Err(if error == glow::NO_ERROR {
                        ComputeError::GlError(e)
                    } else {
                        device.gl_error(error)
                    });
                }
            };

            gl.attach_shader(program, shader);
            gl.link_program(program);
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
            let error = gl.get_error();
            if error != glow::NO_ERROR {
                if error == glow::CONTEXT_LOST {
                    return Err(device.gl_error(error));
                }
                gl.delete_program(program);
                return Err(device.gl_error(error));
            }

            if !gl.get_program_link_status(program) {
                let log = format_diagnostics(&gl.get_program_info_log(program), &processed.files);
                gl.delete_program(program);
                return Err(ComputeError::ProgramLink(log));
            }

            let local_size = match read_local_size(program, glsl_source) {
                Some(size) if size.iter().all(|&n| n > 0) => size,
                _ => {
                    gl.delete_program(program);
                    return Err(ComputeError::ShaderCompile(
                        "could not determine the compute shader's local_size".to_owned(),
                    ));
                }
            };

            let mut uniform_types = HashMap::new();
            let mut uniform_array_sizes = HashMap::new();
            let mut uniforms = Vec::new();
            for i in 0..gl.get_active_uniforms(program) {
                if let Some(u) = gl.get_active_uniform(program, i) {
                    if gl
                        .get_active_uniforms_parameter(program, &[i], glow::UNIFORM_BLOCK_INDEX)
                        .first()
                        .is_some_and(|&index| index >= 0)
                    {
                        continue;
                    }
                    // Arrays are reported as "name[0]".
                    let name = u.name.strip_suffix("[0]").unwrap_or(&u.name).to_owned();
                    uniform_types.insert(name.clone(), u.utype);
                    uniform_array_sizes.insert(name.clone(), u.size.max(1) as usize);
                    uniforms.push(UniformMetadata {
                        name,
                        glsl_type: glsl_type_name(u.utype),
                        array_size: u.size.max(1) as usize,
                    });
                }
            }
            uniforms.sort_by(|a, b| a.name.cmp(&b.name));

            let mut uniform_blocks = HashMap::new();
            let block_count = gl
                .get_program_parameter_i32(program, glow::ACTIVE_UNIFORM_BLOCKS)
                .max(0);
            for index in 0..block_count as u32 {
                let name = gl.get_active_uniform_block_name(program, index);
                let binding = gl.get_active_uniform_block_parameter_i32(
                    program,
                    index,
                    glow::UNIFORM_BLOCK_BINDING,
                ) as u32;
                let byte_size = gl
                    .get_active_uniform_block_parameter_i32(
                        program,
                        index,
                        glow::UNIFORM_BLOCK_DATA_SIZE,
                    )
                    .max(0) as usize;
                uniform_blocks.insert(
                    name.clone(),
                    UniformBlockMetadata {
                        name,
                        binding,
                        byte_size,
                    },
                );
            }
            let mut block_metadata: Vec<_> = uniform_blocks.values().cloned().collect();
            block_metadata.sort_by(|a, b| a.name.cmp(&b.name));

            Ok(Self {
                device,
                program,
                id: NEXT_KERNEL_ID.fetch_add(1, Ordering::Relaxed),
                uniforms: RefCell::new(HashMap::new()),
                uniform_types,
                uniform_array_sizes,
                uniform_blocks,
                metadata: KernelMetadata {
                    local_size,
                    uniforms,
                    uniform_blocks: block_metadata,
                },
                local_size,
            })
        }
    }

    /// Names this buffer in debug messages and tools such as RenderDoc.
    /// Returns an error if debug labeling is unsupported or the GL call fails.
    pub fn set_label(&self, label: &str) -> Result<()> {
        crate::device::set_object_label(&self.device, glow::PROGRAM, self.program.0.get(), label)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if !self.device.context_lost.get() {
            unsafe {
                self.device.gl.delete_program(self.program);
            }
        }
    }
}

/// Reads the compute work group size of a linked program.
///
/// `glow` has no wrapper for `COMPUTE_WORK_GROUP_SIZE`, so this uses the raw `gl`
/// entry point when it has been loaded, and otherwise falls back to parsing
/// `local_size_x/y/z = N` out of the source.
fn read_local_size(program: glow::Program, source: &str) -> Option<[u32; 3]> {
    if gl::GetProgramiv::is_loaded() {
        let mut size = [0i32; 3];
        // SAFETY: `program` is a linked compute program and `size` has room for 3 ints.
        unsafe {
            gl::GetProgramiv(
                program.0.get(),
                gl::COMPUTE_WORK_GROUP_SIZE,
                size.as_mut_ptr(),
            );
        }
        if size.iter().all(|&n| n > 0) {
            return Some(size.map(|n| n as u32));
        }
    }
    parse_local_size(source)
}

/// Best-effort parse of `layout(local_size_x = N, ...)`. Specialization-constant
/// sizes (`local_size_x_id`) and sizes defined through macros aren't understood.
fn parse_local_size(source: &str) -> Option<[u32; 3]> {
    fn axis(source: &str, key: &str) -> Option<u32> {
        let mut rest = source;
        while let Some(i) = rest.find(key) {
            let after = rest[i + key.len()..].trim_start();
            if let Some(value) = after.strip_prefix('=') {
                let value = value.trim_start();
                let end = value
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(value.len());
                if let Ok(n) = value[..end].parse::<u32>() {
                    return Some(n);
                }
            }
            rest = &rest[i + key.len()..];
        }
        None
    }

    Some([
        axis(source, "local_size_x")?,
        axis(source, "local_size_y").unwrap_or(1),
        axis(source, "local_size_z").unwrap_or(1),
    ])
}

/// Builder for binding resources and dispatching a linked kernel.
pub struct DispatchBuilder<'a> {
    pub(crate) kernel: &'a Kernel,
    pub(crate) barrier: Barrier,
    /// First error recorded while configuring; returned by `run_*`.
    error: Option<ComputeError>,
}

impl<'a> DispatchBuilder<'a> {
    /// Remembers the first error only; later ones are usually consequences of it.
    fn record(&mut self, error: ComputeError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    /// The current program is global GL state, so bind it before every use.
    fn use_kernel_program(&self) {
        // SAFETY: `program` is a linked compute program on this context.
        unsafe {
            self.kernel.device.gl.use_program(Some(self.kernel.program));
        }
    }

    /// Binds a typed storage buffer to `binding` (`layout(binding = N)` in GLSL).
    ///
    /// Problems (the buffer belongs to a different device, or `binding` is not below
    /// the device's `max_shader_storage_buffer_bindings`) are recorded and returned
    /// by the `run_*` call that finishes the chain.
    ///
    /// Buffer bindings are global GL state: finish one dispatch chain
    /// before starting another.
    pub fn bind_buffer<T: GpuPod>(&mut self, binding: u32, buffer: &Buffer<T>) -> &mut Self {
        if self.error.is_some() {
            return self;
        }

        if !Rc::ptr_eq(&buffer.device.gl, &self.kernel.device.gl) {
            self.record(ComputeError::DeviceMismatch);
            return self;
        }

        let max = self.kernel.device.caps.max_shader_storage_buffer_bindings;
        if binding >= max {
            self.record(ComputeError::InvalidBinding { binding, max });
            return self;
        }

        // SAFETY: `buffer.id` is a live buffer on the same context.
        unsafe {
            self.kernel.device.gl.bind_buffer_base(
                glow::SHADER_STORAGE_BUFFER,
                binding,
                Some(buffer.id),
            );
        }
        self
    }

    /// Binds a subrange of a storage buffer. Offsets and lengths are measured
    /// in elements; the offset must satisfy the device's SSBO alignment limit.
    pub fn bind_buffer_range<T: GpuPod>(
        &mut self,
        binding: u32,
        buffer: &Buffer<T>,
        offset: usize,
        len: usize,
    ) -> &mut Self {
        if self.error.is_some() {
            return self;
        }
        if !Rc::ptr_eq(&buffer.device.gl, &self.kernel.device.gl) {
            self.record(ComputeError::DeviceMismatch);
            return self;
        }
        let max = self.kernel.device.caps.max_shader_storage_buffer_bindings;
        if binding >= max {
            self.record(ComputeError::InvalidBinding { binding, max });
            return self;
        }
        if len == 0 {
            self.record(ComputeError::InvalidBufferRange);
            return self;
        }
        if offset.checked_add(len).is_none_or(|end| end > buffer.len) {
            self.record(ComputeError::OutOfBounds {
                offset,
                len,
                capacity: buffer.len,
            });
            return self;
        }
        let byte_offset = match crate::buffer::gl_size::<T>(offset) {
            Ok(value) => value,
            Err(error) => {
                self.record(error);
                return self;
            }
        };
        let byte_size = match crate::buffer::gl_size::<T>(len) {
            Ok(value) => value,
            Err(error) => {
                self.record(error);
                return self;
            }
        };
        let alignment = self
            .kernel
            .device
            .caps
            .shader_storage_buffer_offset_alignment as usize;
        if alignment != 0 && byte_offset as usize % alignment != 0 {
            self.record(ComputeError::BufferRangeMisaligned {
                offset: byte_offset as usize,
                alignment,
            });
            return self;
        }
        let max_size = self.kernel.device.caps.max_shader_storage_block_size;
        if byte_size as u64 > max_size {
            self.record(ComputeError::BufferRangeTooLarge {
                size: byte_size as usize,
                max: max_size,
            });
            return self;
        }
        unsafe {
            self.kernel.device.gl.bind_buffer_range(
                glow::SHADER_STORAGE_BUFFER,
                binding,
                Some(buffer.id),
                byte_offset,
                byte_size,
            );
        }
        self
    }

    /// Binds the buffer to the binding point reflected for a named GLSL
    /// `uniform` block. `T` should have a layout matching the block's `std140`
    /// declaration.
    pub fn bind_uniform_block<T: GpuPod>(&mut self, name: &str, buffer: &Buffer<T>) -> &mut Self {
        if self.error.is_some() {
            return self;
        }
        if !Rc::ptr_eq(&buffer.device.gl, &self.kernel.device.gl) {
            self.record(ComputeError::DeviceMismatch);
            return self;
        }
        let Some(block) = self.kernel.uniform_blocks.get(name) else {
            self.record(ComputeError::UniformBlockNotFound {
                name: name.to_owned(),
            });
            return self;
        };
        let max = self.kernel.device.caps.max_uniform_buffer_bindings;
        if block.binding >= max {
            self.record(ComputeError::InvalidBinding {
                binding: block.binding,
                max,
            });
            return self;
        }
        if buffer.byte_len() < block.byte_size {
            self.record(ComputeError::UniformBlockTooSmall {
                name: name.to_owned(),
                required: block.byte_size,
                actual: buffer.byte_len(),
            });
            return self;
        }
        unsafe {
            self.kernel.device.gl.bind_buffer_base(
                glow::UNIFORM_BUFFER,
                block.binding,
                Some(buffer.id),
            );
        }
        self
    }

    /// Binds a byte range of a buffer to a named GLSL uniform block.
    ///
    /// `offset` and `size` are in bytes; the offset must satisfy the device's
    /// uniform-buffer alignment limit.
    pub fn bind_uniform_block_range<T: GpuPod>(
        &mut self,
        name: &str,
        buffer: &Buffer<T>,
        offset: usize,
        size: usize,
    ) -> &mut Self {
        if self.error.is_some() {
            return self;
        }
        if !Rc::ptr_eq(&buffer.device.gl, &self.kernel.device.gl) {
            self.record(ComputeError::DeviceMismatch);
            return self;
        }
        let Some(block) = self.kernel.uniform_blocks.get(name) else {
            self.record(ComputeError::UniformBlockNotFound {
                name: name.to_owned(),
            });
            return self;
        };
        let max = self.kernel.device.caps.max_uniform_buffer_bindings;
        if block.binding >= max {
            self.record(ComputeError::InvalidBinding {
                binding: block.binding,
                max,
            });
            return self;
        }
        if size < block.byte_size {
            self.record(ComputeError::UniformBlockTooSmall {
                name: name.to_owned(),
                required: block.byte_size,
                actual: size,
            });
            return self;
        }
        if offset
            .checked_add(size)
            .is_none_or(|end| end > buffer.byte_len())
        {
            self.record(ComputeError::OutOfBounds {
                offset,
                len: size,
                capacity: buffer.byte_len(),
            });
            return self;
        }
        let alignment = self.kernel.device.caps.uniform_buffer_offset_alignment as usize;
        if alignment != 0 && offset % alignment != 0 {
            self.record(ComputeError::BufferRangeMisaligned { offset, alignment });
            return self;
        }
        let max_size = self.kernel.device.caps.max_uniform_block_size;
        if size as u64 > max_size {
            self.record(ComputeError::UniformBlockRangeTooLarge {
                size,
                max: max_size,
            });
            return self;
        }
        let (Ok(offset), Ok(size)) = (i32::try_from(offset), i32::try_from(size)) else {
            self.record(ComputeError::BufferTooLarge);
            return self;
        };
        unsafe {
            self.kernel.device.gl.bind_buffer_range(
                glow::UNIFORM_BUFFER,
                block.binding,
                Some(buffer.id),
                offset,
                size,
            );
        }
        self
    }

    /// Binds a storage image to an image-unit binding point.
    pub fn bind_image(
        &mut self,
        binding: u32,
        image: &StorageImage,
        level: i32,
        access: ImageAccess,
    ) -> &mut Self {
        if self.error.is_some() {
            return self;
        }
        if !Rc::ptr_eq(&image.device.gl, &self.kernel.device.gl) {
            self.record(ComputeError::DeviceMismatch);
            return self;
        }
        let max = self.kernel.device.caps.max_image_units;
        if binding >= max {
            self.record(ComputeError::InvalidImageBinding { binding, max });
            return self;
        }
        unsafe {
            self.kernel.device.gl.bind_image_texture(
                binding,
                Some(image.id),
                level,
                false,
                0,
                access.to_gl(),
                image.format.internal_format(),
            );
        }
        self
    }

    /// Binds an atomic-counter buffer to an atomic-counter binding point.
    pub fn bind_atomic_counter(
        &mut self,
        binding: u32,
        counters: &AtomicCounterBuffer,
    ) -> &mut Self {
        if self.error.is_some() {
            return self;
        }
        if !Rc::ptr_eq(&counters.device.gl, &self.kernel.device.gl) {
            self.record(ComputeError::DeviceMismatch);
            return self;
        }
        let max = self.kernel.device.caps.max_atomic_counter_buffer_bindings;
        if binding >= max {
            self.record(ComputeError::InvalidAtomicCounterBinding { binding, max });
            return self;
        }
        unsafe {
            self.kernel.device.gl.bind_buffer_base(
                glow::ATOMIC_COUNTER_BUFFER,
                binding,
                Some(counters.id),
            );
        }
        self
    }

    /// Sets a named or pre-cached typed GLSL uniform value on this kernel's program.
    ///
    /// Errors (unknown name, handle from another kernel, wrong type) are recorded and
    /// returned by the `run_*` call that finishes the chain.
    pub fn set_uniform<T, K>(&mut self, key: K, value: T) -> &mut Self
    where
        T: Into<UniformValue>,
        K: IntoUniform<T>,
    {
        if self.error.is_some() {
            return self;
        }

        let result = key
            .resolve(self.kernel)
            .and_then(|loc| self.apply_uniform(key.name(), loc, value.into()));
        if let Err(error) = result {
            self.record(error);
        }
        self
    }

    /// Sets a GLSL scalar or vector uniform array. The Rust slice element type
    /// must match the reflected GLSL element type.
    pub fn set_uniform_array<T, K>(&mut self, key: K, values: &[T]) -> &mut Self
    where
        T: UniformArrayValue,
        K: IntoUniform<T>,
    {
        if self.error.is_some() {
            return self;
        }
        let name = key.name().to_owned();
        let result = key.resolve(self.kernel).and_then(|location| {
            let Some(&ty) = self.kernel.uniform_types.get(&name) else {
                return Err(ComputeError::UniformTypeMismatch { name });
            };
            if ty != T::glsl_type() {
                return Err(ComputeError::UniformTypeMismatch { name });
            }
            let expected = self
                .kernel
                .uniform_array_sizes
                .get(&name)
                .copied()
                .unwrap_or(1);
            if values.len() > expected {
                return Err(ComputeError::UniformArrayLengthMismatch {
                    name,
                    expected,
                    actual: values.len(),
                });
            }
            self.kernel.device.drain_gl_errors()?;
            self.use_kernel_program();
            T::upload(&self.kernel.device.gl, &location, values);
            let error = unsafe { self.kernel.device.gl.get_error() };
            if error != glow::NO_ERROR {
                return Err(self.kernel.device.gl_error(error));
            }
            Ok(())
        });
        if let Err(error) = result {
            self.record(error);
        }
        self
    }

    /// Like `set_uniform`, but does nothing if the uniform is inactive.
    /// Note that this also ignores misspelled names.
    pub fn set_uniform_if_present<T, K>(&mut self, key: K, value: T) -> &mut Self
    where
        T: Into<UniformValue>,
        K: IntoUniform<T>,
    {
        if key.is_present(self.kernel) {
            self.set_uniform(key, value)
        } else {
            self
        }
    }

    fn apply_uniform(&self, name: &str, loc: UniformLocation, value: UniformValue) -> Result<()> {
        let mut value = value;
        if let Some(&ty) = self.kernel.uniform_types.get(name) {
            value = coerce_uniform(ty, value).ok_or_else(|| ComputeError::UniformTypeMismatch {
                name: name.to_string(),
            })?;
        }

        self.kernel.device.drain_gl_errors()?;
        self.use_kernel_program();
        let gl = &self.kernel.device.gl;

        // SAFETY: the program is current and `loc` belongs to it.
        unsafe {
            // Discard stale errors so they aren't blamed on this call.
            match value {
                UniformValue::Float(v) => gl.uniform_1_f32(Some(&loc), v),
                UniformValue::Int(v) => gl.uniform_1_i32(Some(&loc), v),
                UniformValue::Uint(v) => gl.uniform_1_u32(Some(&loc), v),
                UniformValue::Vec2(v) => gl.uniform_2_f32_slice(Some(&loc), &v),
                UniformValue::Vec3(v) => gl.uniform_3_f32_slice(Some(&loc), &v),
                UniformValue::Vec4(v) => gl.uniform_4_f32_slice(Some(&loc), &v),
                UniformValue::IVec2(v) => gl.uniform_2_i32_slice(Some(&loc), &v),
                UniformValue::IVec3(v) => gl.uniform_3_i32_slice(Some(&loc), &v),
                UniformValue::IVec4(v) => gl.uniform_4_i32_slice(Some(&loc), &v),
                UniformValue::UVec2(v) => gl.uniform_2_u32_slice(Some(&loc), &v),
                UniformValue::UVec3(v) => gl.uniform_3_u32_slice(Some(&loc), &v),
                UniformValue::UVec4(v) => gl.uniform_4_u32_slice(Some(&loc), &v),
                UniformValue::Bool(v) => gl.uniform_1_i32(Some(&loc), i32::from(v)),
                UniformValue::Mat4(v) => gl.uniform_matrix_4_f32_slice(Some(&loc), false, &v),
            }

            // Checked in every build profile so behavior doesn't differ between
            // debug and release.
            let error = gl.get_error();
            if error != glow::NO_ERROR {
                return Err(self.kernel.device.gl_error(error));
            }
        }

        Ok(())
    }

    /// Skips the barrier after dispatch. You must issue one yourself
    /// before anything depends on this dispatch's writes (including reading
    /// the buffers back on the CPU).
    pub fn no_barrier(&mut self) -> &mut Self {
        self.barrier = Barrier::empty();
        self
    }

    /// Overrides the memory barrier issued after a dispatch. By default, the
    /// builder includes shader storage, buffer update, atomic counter, shader
    /// image, texture fetch, and indirect-command barriers.
    pub fn barrier(&mut self, barrier: Barrier) -> &mut Self {
        self.barrier = barrier;
        self
    }

    /// Dispatches using a three-`u32` indirect command stored in `commands`.
    ///
    /// `offset` is a byte offset and must be 4-byte aligned. If a preceding
    /// shader wrote the command, issue `Barrier::COMMAND` before this dispatch.
    pub fn run_indirect<T: GpuPod>(&mut self, commands: &Buffer<T>, offset: usize) -> Result<()> {
        self.return_config_error()?;
        if !Rc::ptr_eq(&commands.device.gl, &self.kernel.device.gl) {
            return Err(ComputeError::DeviceMismatch);
        }
        if offset % 4 != 0 {
            return Err(ComputeError::BufferRangeMisaligned {
                offset,
                alignment: 4,
            });
        }
        let command_size = 3 * std::mem::size_of::<u32>();
        if offset
            .checked_add(command_size)
            .is_none_or(|end| end > commands.byte_len())
        {
            return Err(ComputeError::OutOfBounds {
                offset,
                len: command_size,
                capacity: commands.byte_len(),
            });
        }
        let offset = i32::try_from(offset).map_err(|_| ComputeError::BufferTooLarge)?;
        validate_local_invocations(
            self.kernel.local_size,
            self.kernel.device.caps().max_work_group_invocations,
        )?;

        self.kernel.device.drain_gl_errors()?;
        self.use_kernel_program();
        let gl = &self.kernel.device.gl;
        unsafe {
            gl.bind_buffer(glow::DISPATCH_INDIRECT_BUFFER, Some(commands.id));
            gl.dispatch_compute_indirect(offset);
            if !self.barrier.is_empty() {
                gl.memory_barrier(self.barrier.bits());
            }
            let error = gl.get_error();
            gl.bind_buffer(glow::DISPATCH_INDIRECT_BUFFER, None);
            gl.use_program(None);
            if error != glow::NO_ERROR {
                return Err(self.kernel.device.gl_error(error));
            }
        }
        Ok(())
    }

    /// Dispatches `(groups_x, groups_y, groups_z)` workgroups.
    ///
    /// Every group count must be nonzero, and the shader's local invocation
    /// count must not exceed the device limit.
    ///
    /// Returns the first error recorded while configuring the chain, if any,
    /// without dispatching.
    pub fn run_groups(&mut self, groups_x: u32, groups_y: u32, groups_z: u32) -> Result<()> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }

        validate_nonzero_groups([groups_x, groups_y, groups_z])?;
        validate_local_invocations(
            self.kernel.local_size,
            self.kernel.device.caps().max_work_group_invocations,
        )?;

        let max = self.kernel.device.caps().max_work_group_count;
        if groups_x > max[0] || groups_y > max[1] || groups_z > max[2] {
            return Err(ComputeError::WorkGroupCountExceeded {
                requested: [groups_x, groups_y, groups_z],
                max,
            });
        }

        self.kernel.device.drain_gl_errors()?;
        self.use_kernel_program();
        let gl = &self.kernel.device.gl;

        // SAFETY: the compute program is current.
        unsafe {
            gl.dispatch_compute(groups_x, groups_y, groups_z);
            if !self.barrier.is_empty() {
                gl.memory_barrier(self.barrier.bits());
            }
            let error = gl.get_error();
            gl.use_program(None);
            if error != glow::NO_ERROR {
                return Err(self.kernel.device.gl_error(error));
            }
        }

        Ok(())
    }

    /// Dispatches enough groups to cover `total_invocations` in 1D.
    ///
    /// `total_invocations` must be nonzero. Returns an error if its workgroup
    /// count cannot be represented by OpenGL's `u32` dispatch dimensions.
    pub fn run_1d(&mut self, total_invocations: usize) -> Result<()> {
        self.return_config_error()?;
        validate_nonzero_dimensions(&[total_invocations])?;
        let groups_x = checked_group_count(total_invocations, self.kernel.local_size[0])?;
        self.run_groups(groups_x, 1, 1)
    }

    /// Dispatches enough groups to cover a `width` x `height` grid.
    ///
    /// Both dimensions must be nonzero.
    pub fn run_2d(&mut self, width: usize, height: usize) -> Result<()> {
        self.return_config_error()?;
        validate_nonzero_dimensions(&[width, height])?;
        let [x, y, _] = self.kernel.local_size;
        self.run_groups(
            checked_group_count(width, x)?,
            checked_group_count(height, y)?,
            1,
        )
    }

    /// Dispatches enough groups to cover a `width` x `height` x `depth` volume.
    ///
    /// All dimensions must be nonzero.
    pub fn run_3d(&mut self, width: usize, height: usize, depth: usize) -> Result<()> {
        self.return_config_error()?;
        validate_nonzero_dimensions(&[width, height, depth])?;
        let [x, y, z] = self.kernel.local_size;
        self.run_groups(
            checked_group_count(width, x)?,
            checked_group_count(height, y)?,
            checked_group_count(depth, z)?,
        )
    }

    fn return_config_error(&mut self) -> Result<()> {
        if let Some(error) = self.error.take() {
            Err(error)
        } else {
            Ok(())
        }
    }
}

fn checked_group_count(invocations: usize, local_size: u32) -> Result<u32> {
    if invocations == 0 || local_size == 0 {
        return Err(ComputeError::InvalidDispatchDimensions);
    }

    let invocations = invocations as u128;
    let local_size = u128::from(local_size);
    let groups = invocations / local_size + u128::from(invocations % local_size != 0);
    u32::try_from(groups).map_err(|_| ComputeError::DispatchSizeTooLarge { requested: groups })
}

fn validate_nonzero_dimensions(dimensions: &[usize]) -> Result<()> {
    if dimensions.contains(&0) {
        Err(ComputeError::InvalidDispatchDimensions)
    } else {
        Ok(())
    }
}

fn validate_nonzero_groups(groups: [u32; 3]) -> Result<()> {
    if groups.contains(&0) {
        Err(ComputeError::InvalidDispatchDimensions)
    } else {
        Ok(())
    }
}

fn validate_local_invocations(local_size: [u32; 3], max: u32) -> Result<()> {
    let requested = local_size
        .into_iter()
        .try_fold(1_u32, |product, size| product.checked_mul(size))
        .unwrap_or(u32::MAX);
    if requested > max {
        Err(ComputeError::InvocationsExceeded { requested, max })
    } else {
        Ok(())
    }
}

/// Fixes up unsuffixed integer literals, then checks the value against the GLSL type.
fn coerce_uniform(ty: u32, v: UniformValue) -> Option<UniformValue> {
    use UniformValue as V;
    let v = match (ty, v) {
        (glow::UNSIGNED_INT, V::Int(i)) if i >= 0 => V::Uint(i as u32),
        (glow::INT, V::Uint(u)) if u <= i32::MAX as u32 => V::Int(u as i32),
        (_, v) => v,
    };
    accepts(ty, &v).then_some(v)
}

fn accepts(ty: u32, v: &UniformValue) -> bool {
    use UniformValue as V;
    match ty {
        glow::FLOAT => matches!(v, V::Float(_)),
        glow::FLOAT_VEC2 => matches!(v, V::Vec2(_)),
        glow::FLOAT_VEC3 => matches!(v, V::Vec3(_)),
        glow::FLOAT_VEC4 => matches!(v, V::Vec4(_)),
        glow::INT => matches!(v, V::Int(_)),
        glow::INT_VEC2 => matches!(v, V::IVec2(_)),
        glow::INT_VEC3 => matches!(v, V::IVec3(_)),
        glow::INT_VEC4 => matches!(v, V::IVec4(_)),
        glow::UNSIGNED_INT => matches!(v, V::Uint(_)),
        glow::UNSIGNED_INT_VEC2 => matches!(v, V::UVec2(_)),
        glow::UNSIGNED_INT_VEC3 => matches!(v, V::UVec3(_)),
        glow::UNSIGNED_INT_VEC4 => matches!(v, V::UVec4(_)),
        glow::BOOL => matches!(v, V::Bool(_)),
        glow::FLOAT_MAT4 => matches!(v, V::Mat4(_)),
        // Images, samplers, mat2/3, etc.: pass through and let GL decide.
        _ => true,
    }
}

fn glsl_type_name(ty: u32) -> String {
    let name = match ty {
        glow::FLOAT => "float",
        glow::FLOAT_VEC2 => "vec2",
        glow::FLOAT_VEC3 => "vec3",
        glow::FLOAT_VEC4 => "vec4",
        glow::INT => "int",
        glow::INT_VEC2 => "ivec2",
        glow::INT_VEC3 => "ivec3",
        glow::INT_VEC4 => "ivec4",
        glow::UNSIGNED_INT => "uint",
        glow::UNSIGNED_INT_VEC2 => "uvec2",
        glow::UNSIGNED_INT_VEC3 => "uvec3",
        glow::UNSIGNED_INT_VEC4 => "uvec4",
        glow::BOOL => "bool",
        glow::BOOL_VEC2 => "bvec2",
        glow::BOOL_VEC3 => "bvec3",
        glow::BOOL_VEC4 => "bvec4",
        glow::FLOAT_MAT2 => "mat2",
        glow::FLOAT_MAT3 => "mat3",
        glow::FLOAT_MAT4 => "mat4",
        glow::DOUBLE => "double",
        glow::DOUBLE_VEC2 => "dvec2",
        glow::DOUBLE_VEC3 => "dvec3",
        glow::DOUBLE_VEC4 => "dvec4",
        glow::SAMPLER_2D => "sampler2D",
        glow::IMAGE_2D => "image2D",
        _ => return format!("GL type {ty:#x}"),
    };
    name.to_owned()
}

#[cfg(test)]
mod dispatch_tests {
    use super::{
        checked_group_count, validate_local_invocations, validate_nonzero_dimensions,
        validate_nonzero_groups,
    };
    use crate::ComputeError;

    #[test]
    fn dispatch_dimensions_must_be_nonzero() {
        for dimensions in [&[0][..], &[1, 0][..], &[1, 1, 0][..]] {
            assert!(matches!(
                validate_nonzero_dimensions(dimensions),
                Err(ComputeError::InvalidDispatchDimensions)
            ));
        }
        assert!(matches!(
            checked_group_count(0, 1),
            Err(ComputeError::InvalidDispatchDimensions)
        ));
        assert!(matches!(
            checked_group_count(1, 0),
            Err(ComputeError::InvalidDispatchDimensions)
        ));
        for groups in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            assert!(matches!(
                validate_nonzero_groups(groups),
                Err(ComputeError::InvalidDispatchDimensions)
            ));
        }
    }

    #[test]
    fn dimensions_round_up_without_overflow() {
        assert_eq!(checked_group_count(257, 256).unwrap(), 2);
        assert_eq!(checked_group_count(256, 256).unwrap(), 1);
    }

    #[test]
    fn oversized_group_count_is_rejected() {
        if usize::BITS > 32 {
            let expected = usize::MAX as u128 / 256 + u128::from(usize::MAX as u128 % 256 != 0);
            assert!(matches!(
                checked_group_count(usize::MAX, 256),
                Err(ComputeError::DispatchSizeTooLarge { requested }) if requested == expected
            ));
        }
    }

    #[test]
    fn local_invocation_limit_is_enforced() {
        assert!(validate_local_invocations([4, 4, 4], 64).is_ok());
        assert!(matches!(
            validate_local_invocations([4, 4, 4], 63),
            Err(ComputeError::InvocationsExceeded {
                requested: 64,
                max: 63
            })
        ));
        assert!(matches!(
            validate_local_invocations([u32::MAX; 3], 1024),
            Err(ComputeError::InvocationsExceeded {
                requested: u32::MAX,
                max: 1024
            })
        ));
    }
}
