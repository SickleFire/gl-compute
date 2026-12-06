use std::cell::RefCell;
use std::collections::HashMap;

use crate::buffer::{Buffer, GpuPod};
use crate::device::ComputeDevice;
use crate::error::Result;
use crate::ComputeError;
use bitflags::bitflags;
use glow::{HasContext, UniformLocation, COMPUTE_SHADER};

bitflags! {
    /// Flags wrapping `glMemoryBarrier` bitmasks.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Barrier: u32 {
        const SHADER_STORAGE = glow::SHADER_STORAGE_BARRIER_BIT;
        const UNIFORM = glow::UNIFORM_BARRIER_BIT;
        const BUFFER_UPDATE = glow::BUFFER_UPDATE_BARRIER_BIT;
        const TEXTURE_FETCH = glow::TEXTURE_FETCH_BARRIER_BIT;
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

pub struct Kernel {
    pub(crate) device: ComputeDevice,
    pub(crate) program: glow::Program,
    uniforms: RefCell<HashMap<String, Option<UniformLocation>>>,
    local_size: [u32; 3],
}

impl Kernel {
    pub fn local_size(&self) -> [u32; 3] {
        self.local_size
    }

    ///Return uniform location
    pub(crate) fn uniform_location(&self, name: &str) -> Option<UniformLocation> {
        *self
            .uniforms
            .borrow_mut()
            .entry(name.to_string())
            .or_insert_with(|| unsafe { self.device.gl.get_uniform_location(self.program, name) })
    }

    /// Check if name has uniform
    pub fn has_uniform(&self, name: &str) -> bool {
        self.uniform_location(name).is_some()
    }
    /// Starts configuring buffer bindings, uniforms, and dispatch dimensions.
    pub fn dispatch(&self) -> DispatchBuilder<'_> {
        DispatchBuilder {
            kernel: self,
            barrier: Barrier::SHADER_STORAGE | Barrier::BUFFER_UPDATE,
            invalid_binding: None,
        }
    }

    ///Start from glsl source
    pub(crate) fn from_glsl(device: ComputeDevice, glsl_source: &str) -> Result<Kernel> {
        let gl = &device.gl;
        unsafe {
            let shader = gl
                .create_shader(COMPUTE_SHADER)
                .map_err(ComputeError::GlError)?;
            gl.shader_source(shader, glsl_source);
            gl.compile_shader(shader);

            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                return Err(ComputeError::ShaderCompile(log));
            }

            let program = match gl.create_program() {
                Ok(p) => p,
                Err(e) => {
                    gl.delete_shader(shader);
                    return Err(ComputeError::ProgramLink(e));
                }
            };

            gl.attach_shader(program, shader);
            gl.link_program(program);
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);

            if !gl.get_program_link_status(program) {
                let log = gl.get_program_info_log(program);
                gl.delete_program(program);
                return Err(ComputeError::ProgramLink(log));
            }

            let mut size = [0i32; 3];
            gl::GetProgramiv(
                program.0.get(),
                gl::COMPUTE_WORK_GROUP_SIZE,
                size.as_mut_ptr(),
            );
            let local_size = size.map(|n| n as u32);

            Ok(Self {
                device,
                program,
                uniforms: RefCell::new(HashMap::new()),
                local_size,
            })
        }
    }

    /// Names this buffer in debug messages and tools such as RenderDoc.
    pub fn set_label(&self, label: &str) {
        let gl = &self.device.gl;
        if gl.supports_debug() {
            unsafe { gl.object_label(glow::PROGRAM, self.program.0.get(), Some(label)) }
        }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe {
            self.device.gl.delete_program(self.program);
        }
    }
}

pub struct DispatchBuilder<'a> {
    pub(crate) kernel: &'a Kernel,
    pub(crate) barrier: Barrier,
    invalid_binding: Option<u32>,
}

impl<'a> DispatchBuilder<'a> {
    /// The current program is global GL state, so bind it before every use.
    fn use_kernel_program(&self) {
        // SAFETY: `program` is a linked compute program on this context.
        unsafe {
            self.kernel.device.gl.use_program(Some(self.kernel.program));
        }
    }

    /// Binds a typed storage buffer to `binding` (`layout(binding = N)` in GLSL).
    ///
    /// Buffer bindings are global GL state: finish one dispatch chain
    /// before starting another.
    pub fn bind_buffer<T: GpuPod>(&mut self, binding: u32, buffer: &Buffer<T>) -> &mut Self {
        assert!(
            std::rc::Rc::ptr_eq(&buffer.device.gl, &self.kernel.device.gl),
            "buffer and kernel belong to different devices"
        );

        if binding >= self.kernel.device.caps.max_shader_storage_buffer_bindings {
            self.invalid_binding = Some(binding);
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

    /// Binds a typed storage buffer to `binding` (`layout(binding = N)` in GLSL) fallibly.
    ///
    /// Unlike [`DispatchBuilder::bind_buffer`], which panics if the buffer and kernel
    /// belong to different devices, `try_bind_buffer` returns a [`ComputeError::DeviceMismatch`]
    /// error instead.
    ///
    /// If the `binding` index exceeds the device's maximum supported shader storage
    /// buffer bindings (`max_shader_storage_buffer_bindings`), it records the invalid
    /// binding and returns `Ok(self)`, mirroring the behavior of [`bind_buffer`].
    ///
    /// Buffer bindings are global GL state: finish one dispatch chain
    /// before starting another.
    pub fn try_bind_buffer<T: GpuPod>(&mut self, binding: u32, buffer: &Buffer<T>) -> Result<&mut Self> {

        if !std::rc::Rc::ptr_eq(&buffer.device.gl, &self.kernel.device.gl){
            return Err(ComputeError::DeviceMismatch);
        };

        if binding >= self.kernel.device.caps.max_shader_storage_buffer_bindings {
            self.invalid_binding = Some(binding);
            return Ok(self);
        }

        // SAFETY: `buffer.id` is a live buffer on the same context.
        unsafe {
            self.kernel.device.gl.bind_buffer_base(
                glow::SHADER_STORAGE_BUFFER,
                binding,
                Some(buffer.id),
            );
        }
        Ok(self)
    }

    /// Sets a named GLSL uniform value on this kernel's program.
    pub fn set_uniform<U: Into<UniformValue>>(
        &mut self,
        name: &str,
        value: U,
    ) -> Result<&mut Self> {
        let Some(loc) = self.kernel.uniform_location(name) else {
            return Err(ComputeError::UniformNotFound {
                name: name.to_string(),
            });
        };

        self.use_kernel_program();
        let gl = &self.kernel.device.gl;

        // SAFETY: the program is current and `loc` belongs to it.
        unsafe {
            // Discard stale errors so they aren't blamed on this call.
            while gl.get_error() != glow::NO_ERROR {}

            match value.into() {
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

            if gl.get_error() != glow::NO_ERROR {
                return Err(ComputeError::UniformTypeMismatch {
                    name: name.to_string(),
                });
            }
        }

        Ok(self)
    }

    /// Like `set_uniform`, but does nothing if the uniform is inactive.
    /// Note that this also ignores misspelled names.
    pub fn set_uniform_if_present<U: Into<UniformValue>>(
        &mut self,
        name: &str,
        value: U,
    ) -> Result<&mut Self> {
        if self.kernel.has_uniform(name) {
            self.set_uniform(name, value)
        } else {
            Ok(self)
        }
    }

    /// Skips the barrier after dispatch. You must issue one yourself
    /// before anything depends on this dispatch's writes.
    pub fn no_barrier(&mut self) -> &mut Self {
        self.barrier = Barrier::empty();
        self
    }

    /// Overrides the memory barrier issued after `glDispatchCompute`
    /// (default: `SHADER_STORAGE | BUFFER_UPDATE`).
    pub fn barrier(&mut self, barrier: Barrier) -> &mut Self {
        self.barrier = barrier;
        self
    }

    /// Dispatches `(groups_x, groups_y, groups_z)` workgroups.
    pub fn run_groups(&mut self, groups_x: u32, groups_y: u32, groups_z: u32) -> Result<()> {
        if let Some(binding) = self.invalid_binding {
            let max = self.kernel.device.caps.max_shader_storage_buffer_bindings;
            return Err(ComputeError::InvalidBinding { binding, max });
        }

        let max = self.kernel.device.caps().max_work_group_count;
        if groups_x > max[0] || groups_y > max[1] || groups_z > max[2] {
            return Err(ComputeError::WorkGroupCountExceeded {
                requested: [groups_x, groups_y, groups_z],
                max,
            });
        }

        self.use_kernel_program();
        let gl = &self.kernel.device.gl;

        // SAFETY: the compute program is current.
        unsafe {
            gl.dispatch_compute(groups_x, groups_y, groups_z);
            if !self.barrier.is_empty() {
                gl.memory_barrier(self.barrier.bits());
            }
            gl.use_program(None);
        }

        Ok(())
    }

    /// Dispatches enough groups to cover `total_invocations` in 1D.
    pub fn run_1d(&mut self, total_invocations: u32) -> Result<()> {
        let groups_x = total_invocations.div_ceil(self.kernel.local_size[0]);
        self.run_groups(groups_x, 1, 1)
    }

    /// Dispatches enough groups to cover a `width` x `height` grid.
    pub fn run_2d(&mut self, width: u32, height: u32) -> Result<()> {
        let [x, y, _] = self.kernel.local_size;
        self.run_groups(width.div_ceil(x), height.div_ceil(y), 1)
    }

    /// Dispatches enough groups to cover a `width` x `height` x `depth` volume.
    pub fn run_3d(&mut self, width: u32, height: u32, depth: u32) -> Result<()> {
        let [x, y, z] = self.kernel.local_size;
        self.run_groups(width.div_ceil(x), height.div_ceil(y), depth.div_ceil(z))
    }
}
