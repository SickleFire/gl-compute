use std::collections::HashMap;

use crate::ComputeError;
use crate::buffer::{Buffer, GpuPod};
use crate::device::ComputeDevice;
use crate::error::Result;
use bitflags::bitflags;
use glow::{COMPUTE_SHADER, HasContext, UniformLocation};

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
#[derive(Debug, Clone, Copy)]
pub enum UniformValue {
    Float(f32),
    Int(i32),
    Uint(u32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
}

impl From<f32> for UniformValue {
    fn from(v: f32) -> Self { Self::Float(v) }
}
impl From<i32> for UniformValue {
    fn from(v: i32) -> Self { Self::Int(v) }
}
impl From<u32> for UniformValue {
    fn from(v: u32) -> Self { Self::Uint(v) }
}
impl From<[f32; 4]> for UniformValue {
    fn from(v: [f32; 4]) -> Self { Self::Vec4(v) }
}

pub struct Kernel {
    pub(crate) device: ComputeDevice,
    pub(crate) program: glow::Program,
    pub uniforms: HashMap<String, Option<UniformLocation>>,
    pub local_size: [u32; 3],
}

impl Kernel {
    pub fn local_size(&self) -> [u32; 3] {
        self.local_size
    }

    ///Return uniform location
    pub fn uniform_location(&mut self, name: &str) -> Option<&UniformLocation> {
        if !self.uniforms.contains_key(name) {
            let location = unsafe { self.device.gl.get_uniform_location(self.program, name) };
            self.uniforms.insert(name.to_string(), location);
        }
        self.uniforms[name].as_ref()
    }

    /// Check if name has uniform
    pub fn has_uniform(&mut self, name: &str) -> bool {
        self.uniform_location(name).is_some()
    }
    /// Starts configuring buffer bindings, uniforms, and dispatch dimensions.
    pub fn dispatch(&self) -> DispatchBuilder<'_> {
        DispatchBuilder {
            kernel: self,
            barrier: Barrier::SHADER_STORAGE,
            program_active: false,
        }
    }

    ///Start from glsl source
    pub(crate) fn from_glsl(device: ComputeDevice, glsl_source: &str) -> Result<Kernel>{
        let gl = &device.gl;
        unsafe {
            let shader = gl.create_shader(COMPUTE_SHADER).map_err(ComputeError::GlError)?;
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
                    return Err(ComputeError::ProgramLink(e))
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

            Ok(Self { device, program, uniforms: HashMap::new(), local_size})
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
    program_active: bool,
}

impl<'a> DispatchBuilder<'a> {
    fn ensure_program_active(&mut self) {
        if !self.program_active {
            // SAFETY: `self.kernel.program` is a linked compute program on `self.kernel.device.gl`.
            unsafe {
                self.kernel.device.gl.use_program(Some(self.kernel.program));
            }
            self.program_active = true;
        }
    }

    fn finish_program_binding(&mut self) {
        if self.program_active {
            // SAFETY: Restores default program binding after configuring or dispatching.
            unsafe {
                self.kernel.device.gl.use_program(None);
            }
            self.program_active = false;
        }
    }

    /// Binds a typed storage buffer to `binding` (`layout(binding = N)` in GLSL).
    pub fn bind_buffer<T: GpuPod>(&mut self, binding: u32, buffer: &Buffer<T>) -> &mut Self {
        let gl = &self.kernel.device.gl;
        // SAFETY: `buffer.id` is a valid shader storage buffer object on the same GL context.
        unsafe {
            gl.bind_buffer_base(glow::SHADER_STORAGE_BUFFER, binding, Some(buffer.id));
        }
        self
    }

    /// Sets a named GLSL uniform value on the active compute program.
    pub fn set_uniform<U: Into<UniformValue>>(&mut self, name: &str, value: U) -> Result<&mut Self> {
        self.ensure_program_active();
        let gl = &self.kernel.device.gl;
        let val = value.into();

        // SAFETY: Program is active and uniform location is checked before issuing uniform calls.
        unsafe {
            let loc = gl.get_uniform_location(self.kernel.program, name);
            let Some(loc) = loc else {
                return Err(ComputeError::UniformNotFound {
                    name: name.to_string(),
                });
            };

            match val {
                UniformValue::Float(v) => gl.uniform_1_f32(Some(&loc), v),
                UniformValue::Int(v) => gl.uniform_1_i32(Some(&loc), v),
                UniformValue::Uint(v) => gl.uniform_1_u32(Some(&loc), v),
                UniformValue::Vec2(v) => gl.uniform_2_f32_slice(Some(&loc), &v),
                UniformValue::Vec3(v) => gl.uniform_3_f32_slice(Some(&loc), &v),
                UniformValue::Vec4(v) => gl.uniform_4_f32_slice(Some(&loc), &v),
            }
        }

        Ok(self)
    }

    /// Overrides the memory barrier issued after `glDispatchCompute` (default: `Barrier::SHADER_STORAGE`).
    pub fn barrier(&mut self, barrier: Barrier) -> &mut Self {
        self.barrier = barrier;
        self
    }

    /// Dispatches `(groups_x, groups_y, groups_z)` workgroups.
    pub fn run_groups(&mut self, groups_x: u32, groups_y: u32, groups_z: u32) -> Result<()> {
        let max_groups = self.kernel.device.caps().max_work_group_count;
        if groups_x > max_groups[0] || groups_y > max_groups[1] || groups_z > max_groups[2] {
            self.finish_program_binding();
            return Err(ComputeError::WorkGroupSizeExceeded {
                requested: [groups_x, groups_y, groups_z],
                max: max_groups,
            });
        }

        self.ensure_program_active();
        let gl = &self.kernel.device.gl;

        unsafe {
            gl.dispatch_compute(groups_x, groups_y, groups_z);
            if !self.barrier.is_empty() {
                gl.memory_barrier(self.barrier.bits());
            }
            gl.use_program(None);
        }
        self.program_active = false;

        Ok(())
    }

    /// Convenience helper for 1D workloads: dispatches `ceil(total_invocations / local_size_x)` groups.
    pub fn run_1d(&mut self, total_invocations: u32, local_size_x: u32) -> Result<()> {
        if local_size_x == 0 {
            self.finish_program_binding();
            return Err(ComputeError::GlError(
                "local_size_x must be greater than zero".to_string(),
            ));
        }

        let groups_x = total_invocations.div_ceil(local_size_x);
        self.run_groups(groups_x, 1, 1)
    }
}
