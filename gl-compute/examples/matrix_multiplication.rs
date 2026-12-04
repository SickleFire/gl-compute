use gl_compute::{BufferUsage, ComputeDevice, Result};
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, PossiblyCurrentContext, Version};
use glutin::display::{Display, GetGlDisplay};
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use raw_window_handle::HasWindowHandle as _;
use std::ffi::CString;
use std::num::NonZeroU32;
use winit::event_loop::EventLoop;
use winit::window::{Window, WindowAttributes};

const MATMUL_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer MatrixA {
    float data[];
} a_buf;

layout(std430, binding = 1) readonly buffer MatrixB {
    float data[];
} b_buf;

layout(std430, binding = 2) buffer MatrixC {
    float data[];
} c_buf;

uniform uint m; // rows of A and C
uniform uint k; // cols of A / rows of B
uniform uint n; // cols of B and C

void main() {
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;

    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0;
    for (uint i = 0; i < k; ++i) {
        sum += a_buf.data[row * k + i] * b_buf.data[i * n + col];
    }

    c_buf.data[row * n + col] = sum;
}
"#;

struct GlContextHolder {
    _event_loop: EventLoop<()>,
    _window: Window,
    _surface: Surface<WindowSurface>,
    _current_context: PossiblyCurrentContext,
    gl_display: Display,
}

impl GlContextHolder {
    fn get_proc_address(&self, symbol: &str) -> *const std::ffi::c_void {
        let c_str = CString::new(symbol).expect("invalid GL symbol name");
        self.gl_display.get_proc_address(&c_str).cast()
    }
}

fn create_gl_context() -> std::result::Result<GlContextHolder, Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    let template_builder = ConfigTemplateBuilder::new();
    let window_attrs = WindowAttributes::default()
        .with_title("gl-compute matrix_multiplication")
        .with_visible(false);

    let (window, gl_config) = DisplayBuilder::new()
        .with_window_attributes(Some(window_attrs))
        .build(&event_loop, template_builder, |configs| {
            configs
                .reduce(|accum, config| {
                    if config.num_samples() < accum.num_samples() {
                        config
                    } else {
                        accum
                    }
                })
                .expect("No suitable OpenGL config found")
        })?;

    let window = window.expect("Window should exist when window attributes are provided");
    let gl_display = gl_config.display();
    let window_handle = window.window_handle()?;
    let raw_window_handle = window_handle.as_raw();

    let context_attrs = ContextAttributesBuilder::new()
        .with_context_api(ContextApi::OpenGl(Some(Version::new(4, 3))))
        .build(Some(raw_window_handle));

    // SAFETY: `gl_config` and `context_attrs` match a valid OpenGL 4.3+ window config.
    let not_current = unsafe { gl_display.create_context(&gl_config, &context_attrs)? };

    let surface_attrs = SurfaceAttributesBuilder::<WindowSurface>::new().build(
        raw_window_handle,
        NonZeroU32::new(1).expect("width must be non-zero"),
        NonZeroU32::new(1).expect("height must be non-zero"),
    );

    // SAFETY: `raw_window_handle` belongs to `window`, which outlives `surface`.
    let surface = unsafe { gl_display.create_window_surface(&gl_config, &surface_attrs)? };
    let current_context = not_current.make_current(&surface)?;

    // SAFETY: OpenGL context is current on this thread and `gl_display` stays alive.
    let _gl = unsafe {
        glow::Context::from_loader_function(|symbol| {
            let c_str = CString::new(symbol).expect("invalid GL symbol name");
            gl_display.get_proc_address(&c_str).cast()
        })
    };

    Ok(GlContextHolder {
        _event_loop: event_loop,
        _window: window,
        _surface: surface,
        _current_context: current_context,
        gl_display,
    })
}

fn run_matmul(device: &ComputeDevice) -> Result<()> {
    const M: usize = 64; // rows of A
    const K: usize = 64; // cols of A / rows of B
    const N: usize = 64; // cols of B

    let a_data: Vec<f32> = (0..M * K).map(|i| ((i % 5) as f32) * 0.5).collect();
    let b_data: Vec<f32> = (0..K * N).map(|i| ((i % 7) as f32) * 0.2).collect();

    // CPU Matrix Multiplication for verification
    let mut expected = vec![0.0_f32; M * N];
    for r in 0..M {
        for c in 0..N {
            let mut sum = 0.0;
            for i in 0..K {
                sum += a_data[r * K + i] * b_data[i * N + c];
            }
            expected[r * N + c] = sum;
        }
    }

    let a_buf = device.buffer_from_slice(&a_data, BufferUsage::ReadOnly)?;
    let b_buf = device.buffer_from_slice(&b_data, BufferUsage::ReadOnly)?;
    let c_buf = device.buffer_uninit::<f32>(M * N, BufferUsage::ReadWrite)?;

    let kernel = device.create_kernel_from_glsl(MATMUL_GLSL)?;

    kernel
        .dispatch()
        .bind_buffer(0, &a_buf)
        .bind_buffer(1, &b_buf)
        .bind_buffer(2, &c_buf)
        .set_uniform("m", M as u32)?
        .set_uniform("k", K as u32)?
        .set_uniform("n", N as u32)?
        .run_2d(N as u32, M as u32)?;

    device.finish();
    let actual = c_buf.read_vec()?;

    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    println!(
        "Matrix multiplication {}x{} * {}x{} completed. Max diff vs CPU: {:.2e}",
        M, K, K, N, max_diff
    );

    assert!(
        max_diff < 1e-4,
        "Matrix multiplication output diverged: max_diff={max_diff}"
    );

    println!("Matrix multiplication verification passed!");
    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let holder = create_gl_context()?;
    let device =
        unsafe { ComputeDevice::from_loader_function(|name| holder.get_proc_address(name)) }?;
    
    run_matmul(&device)?;
    Ok(())
}
