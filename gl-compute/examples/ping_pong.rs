use gl_compute::{BufferUsage, ComputeDevice, PingPong, Result};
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

const DIFFUSION_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer SrcBuffer {
    float data[];
} src_buf;

layout(std430, binding = 1) buffer DstBuffer {
    float data[];
} dst_buf;

uniform uint len;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= len) {
        return;
    }

    float left = (idx > 0) ? src_buf.data[idx - 1] : src_buf.data[idx];
    float center = src_buf.data[idx];
    float right = (idx < len - 1) ? src_buf.data[idx + 1] : src_buf.data[idx];

    // Simple 1D diffusion (averaging neighbors with center)
    dst_buf.data[idx] = 0.25 * left + 0.5 * center + 0.25 * right;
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
        .with_title("gl-compute ping_pong_simulation")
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

fn diffuse_on_cpu(mut current: Vec<f32>, steps: usize) -> Vec<f32> {
    let mut next = vec![0.0; current.len()];
    for _ in 0..steps {
        for (i, value) in next.iter_mut().enumerate() {
            let left = current[i.saturating_sub(1)];
            let right = current[(i + 1).min(current.len() - 1)];
            *value = 0.25 * left + 0.5 * current[i] + 0.25 * right;
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

fn run_ping_pong_simulation(device: &ComputeDevice) -> Result<()> {
    const N: usize = 1024;
    const STEPS: usize = 20;

    let mut host_data = vec![0.0_f32; N];
    host_data[N / 2] = 100.0; // Initial heat spike in the center

    let buf_a = device.buffer_from_slice(&host_data, BufferUsage::ReadWrite)?;
    let buf_b = device.buffer_from_slice(&host_data, BufferUsage::ReadWrite)?;
    let mut pp = PingPong::new(buf_a, buf_b)?;

    let kernel = device.create_kernel_from_glsl(DIFFUSION_GLSL)?;

    println!(
        "Running 1D diffusion simulation for {} steps over {} elements...",
        STEPS, N
    );

    for step in 1..=STEPS {
        kernel
            .dispatch()
            .bind_buffer(0, pp.front())
            .bind_buffer(1, pp.back())
            .set_uniform("len", N as u32)
            .run_1d(N)?;

        pp.swap();

        if step % 5 == 0 {
            let current_data = pp.front().read_vec()?;
            let center_val = current_data[N / 2];
            println!("Step {}: center heat = {:.2}", step, center_val);
        }
    }

    device.finish()?;
    let final_data = pp.front().read_vec()?;
    assert_eq!(final_data.len(), N);

    let expected = diffuse_on_cpu(host_data, STEPS);
    let mut max_diff = 0.0_f32;
    for (i, (actual, reference)) in final_data.iter().zip(expected).enumerate() {
        let diff = (actual - reference).abs();
        assert!(diff.is_finite(), "Non-finite diffusion result at index {i}");
        max_diff = max_diff.max(diff);
    }
    assert!(
        max_diff < 1e-4,
        "GPU diffusion diverged from CPU reference: max_diff={max_diff}"
    );
    println!("Ping-pong diffusion verified! Max diff vs CPU: {max_diff:.2e}");
    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let holder = create_gl_context()?;
    let device =
        unsafe { ComputeDevice::from_loader_function(|name| holder.get_proc_address(name)) }?;

    run_ping_pong_simulation(&device)?;
    Ok(())
}

#[test]
fn cpu_reference_clamps_edges_and_reads_the_previous_step() {
    assert_eq!(diffuse_on_cpu(vec![4.0, 0.0], 1), [3.0, 1.0]);
    assert_eq!(diffuse_on_cpu(vec![4.0, 0.0], 2), [2.5, 1.5]);
    assert_eq!(diffuse_on_cpu(vec![4.0], 20), [4.0]);
}
