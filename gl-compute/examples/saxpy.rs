use gl_compute::{BufferUsage, ComputeDevice, Result};
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, PossiblyCurrentContext, Version};
use glutin::display::Display;
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use raw_window_handle::HasWindowHandle;
use std::ffi::CString;
use std::num::NonZeroU32;
use winit::event_loop::EventLoop;
use winit::window::{Window, WindowAttributes};

const SAXPY_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InputX {
    float data[];
} x_buf;

layout(std430, binding = 1) buffer InputOutputY {
    float data[];
} y_buf;

uniform float alpha;
uniform uint len;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= len) {
        return;
    }

    y_buf.data[idx] = alpha * x_buf.data[idx] + y_buf.data[idx];
}
"#;

/// Keeps GL context, surface, and window alive while GPU commands run.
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
        .with_title("gl-compute saxpy")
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

fn run_saxpy(device: &ComputeDevice) -> Result<()> {
    const N: usize = 10_000;
    const LOCAL_SIZE_X: u32 = 256;
    let alpha: f32 = 2.5;

    let x_host: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
    let y_host: Vec<f32> = (0..N).map(|i| (N - i) as f32 * 0.25).collect();

    let mut expected_y = y_host.clone();
    for (y_val, &x_val) in expected_y.iter_mut().zip(x_host.iter()) {
        *y_val += alpha * x_val;
    }

    let buf_x = device.buffer_from_slice(&x_host, BufferUsage::ReadOnly)?;
    let buf_y = device.buffer_from_slice(&y_host, BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SAXPY_GLSL)?;

    kernel
        .dispatch()
        .bind_buffer(0, &buf_x)
        .bind_buffer(1, &buf_y)
        .set_uniform("alpha", alpha)?
        .set_uniform("len", N as u32)?
        .run_1d(N as u32)?;

    device.finish();
    let actual_y = buf_y.read_vec()?;

    let max_diff = actual_y
        .iter()
        .zip(expected_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    println!(
        "Dispatched {} elements (local_size_x = {}). Max diff vs CPU: {:.2e}",
        N, LOCAL_SIZE_X, max_diff
    );
    assert!(
        max_diff < 1e-4,
        "GPU output diverged from CPU reference: max_diff={max_diff}"
    );
    println!(
        "SAXPY verification passed! Sample y[0]={}, y[{}]={}",
        actual_y[0],
        N - 1,
        actual_y[N - 1]
    );

    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let holder = create_gl_context()?;
    let device =
        unsafe { ComputeDevice::from_loader_function(|name| holder.get_proc_address(name)) }?;
    println!("Device caps: {:?}", device.caps());

    run_saxpy(&device)?;
    Ok(())
}
