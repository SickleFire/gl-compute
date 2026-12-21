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

const GRID_2D_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InputGrid {
    float data[];
} src_buf;

layout(std430, binding = 1) buffer OutputGrid {
    float data[];
} dst_buf;

uniform uint width;
uniform uint height;
uniform float scale;

void main() {
    uint gx = gl_GlobalInvocationID.x;
    uint gy = gl_GlobalInvocationID.y;

    if (gx >= width || gy >= height) {
        return;
    }

    uint idx = gy * width + gx;
    float neighbor_boost = float(gx + gy) * 0.1;
    dst_buf.data[idx] = src_buf.data[idx] * scale + neighbor_boost;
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
        .with_title("gl-compute grid_2d")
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

fn run_grid_2d(device: &ComputeDevice) -> Result<()> {
    const WIDTH: u32 = 300;
    const HEIGHT: u32 = 200;
    const LOCAL_X: u32 = 16;
    const LOCAL_Y: u32 = 16;
    let scale: f32 = 1.5;

    let total = (WIDTH as usize) * (HEIGHT as usize);
    let src_host: Vec<f32> = (0..total).map(|i| (i % 100) as f32).collect();

    let mut expected = vec![0.0_f32; total];
    for gy in 0..HEIGHT {
        for gx in 0..WIDTH {
            let idx = (gy * WIDTH + gx) as usize;
            let boost = (gx + gy) as f32 * 0.1;
            expected[idx] = src_host[idx] * scale + boost;
        }
    }

    let src_buf = device.buffer_from_slice(&src_host, BufferUsage::ReadOnly)?;
    let dst_buf = device.buffer_uninit::<f32>(total, BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(GRID_2D_GLSL)?;

    let groups_x = WIDTH.div_ceil(LOCAL_X);
    let groups_y = HEIGHT.div_ceil(LOCAL_Y);

    kernel
        .dispatch()
        .bind_buffer(0, &src_buf)
        .bind_buffer(1, &dst_buf)
        .set_uniform("width", WIDTH)
        .set_uniform("height", HEIGHT)
        .set_uniform("scale", scale)
        .run_2d(WIDTH as usize, HEIGHT as usize)?;

    device.finish()?;
    let actual = dst_buf.read_vec()?;

    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    println!(
        "Dispatched {}x{} grid in ({}, {}, 1) workgroups. Max diff vs CPU: {:.2e}",
        WIDTH, HEIGHT, groups_x, groups_y, max_diff
    );
    assert!(
        max_diff < 1e-4,
        "2D GPU output diverged: max_diff={max_diff}"
    );

    let bottom_right = ((HEIGHT - 1) * WIDTH + (WIDTH - 1)) as usize;
    println!(
        "2D grid verification passed! dst[0,0]={}, dst[{},{}]={}",
        actual[0],
        WIDTH - 1,
        HEIGHT - 1,
        actual[bottom_right]
    );

    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let holder = create_gl_context()?; // creates the context and makes it current

    let device =
        unsafe { ComputeDevice::from_loader_function(|name| holder.get_proc_address(name)) }?;

    run_grid_2d(&device)?;
    Ok(())
}
