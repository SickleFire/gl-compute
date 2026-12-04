use gl_compute::{BufferUsage, ComputeDevice, Result};
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, PossiblyCurrentContext, Version};
use glutin::display::{Display, GetGlDisplay};
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use raw_window_handle::HasWindowHandle;
use std::ffi::CString;
use std::num::NonZeroU32;
use winit::event_loop::EventLoop;
use winit::window::{Window, WindowAttributes};

const REDUCTION_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InputData {
    float data[];
} src_buf;

layout(std430, binding = 1) buffer OutputData {
    float data[];
} dst_buf;

uniform uint len;

// Shared memory for workgroup reduction
shared float sdata[256];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint idx = gl_GlobalInvocationID.x;

    // Load data into shared memory with boundary check
    if (idx < len) {
        sdata[tid] = src_buf.data[idx];
    } else {
        sdata[tid] = 0.0;
    }
    barrier();

    // Do reduction in shared memory (tree-based reduction)
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier();
    }

    // Write result for this workgroup to the output buffer
    if (tid == 0) {
        dst_buf.data[gl_WorkGroupID.x] = sdata[0];
    }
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
        .with_title("gl-compute reduction")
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

fn run_reduction(device: &ComputeDevice) -> Result<()> {
    const N: usize = 16384; // 16K elements
    const LOCAL_SIZE_X: u32 = 256;

    let input: Vec<f32> = (1..=N).map(|i| (i % 7) as f32).collect();
    let expected_sum: f32 = input.iter().sum();

    let src_buf = device.buffer_from_slice(&input, BufferUsage::ReadOnly)?;
    
    // Number of workgroups
    let num_groups = (N as u32).div_ceil(LOCAL_SIZE_X);
    let intermediate_buf = device.buffer_uninit::<f32>(num_groups as usize, BufferUsage::ReadWrite)?;
    
    let kernel = device.create_kernel_from_glsl(REDUCTION_GLSL)?;

    // Pass 1: Reduce 16384 elements into 64 workgroup partial sums
    kernel
        .dispatch()
        .bind_buffer(0, &src_buf)
        .bind_buffer(1, &intermediate_buf)
        .set_uniform("len", N as u32)?
        .run_1d(N as u32)?;

    device.finish();
    let partial_sums = intermediate_buf.read_vec()?;
    let gpu_sum: f32 = partial_sums.iter().sum();

    println!(
        "Reduction over {} elements completed in {} workgroups.",
        N, num_groups
    );
    println!("Expected sum: {}, GPU sum: {}", expected_sum, gpu_sum);

    assert!(
        (gpu_sum - expected_sum).abs() < 1e-2,
        "Reduction result diverged: gpu_sum={gpu_sum}, expected={expected_sum}"
    );

    println!("Parallel reduction verification passed!");
    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let holder = create_gl_context()?;
    let device =
        unsafe { ComputeDevice::from_loader_function(|name| holder.get_proc_address(name)) }?;

    run_reduction(&device)?;
    Ok(())
}
