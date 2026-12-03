use gl_compute::ComputeDevice;
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{
    ContextApi, ContextAttributesBuilder, PossiblyCurrentContext, Version,
};
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use raw_window_handle::HasRawWindowHandle;
use std::ffi::CString;
use std::num::NonZeroU32;
use std::sync::{Mutex, OnceLock};
use winit::event_loop::EventLoop;
use winit::window::{Window, WindowAttributes};

pub struct TestDevice {
    pub device: ComputeDevice,
    _event_loop: EventLoop<()>,
    _window: Window,
    _surface: Surface<WindowSurface>,
    _context: PossiblyCurrentContext,
}

fn build_event_loop() -> std::result::Result<EventLoop<()>, Box<dyn std::error::Error>> {
    let mut builder = EventLoop::builder();

    #[cfg(target_os = "windows")]
    {
        use winit::platform::windows::EventLoopBuilderExtWindows;
        builder.with_any_thread(true);
    }

    Ok(builder.build()?)
}

fn create_test_device_inner() -> std::result::Result<TestDevice, Box<dyn std::error::Error>> {
    let event_loop = build_event_loop()?;
    let template_builder = ConfigTemplateBuilder::new();
    let window_attrs = WindowAttributes::default()
        .with_title("gl-compute-tests")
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
    let raw_window_handle = window.raw_window_handle()?;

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
    let context = not_current.make_current(&surface)?;

    // SAFETY: OpenGL context is current on this thread and `gl_display` stays alive.
    let gl = unsafe {
        glow::Context::from_loader_function(|symbol| {
            let c_str = CString::new(symbol).expect("invalid GL symbol name");
            gl_display.get_proc_address(&c_str).cast()
        })
    };

    let device = ComputeDevice::new(gl)?;

    Ok(TestDevice {
        device,
        _event_loop: event_loop,
        _window: window,
        _surface: surface,
        _context: context,
    })
}

pub fn create_test_device() -> std::result::Result<TestDevice, Box<dyn std::error::Error>> {
    static INIT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let mutex = INIT_LOCK.get_or_init(|| Mutex::new(()));
    let _guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    create_test_device_inner()
}
