// Each test binary uses only one of the two public functions.
#![allow(dead_code)]

use gl_compute::ComputeDevice;
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, Version};
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use raw_window_handle::HasWindowHandle;
use std::ffi::CString;
use std::num::NonZeroU32;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{mpsc, OnceLock};
use winit::event_loop::EventLoop;
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11;
use winit::window::WindowAttributes;

type Job = Box<dyn FnOnce(&ComputeDevice) + Send>;

/// Runs `test` on a desktop OpenGL 4.3 context.
pub fn with_device<F>(test: F)
where
    F: FnOnce(&ComputeDevice) + Send + 'static,
{
    static JOBS: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    let api = ContextApi::OpenGl(Some(Version::new(4, 3)));
    run_on(JOBS.get_or_init(|| spawn_gl_thread(api)), test);
}

/// Runs `test` on an OpenGL ES 3.1 context.
pub fn with_gles_device<F>(test: F)
where
    F: FnOnce(&ComputeDevice) + Send + 'static,
{
    static JOBS: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    let api = ContextApi::Gles(Some(Version::new(3, 1)));
    run_on(JOBS.get_or_init(|| spawn_gl_thread(api)), |device| {
        assert!(device.is_gles(), "expected an OpenGL ES context");
        test(device);
    });
}

fn spawn_gl_thread(api: ContextApi) -> mpsc::Sender<Job> {
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || gl_thread(api, rx).expect("GL setup failed"));
    tx
}

/// Runs `test` on the given GL thread and re-raises any panic here.
fn run_on<F>(jobs: &mpsc::Sender<Job>, test: F)
where
    F: FnOnce(&ComputeDevice) + Send + 'static,
{
    let (done_tx, done_rx) = mpsc::channel();
    jobs.send(Box::new(move |device: &ComputeDevice| {
        let result = catch_unwind(AssertUnwindSafe(|| test(device)));
        let _ = done_tx.send(result);
    }))
    .expect("GL thread is not running");

    if let Err(panic) = done_rx.recv().expect("GL thread stopped") {
        resume_unwind(panic);
    }
}

fn gl_thread(api: ContextApi, jobs: mpsc::Receiver<Job>) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let event_loop = EventLoop::builder().with_any_thread(true).build()?;
    #[cfg(target_os = "macos")]
    let event_loop = EventLoop::builder().build()?;
    let window_attrs = WindowAttributes::default().with_visible(false);

    let (window, config) = DisplayBuilder::new()
        .with_window_attributes(Some(window_attrs))
        .build(&event_loop, ConfigTemplateBuilder::new(), |mut configs| {
            configs.next().expect("no OpenGL config")
        })?;

    let window = window.expect("window was requested");
    let display = config.display();
    let handle = window.window_handle()?;
    let raw_window_handle = handle.as_raw();

    let context_attrs = ContextAttributesBuilder::new()
        .with_context_api(api)
        .build(Some(raw_window_handle));
    // SAFETY: `handle` belongs to `window`, which is still alive.
    let context = unsafe { display.create_context(&config, &context_attrs)? };

    let one = NonZeroU32::new(1).unwrap();
    let surface_attrs =
        SurfaceAttributesBuilder::<WindowSurface>::new().build(raw_window_handle, one, one);
    // SAFETY: as above.
    let surface = unsafe { display.create_window_surface(&config, &surface_attrs)? };
    let _context = context.make_current(&surface)?;

    // SAFETY: the context stays current on this thread for its whole life.
    let device = unsafe {
        ComputeDevice::from_loader_function(|symbol| {
            let c_str = CString::new(symbol).expect("invalid GL symbol name");
            display.get_proc_address(&c_str).cast()
        })
    }?;

    for job in jobs {
        job(&device);
    }
    Ok(())
}
