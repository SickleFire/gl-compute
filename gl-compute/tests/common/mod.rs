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
use winit::platform::windows::EventLoopBuilderExtWindows;
use winit::window::WindowAttributes;

type Job = Box<dyn FnOnce(&ComputeDevice) + Send>;

/// Runs `test` on the shared GL thread and re-raises any panic here.
pub fn with_device<F>(test: F)
where
    F: FnOnce(&ComputeDevice) + Send + 'static,
{
    static GL_THREAD: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    let jobs = GL_THREAD.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::spawn(move || gl_thread(rx).expect("GL setup failed"));
        tx
    });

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

fn gl_thread(jobs: mpsc::Receiver<Job>) -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::builder().with_any_thread(true).build()?;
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
        .with_context_api(ContextApi::OpenGl(Some(Version::new(4, 3))))
        .build(Some(raw_window_handle));
    // SAFETY: `handle` belongs to `window`, which is still alive.
    let context = unsafe { display.create_context(&config, &context_attrs)? };

    let one = NonZeroU32::new(1).unwrap();
    let surface_attrs = SurfaceAttributesBuilder::<WindowSurface>::new().build(raw_window_handle, one, one);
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
