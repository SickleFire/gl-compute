mod common;

use common::with_device;
use gl_compute::{BufferUsage, ComputeError};

#[test]
fn buffer_round_trip() {
    with_device(|device| {
        let buf = device
            .buffer_from_slice(&[1.0f32, 2.0], BufferUsage::ReadWrite)
            .unwrap();
        assert_eq!(buf.read_vec().unwrap(), [1.0, 2.0]);
    });
}

#[test]
fn invalid_shader_is_an_error() {
    with_device(|device| {
        let result = device.create_kernel_from_glsl("not glsl");
        assert!(matches!(result, Err(ComputeError::ShaderCompile(_))));
    });
}
