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
fn asynchronous_readback_is_a_snapshot_and_can_be_polled() {
    with_device(|device| {
        let mut buf = device
            .buffer_from_slice(&[1.0f32, 2.0, 3.0], BufferUsage::ReadWrite)
            .unwrap();
        let kernel = device
            .create_kernel_from_glsl(
                "#version 430 core
                layout(local_size_x = 1) in;
                layout(std430, binding = 0) buffer Data { float data[]; };
                void main() { data[gl_GlobalInvocationID.x] *= 2.0; }",
            )
            .unwrap();
        kernel.dispatch().bind_buffer(0, &buf).run_1d(3).unwrap();

        let mut readback = buf.read_range_async(1, 2).unwrap();
        buf.write(0, &[9.0]).unwrap();

        readback.flush().unwrap();
        let data = match readback.try_wait().unwrap() {
            Some(data) => data.to_vec(),
            None => readback.wait().unwrap().to_vec(),
        };
        assert_eq!(data, [4.0, 6.0]);
        assert!(matches!(
            buf.read_range_async(3, 1),
            Err(ComputeError::OutOfBounds { .. })
        ));

        let empty = device
            .buffer_uninit::<f32>(0, BufferUsage::ReadWrite)
            .unwrap();
        let mut empty_readback = empty.read_async().unwrap();
        assert_eq!(empty_readback.wait().unwrap(), []);
    });
}

#[test]
fn invalid_shader_is_an_error() {
    with_device(|device| {
        let result = device.create_kernel_from_glsl("not glsl");
        assert!(matches!(result, Err(ComputeError::ShaderCompile(_))));
    });
}
