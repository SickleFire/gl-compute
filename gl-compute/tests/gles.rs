mod common;

use common::with_gles_device;
use gl_compute::{BufferUsage, ImageFormat};

const DOUBLE_BODY: &str = r#"
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Data { float data[]; };
uniform uint len;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < len) data[i] *= 2.0;
}
"#;

#[test]
fn reports_gles() {
    with_gles_device(|device| {
        assert!(device.is_gles());
        assert_eq!(device.glsl_version_header(), "#version 310 es\n");
    });
}

#[test]
fn portable_kernel_runs() {
    with_gles_device(|device| {
        let input: Vec<f32> = (0..300).map(|i| i as f32).collect();
        let buf = device
            .buffer_from_slice(&input, BufferUsage::ReadWrite)
            .unwrap();
        let kernel = device.create_kernel_portable(DOUBLE_BODY).unwrap();

        kernel
            .dispatch()
            .bind_buffer(0, &buf)
            .set_uniform("len", 300_u32)
            .run_1d(300)
            .unwrap();
        device.finish().unwrap();

        let expected: Vec<f32> = input.iter().map(|v| v * 2.0).collect();
        assert_eq!(buf.read_vec().unwrap(), expected);
        assert_eq!(buf.read_range(10, 2).unwrap(), [20.0, 22.0]);
    });
}

#[test]
fn mapped_roundtrip() {
    with_gles_device(|device| {
        let mut buf = device
            .buffer_from_slice(&[1.0_f32, 2.0], BufferUsage::ReadWrite)
            .unwrap();
        buf.map_read_write().unwrap()[0] = 5.0;
        assert_eq!(&*buf.map_read().unwrap(), &[5.0, 2.0]);
    });
}

#[test]
fn asynchronous_readback_works_on_gles() {
    with_gles_device(|device| {
        let buf = device
            .buffer_from_slice(&[3.0_f32, 4.0], BufferUsage::ReadWrite)
            .unwrap();
        let mut readback = buf.read_async().unwrap();
        readback.flush().unwrap();
        assert_eq!(readback.wait().unwrap(), [3.0, 4.0]);
    });
}

#[test]
fn storage_image_transfer_works_on_gles() {
    with_gles_device(|device| {
        let source = device
            .create_storage_image_2d(1, 1, ImageFormat::Rgba8)
            .unwrap();
        let destination = device
            .create_storage_image_2d(1, 1, ImageFormat::Rgba8)
            .unwrap();
        source.upload(&[1, 2, 3, 4]).unwrap();
        destination.copy_from(&source).unwrap();
        assert_eq!(destination.download().unwrap(), [1, 2, 3, 4]);
    });
}
