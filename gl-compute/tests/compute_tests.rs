mod common;

use common::with_device;
use gl_compute::{
    BufferUsage, ComputeDevice, ComputeError, ImageAccess, ImageFormat, PingPong, ShaderSource,
    Uniform,
};

const SCALE_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer DataBuf {
    float data[];
} buf;

uniform float factor;
uniform uint len;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= len) {
        return;
    }
    buf.data[idx] = buf.data[idx] * factor;
}
"#;

const UNIFORMS_GLSL: &str = r#"
#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Out { float data[]; };

uniform ivec2 i2; uniform ivec3 i3; uniform ivec4 i4;
uniform uvec2 u2; uniform uvec3 u3; uniform uvec4 u4;
uniform bool flag;
uniform mat4 m;

int n = 0;
void put(float v) { data[n++] = v; }

void main() {
    for (int i = 0; i < 2; i++) put(float(i2[i]));
    for (int i = 0; i < 3; i++) put(float(i3[i]));
    for (int i = 0; i < 4; i++) put(float(i4[i]));
    for (int i = 0; i < 2; i++) put(float(u2[i]));
    for (int i = 0; i < 3; i++) put(float(u3[i]));
    for (int i = 0; i < 4; i++) put(float(u4[i]));
    put(flag ? 1.0 : 0.0);
    vec4 p = m * vec4(1.0, 2.0, 3.0, 1.0);
    for (int i = 0; i < 4; i++) put(p[i]);
}
"#;

const PING_PONG_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer In  { float data[]; } src;
layout(std430, binding = 1) writeonly buffer Out { float data[]; } dst;

uniform uint len;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= len) {
        return;
    }
    dst.data[idx] = src.data[idx] + 1.0;
}
"#;

const ADD_BIAS_GLSL: &str = r#"
#version 430 core

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer DataBuf {
    float data[];
} buf;

uniform float bias;
uniform uint len;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= len) {
        return;
    }
    buf.data[idx] = buf.data[idx] + bias;
}
"#;

const SHADER_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../shaders");

fn shader_path(name: &str) -> String {
    format!("{SHADER_DIR}/{name}")
}

fn check_buffer_write_and_read_roundtrip(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let initial: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut buf = device.buffer_from_slice(&initial, BufferUsage::ReadWrite)?;

    assert_eq!(buf.len(), 6);
    assert!(!buf.is_empty());
    assert_eq!(buf.byte_len(), 6 * std::mem::size_of::<f32>());

    buf.write(2, &[30.0, 40.0])?;

    let read_vec = buf.read_vec()?;
    assert_eq!(read_vec, vec![1.0, 2.0, 30.0, 40.0, 5.0, 6.0]);

    let mut into_slice = vec![0.0_f32; 6];
    buf.read_into(&mut into_slice)?;
    assert_eq!(into_slice, read_vec);

    Ok(())
}

fn check_buffer_out_of_bounds_errors(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = device.buffer_from_slice(&[10_i32, 20_i32, 30_i32], BufferUsage::ReadWrite)?;

    let write_err = buf.write(2, &[99, 100]).unwrap_err();
    match write_err {
        ComputeError::OutOfBounds {
            offset,
            len,
            capacity,
        } => {
            assert_eq!(offset, 2);
            assert_eq!(len, 2);
            assert_eq!(capacity, 3);
        }
        other => panic!("expected ComputeError::OutOfBounds, got {other:?}"),
    }

    let mut wrong_size = vec![0_i32; 2];
    let read_err = buf.read_into(&mut wrong_size).unwrap_err();
    match read_err {
        ComputeError::OutOfBounds {
            offset,
            len,
            capacity,
        } => {
            assert_eq!(offset, 0);
            assert_eq!(len, 2);
            assert_eq!(capacity, 3);
        }
        other => panic!("expected ComputeError::OutOfBounds, got {other:?}"),
    }

    Ok(())
}

fn check_buffer_copy_clear_and_reset(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let source = device.buffer_from_slice(&[1_u32, 2, 3, 4], BufferUsage::ReadWrite)?;
    let mut destination = device.buffer_from_slice(&[0_u32; 4], BufferUsage::ReadWrite)?;
    destination.copy_from(&source, 1, 0, 3)?;
    assert_eq!(destination.read_vec()?, [2, 3, 4, 0]);

    destination.clear(7)?;
    assert_eq!(destination.read_vec()?, [7; 4]);
    destination.reset()?;
    assert_eq!(destination.read_vec()?, [0; 4]);
    assert!(matches!(
        destination.copy_from(&source, 3, 0, 2),
        Err(ComputeError::OutOfBounds { .. })
    ));
    Ok(())
}

fn check_indirect_dispatch_and_buffer_range(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let alignment = device.caps().shader_storage_buffer_offset_alignment as usize;
    let element_offset = alignment / std::mem::size_of::<u32>();
    let mut data = vec![0_u32; element_offset + 1];
    data[element_offset] = 5;
    let buffer = device.buffer_from_slice(&data, BufferUsage::ReadWrite)?;
    let command = device.buffer_from_slice(&[[1_u32, 1, 1]], BufferUsage::ReadOnly)?;
    let kernel = device.create_kernel_from_glsl(
        "#version 430 core
        layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Data { uint value[]; };
        void main() { value[0] += 3; }",
    )?;

    kernel
        .dispatch()
        .bind_buffer_range(0, &buffer, element_offset, 1)
        .run_indirect(&command, 0)?;
    assert_eq!(buffer.read_range(element_offset, 1)?, [8]);

    let misaligned =
        device.buffer_from_slice(&vec![0_u8; alignment + 2], BufferUsage::ReadWrite)?;
    assert!(matches!(
        kernel
            .dispatch()
            .bind_buffer_range(0, &misaligned, alignment + 1, 1)
            .run_groups(1, 1, 1),
        Err(ComputeError::BufferRangeMisaligned { .. })
    ));
    assert!(matches!(
        kernel.dispatch().run_indirect(&command, 4),
        Err(ComputeError::OutOfBounds { .. })
    ));
    Ok(())
}

fn check_zero_length_buffer_operations(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let empty_from_slice = device.buffer_from_slice::<f32>(&[], BufferUsage::ReadOnly)?;
    let mut empty_uninit = device.buffer_uninit::<f32>(0, BufferUsage::ReadWrite)?;

    assert_eq!(empty_from_slice.len(), 0);
    assert!(empty_from_slice.is_empty());
    assert_eq!(empty_from_slice.byte_len(), 0);
    assert_eq!(empty_from_slice.read_vec()?, Vec::<f32>::new());

    assert_eq!(empty_uninit.len(), 0);
    assert!(empty_uninit.is_empty());
    empty_uninit.write(0, &[])?;
    let mut empty_out: [f32; 0] = [];
    empty_uninit.read_into(&mut empty_out)?;

    Ok(())
}

fn check_zero_and_repeated_dispatch_operations(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[1.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    for result in [
        kernel.dispatch().run_1d(0),
        kernel.dispatch().run_2d(0, 1),
        kernel.dispatch().run_3d(1, 1, 0),
        kernel.dispatch().run_groups(0, 1, 1),
    ] {
        assert!(matches!(
            result,
            Err(ComputeError::InvalidDispatchDimensions)
        ));
    }

    for factor in [2.0_f32, 3.0, 4.0] {
        kernel
            .dispatch()
            .bind_buffer(0, &buf)
            .set_uniform("factor", factor)
            .set_uniform("len", 1_u32)
            .run_1d(1)?;
    }
    device.finish()?;
    assert_eq!(buf.read_vec()?, [24.0]);
    Ok(())
}

fn check_mapped_out_of_bounds_errors(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = device.buffer_from_slice(&[1_u32, 2, 3], BufferUsage::ReadWrite)?;

    assert!(matches!(
        buf.read_range(2, 2),
        Err(ComputeError::OutOfBounds {
            offset: 2,
            len: 2,
            capacity: 3
        })
    ));
    assert!(matches!(
        buf.write(usize::MAX, &[]),
        Err(ComputeError::OutOfBounds { .. })
    ));

    {
        let mut mapped = buf.map_write()?;
        assert!(matches!(
            mapped.write(2, &[4, 5]),
            Err(ComputeError::OutOfBounds {
                offset: 2,
                len: 2,
                capacity: 3
            })
        ));
    }

    Ok(())
}

fn check_resource_lifetime_is_owned_by_resources(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let buffer = {
        let cloned_device = device.clone();
        cloned_device.buffer_from_slice(&[4_u32, 8, 15], BufferUsage::ReadWrite)?
    };

    assert_eq!(buffer.read_vec()?, [4, 8, 15]);
    drop(buffer);

    let kernel = device.create_kernel_from_glsl(
        "#version 430 core
        layout(local_size_x = 1) in;
        void main() {}",
    )?;
    drop(kernel);
    device.finish()?;
    Ok(())
}

fn check_shader_edge_cases(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let no_resource_kernel = device.create_kernel_from_glsl(
        "#version 430 core
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {}",
    )?;
    assert_eq!(no_resource_kernel.local_size(), [1, 1, 1]);
    no_resource_kernel.dispatch().run_groups(1, 1, 1)?;

    let invalid_local_size = device.create_kernel_from_glsl(
        "#version 430 core
        layout(local_size_x = 0) in;
        void main() {}",
    );
    assert!(matches!(
        invalid_local_size,
        Err(ComputeError::ShaderCompile(_))
    ));
    Ok(())
}

fn check_non_multiple_of_256_dispatch(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 777;
    let factor: f32 = 3.0;

    let input: Vec<f32> = (0..N).map(|i| i as f32 + 1.0).collect();
    let expected: Vec<f32> = input.iter().map(|&v| v * factor).collect();

    let buf = device.buffer_from_slice(&input, BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("factor", factor)
        .set_uniform("len", N as u32)
        .run_1d(N)?;

    device.finish()?;
    let actual = buf.read_vec()?;

    assert_eq!(actual.len(), N);
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() < 1e-5,
            "mismatch at index {i}: actual={a}, expected={e}"
        );
    }

    Ok(())
}

fn check_local_size(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let scale = device.create_kernel_from_glsl(SCALE_GLSL)?;
    assert_eq!(scale.local_size(), [256, 1, 1]);

    // Only `local_size_x` is declared; y and z default to 1.
    let uniforms = device.create_kernel_from_glsl(UNIFORMS_GLSL)?;
    assert_eq!(uniforms.local_size(), [1, 1, 1]);
    Ok(())
}

fn check_invalid_shader(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let result = device.create_kernel_from_glsl("not glsl");
    assert!(matches!(result, Err(ComputeError::ShaderCompile(_))));
    Ok(())
}

fn check_shader_compile_diagnostics_include_source_context(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let source = ShaderSource::new(
        r#"#version 430 core
layout(local_size_x = 1) in;
void main() {
    undefined_function();
}
"#,
    )
    .with_name("diagnostic.comp");

    match device.create_kernel_from_source(&source) {
        Err(ComputeError::ShaderCompile(message)) => {
            assert!(message.contains("diagnostic.comp"));
            assert!(
                message.contains("undefined_function"),
                "compile diagnostic omitted the offending identifier: {message}"
            );
        }
        Err(other) => panic!("expected ShaderCompile, got {other:?}"),
        Ok(_) => panic!("shader with an undefined function compiled"),
    }

    Ok(())
}

fn check_thread_confined_context_operations(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let clone = device.clone();
    let buffer = clone.buffer_from_slice(&[2_u32, 4], BufferUsage::ReadWrite)?;
    let kernel = clone.create_kernel_from_glsl(
        r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { uint values[]; };
void main() {
    values[gl_GlobalInvocationID.x] *= 3u;
}"#,
    )?;

    kernel.dispatch().bind_buffer(0, &buffer).run_1d(2)?;
    clone.finish()?;
    assert_eq!(buffer.read_vec()?, [6, 12]);

    drop(kernel);
    drop(buffer);
    clone.finish()?;
    Ok(())
}

fn check_missing_uniform(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    assert!(kernel.has_uniform("factor"));
    assert!(!kernel.has_uniform("nope"));

    // Builder errors are deferred and surface at `run_*`.
    let result = kernel.dispatch().set_uniform("nope", 1.0f32).run_1d(1);
    assert!(matches!(result, Err(ComputeError::UniformNotFound { .. })));
    Ok(())
}

fn check_uniform_type_mismatch(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let result = kernel.dispatch().set_uniform("factor", 1_i32).run_1d(1);
    assert!(matches!(
        result,
        Err(ComputeError::UniformTypeMismatch { .. })
    ));
    Ok(())
}

fn check_typed_uniform_handle(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[3.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let factor_uniform: Uniform<f32> = kernel.uniform("factor")?;
    let len_uniform: Uniform<u32> = kernel.uniform("len")?;

    kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform(&factor_uniform, 2.0_f32)
        .set_uniform(&len_uniform, 1_u32)
        .set_uniform_if_present(&factor_uniform, 3.0_f32)
        .run_1d(1)?;

    device.finish()?;
    let actual = buf.read_vec()?;
    assert_eq!(actual, vec![9.0_f32]); // 3.0 * 3.0 = 9.0
    Ok(())
}

fn check_typed_uniform_type_checked_at_creation(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    // `factor` is a float: wrong types are rejected when the handle is created.
    assert!(matches!(
        kernel.uniform::<[f32; 3]>("factor"),
        Err(ComputeError::UniformTypeMismatch { .. })
    ));
    assert!(matches!(
        kernel.uniform::<i32>("factor"),
        Err(ComputeError::UniformTypeMismatch { .. })
    ));

    // Unknown names are still reported.
    assert!(matches!(
        kernel.uniform::<f32>("nope"),
        Err(ComputeError::UniformNotFound { .. })
    ));

    // Unsuffixed integer literals may still feed a `uint` uniform.
    assert!(kernel.uniform::<i32>("len").is_ok());
    Ok(())
}

fn check_uniform_handle_rejected_by_other_kernel(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let a = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let b = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let handle: Uniform<f32> = a.uniform("factor")?;

    let result = b.dispatch().set_uniform(&handle, 1.0_f32).run_1d(1);
    assert!(matches!(
        result,
        Err(ComputeError::UniformKernelMismatch { .. })
    ));

    Ok(())
}

fn check_dispatch_rejects_zero_dimensions(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    for result in [
        kernel.dispatch().run_groups(0, 1, 1),
        kernel.dispatch().run_1d(0),
        kernel.dispatch().run_2d(0, 1),
        kernel.dispatch().run_2d(1, 0),
        kernel.dispatch().run_3d(1, 1, 0),
    ] {
        assert!(matches!(
            result,
            Err(ComputeError::InvalidDispatchDimensions)
        ));
    }

    Ok(())
}

fn check_builder_error_prevents_dispatch(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[2.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    let result = kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("factor", 3.0_f32)
        .set_uniform("nope", 1.0_f32)
        .set_uniform("len", 1_u32)
        .run_1d(1);
    assert!(matches!(result, Err(ComputeError::UniformNotFound { .. })));

    // Nothing was dispatched.
    device.finish()?;
    assert_eq!(buf.read_vec()?, [2.0]);
    Ok(())
}

fn check_first_builder_error_wins(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[1.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let max = device.caps().max_shader_storage_buffer_bindings;

    let result = kernel
        .dispatch()
        .bind_buffer(max, &buf)
        .set_uniform("nope", 1.0_f32)
        .run_1d(1);
    assert!(matches!(result, Err(ComputeError::InvalidBinding { .. })));
    Ok(())
}

fn check_read_range(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[1_u32, 2, 3, 4], BufferUsage::ReadWrite)?;
    assert_eq!(buf.read_range(1, 2)?, [2, 3]);
    assert!(buf.read_range(4, 0)?.is_empty());
    assert!(buf.read_range(3, 2).is_err());
    Ok(())
}

fn check_uniform_variants(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[0.0_f32; 23], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(UNIFORMS_GLSL)?;

    // Column-major: the translation is in elements 12..15.
    let translate: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 1.0,
    ];

    kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("i2", [-1_i32, -2])
        .set_uniform("i3", [-3_i32, -4, -5])
        .set_uniform("i4", [-6_i32, -7, -8, -9])
        .set_uniform("u2", [1_u32, 2])
        .set_uniform("u3", [3_u32, 4, 5])
        .set_uniform("u4", [6_u32, 7, 8, 9])
        .set_uniform("flag", true)
        .set_uniform("m", translate)
        .run_1d(1)?;

    assert_eq!(
        buf.read_vec()?,
        [
            -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            7.0, 8.0, 9.0, 1.0, 11.0, 22.0, 33.0, 1.0,
        ]
    );
    Ok(())
}

fn check_shader_source_arrays_ubo_and_metadata(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let source = ShaderSource::new(
        r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Output { float data[]; };
uniform float weights[3];
layout(std140, binding = 1) uniform Params { vec4 multiplier; };
#include "scale.glsl"
void main() {
    uint i = gl_GlobalInvocationID.x;
    data[i] = scale_value(weights[i] * multiplier.x);
}
"#,
    )
    .with_name("specialized.comp")
    .define("FACTOR", "3.0")
    .include(
        "scale.glsl",
        "float scale_value(float value) { return value * FACTOR; }",
    );
    let kernel = device.create_kernel_from_source(&source)?;
    let output = device.buffer_from_slice(&[0.0_f32; 3], BufferUsage::ReadWrite)?;

    let metadata = kernel.metadata();
    assert_eq!(metadata.local_size, [1, 1, 1]);
    assert!(metadata
        .uniforms
        .iter()
        .any(|uniform| uniform.name == "weights"
            && uniform.glsl_type == "float"
            && uniform.array_size == 3));
    assert!(metadata
        .uniform_blocks
        .iter()
        .any(|block| block.name == "Params" && block.binding == 1 && block.byte_size == 16));

    let alignment = device.caps().uniform_buffer_offset_alignment as usize;
    let offset = alignment;
    let mut bytes = vec![0_u8; offset + 16];
    bytes[offset..offset + 4].copy_from_slice(&2.0_f32.to_ne_bytes());
    let params = device.buffer_from_slice(&bytes, BufferUsage::ReadOnly)?;

    let too_many = kernel
        .dispatch()
        .set_uniform_array("weights", &[1.0_f32, 2.0, 3.0, 4.0])
        .run_1d(3);
    assert!(matches!(
        too_many,
        Err(ComputeError::UniformArrayLengthMismatch { .. })
    ));

    kernel
        .dispatch()
        .bind_buffer(0, &output)
        .bind_uniform_block_range("Params", &params, offset, 16)
        .set_uniform_array("weights", &[1.0_f32, 2.0, 3.0])
        .run_1d(3)?;
    assert_eq!(output.read_vec()?, [6.0, 12.0, 18.0]);
    Ok(())
}

fn check_set_uniform_if_present(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[2.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform_if_present("nope", 1.0_f32) // ignored
        .set_uniform_if_present("factor", 3.0_f32) // applied
        .set_uniform("len", 1_u32)
        .run_1d(1)?;

    assert_eq!(buf.read_vec()?, [6.0]);
    Ok(())
}

fn check_no_barrier(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let a = device.buffer_from_slice(&[1.0_f32], BufferUsage::ReadWrite)?;
    let b = device.buffer_from_slice(&[2.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    // Independent passes: neither touches the other's buffer.
    for buf in [&a, &b] {
        kernel
            .dispatch()
            .bind_buffer(0, buf)
            .set_uniform("factor", 10.0_f32)
            .set_uniform("len", 1_u32)
            .no_barrier()
            .run_1d(1)?;
    }
    device.memory_barrier(gl_compute::Barrier::BUFFER_UPDATE)?;

    assert_eq!(a.read_vec()?, [10.0]);
    assert_eq!(b.read_vec()?, [20.0]);
    Ok(())
}

fn check_invalid_binding(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let buf = device.buffer_from_slice(&[1.0_f32], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let max = device.caps().max_shader_storage_buffer_bindings;

    let result = kernel.dispatch().bind_buffer(max, &buf).run_1d(1);
    assert!(matches!(result, Err(ComputeError::InvalidBinding { .. })));
    Ok(())
}

fn check_workgroup_count_exceeded(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let caps = device.caps();
    assert!(caps.max_work_group_size.iter().all(|&limit| limit > 0));
    assert!(caps.max_work_group_count.iter().all(|&limit| limit > 0));
    assert!(caps.max_work_group_invocations > 0);

    let buf = device.buffer_from_slice(&[1.0_f32; 256], BufferUsage::ReadWrite)?;
    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;

    let max_x = caps.max_work_group_count[0];
    let over_limit_x = max_x
        .checked_add(1)
        .expect("hardware limit fits below u32::MAX");

    let err = kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("factor", 2.0_f32)
        .set_uniform("len", 256_u32)
        .run_groups(over_limit_x, 1, 1)
        .unwrap_err();

    match err {
        ComputeError::WorkGroupCountExceeded { requested, max } => {
            assert_eq!(requested, [over_limit_x, 1, 1]);
            assert_eq!(max, device.caps().max_work_group_count);
        }
        other => panic!("expected ComputeError::WorkGroupCountExceeded, got {other:?}"),
    }

    Ok(())
}

fn check_chained_multipass_with_barrier(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 1024;
    let factor: f32 = 2.0;
    let bias: f32 = 5.5;

    let input: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let expected: Vec<f32> = input.iter().map(|&v| v * factor + bias).collect();

    let buf = device.buffer_from_slice(&input, BufferUsage::ReadWrite)?;
    let scale_kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    let bias_kernel = device.create_kernel_from_glsl(ADD_BIAS_GLSL)?;

    // Pass 1: scale in-place with explicit SHADER_STORAGE barrier before Pass 2 reads it
    scale_kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("factor", factor)
        .set_uniform("len", N as u32)
        .barrier(gl_compute::Barrier::SHADER_STORAGE)
        .run_1d(N)?;

    // Pass 2: add bias to the updated storage buffer contents
    bias_kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("bias", bias)
        .set_uniform("len", N as u32)
        .run_1d(N)?;

    device.finish()?;
    let actual = buf.read_vec()?;

    assert_eq!(actual.len(), N);
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() < 1e-5,
            "mismatch at index {i}: actual={a}, expected={e}"
        );
    }

    Ok(())
}

fn run_ping_pong_steps(
    device: &ComputeDevice,
    n: usize,
    steps: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let initial: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let a = device.buffer_from_slice(&initial, BufferUsage::ReadWrite)?;
    // Back buffer starts with the same data, in case a kernel only updates some elements.
    let b = device.buffer_from_slice(&initial, BufferUsage::ReadWrite)?;
    let mut pp = PingPong::new(a, b)?;
    let kernel = device.create_kernel_from_glsl(PING_PONG_GLSL)?;

    for _ in 0..steps {
        kernel
            .dispatch()
            .bind_buffer(0, pp.front())
            .bind_buffer(1, pp.back())
            .set_uniform("len", n as u32)
            .run_1d(n)?;
        pp.swap();
    }

    Ok(pp.front().read_vec()?)
}

fn check_ping_pong_odd_and_even_steps(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 777; // not a multiple of 256, exercises the bounds check
    for steps in [0, 1, 2, 3, 4, 7] {
        let actual = run_ping_pong_steps(device, N, steps)?;
        for (i, a) in actual.iter().enumerate() {
            let expected = i as f32 + steps as f32;
            assert!(
                (a - expected).abs() < 1e-5,
                "steps={steps}, index {i}: actual={a}, expected={expected}"
            );
        }
    }
    Ok(())
}

fn check_ping_pong_swap_exposes_other_buffer(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let a = device.buffer_from_slice(&[1.0_f32, 1.0], BufferUsage::ReadWrite)?;
    let b = device.buffer_from_slice(&[2.0_f32, 2.0], BufferUsage::ReadWrite)?;
    let mut pp = PingPong::new(a, b)?;

    assert_eq!(pp.front().read_vec()?, [1.0, 1.0]);
    assert_eq!(pp.back().read_vec()?, [2.0, 2.0]);

    pp.swap();
    assert_eq!(pp.front().read_vec()?, [2.0, 2.0]);
    assert_eq!(pp.back().read_vec()?, [1.0, 1.0]);

    pp.swap();
    assert_eq!(pp.front().read_vec()?, [1.0, 1.0]);
    Ok(())
}

fn check_ping_pong_cpu_updates_are_checked(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let a = device.buffer_from_slice(&[1.0_f32, 2.0, 3.0], BufferUsage::ReadWrite)?;
    let b = device.buffer_from_slice(&[4.0_f32, 5.0, 6.0], BufferUsage::ReadWrite)?;
    let mut pp = PingPong::new(a, b)?;

    pp.write_front(1, &[10.0, 11.0])?;
    pp.write_back(0, &[12.0])?;
    assert_eq!(pp.front().read_vec()?, [1.0, 10.0, 11.0]);
    assert_eq!(pp.back().read_vec()?, [12.0, 5.0, 6.0]);

    assert!(matches!(
        pp.write_front(2, &[7.0, 8.0]),
        Err(ComputeError::OutOfBounds {
            offset: 2,
            len: 2,
            capacity: 3
        })
    ));

    pp.clear_back(9.0)?;
    assert_eq!(pp.back().read_vec()?, [9.0, 9.0, 9.0]);
    pp.swap();
    pp.clear_front(8.0)?;
    assert_eq!(pp.front().read_vec()?, [8.0, 8.0, 8.0]);
    Ok(())
}

fn check_ping_pong_length_mismatch(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let a = device.buffer_from_slice(&[0.0_f32; 4], BufferUsage::ReadWrite)?;
    let b = device.buffer_from_slice(&[0.0_f32; 5], BufferUsage::ReadWrite)?;
    assert!(matches!(
        PingPong::new(a, b),
        Err(ComputeError::BufferLengthMismatch { front: 4, back: 5 })
    ));
    Ok(())
}

fn check_ping_pong_rejects_read_only(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let a = device.buffer_from_slice(&[0.0_f32; 4], BufferUsage::ReadOnly)?;
    let b = device.buffer_from_slice(&[0.0_f32; 4], BufferUsage::ReadWrite)?;
    assert!(matches!(
        PingPong::new(a, b),
        Err(ComputeError::BufferInvalidUsage { .. })
    ));

    // The second buffer is checked too.
    let a = device.buffer_from_slice(&[0.0_f32; 4], BufferUsage::ReadWrite)?;
    let b = device.buffer_from_slice(&[0.0_f32; 4], BufferUsage::ReadOnly)?;
    assert!(matches!(
        PingPong::new(a, b),
        Err(ComputeError::BufferInvalidUsage { .. })
    ));
    Ok(())
}

fn check_missing_file_returns_io_error(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let result = device.create_kernel_from_file(shader_path("does_not_exist.comp"));
    assert!(matches!(result, Err(ComputeError::Io { .. })));
    Ok(())
}

fn check_loads_valid_comp_file(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    device.create_kernel_from_file(shader_path("double.comp"))?;
    Ok(())
}

fn check_broken_comp_file_fails_to_compile(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = shader_path("broken.comp");
    match device.create_kernel_from_file(&path) {
        Err(ComputeError::ShaderCompile(message)) => {
            assert!(message.contains("broken.comp"));
            assert!(message.contains("undefined_function"));
            Ok(())
        }
        Err(other) => panic!("expected ShaderCompile for {path}, got {other:?}"),
        Ok(_) => panic!("{path} compiled but should have failed"),
    }
}

fn check_mapped_roundtrip(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = device.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0], BufferUsage::ReadWrite)?;

    {
        let mut m = buf.map_read_write()?;
        m[1] = 20.0;
        for v in m.iter_mut() {
            *v += 1.0;
        }
    } // unmapped here

    assert_eq!(buf.read_vec()?, [2.0, 21.0, 4.0, 5.0]);

    {
        let m = buf.map_read()?;
        assert_eq!(&*m, &[2.0, 21.0, 4.0, 5.0]);
    }

    {
        let mut m = buf.map_write()?;
        m.write(2, &[40.0, 50.0])?;
        assert!(m.write(3, &[1.0, 2.0]).is_err());
    }
    assert_eq!(buf.read_vec()?, [2.0, 21.0, 40.0, 50.0]);
    Ok(())
}

fn check_mapped_zero_length(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = device.buffer_uninit::<f32>(0, BufferUsage::ReadWrite)?;
    assert!(buf.map_read()?.is_empty());
    assert!(buf.map_write()?.as_mut_slice().is_empty());
    assert!(buf.map_read_write()?.is_empty());
    Ok(())
}

fn check_mapped_write_then_dispatch(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    const N: usize = 300;
    let mut buf = device.buffer_uninit::<f32>(N, BufferUsage::ReadWrite)?;
    {
        let mut m = buf.map_write_discard()?;
        for (i, v) in m.as_mut_slice().iter_mut().enumerate() {
            *v = i as f32;
        }
    }

    let kernel = device.create_kernel_from_glsl(SCALE_GLSL)?;
    kernel
        .dispatch()
        .bind_buffer(0, &buf)
        .set_uniform("factor", 2.0_f32)
        .set_uniform("len", N as u32)
        .run_1d(N)?;
    device.finish()?;

    let m = buf.map_read()?;
    for (i, v) in m.iter().enumerate() {
        assert_eq!(*v, i as f32 * 2.0);
    }
    Ok(())
}

fn check_storage_image_dispatch(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    const GLSL: &str = r#"
#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba32f, binding = 0) uniform image2D outputImage;

void main() {
    imageStore(outputImage, ivec2(gl_GlobalInvocationID.xy), vec4(1.0));
}
"#;
    let image = device.create_storage_image_2d(8, 8, ImageFormat::Rgba32f)?;
    let kernel = device.create_kernel_from_glsl(GLSL)?;
    kernel
        .dispatch()
        .bind_image(0, &image, 0, ImageAccess::WriteOnly)
        .run_2d(8, 8)?;
    device.finish()?;
    Ok(())
}

fn check_storage_image_transfer_and_reset(
    device: &ComputeDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let source = device.create_storage_image_2d(2, 1, ImageFormat::Rgba8)?;
    let destination = device.create_storage_image_2d(2, 1, ImageFormat::Rgba8)?;
    let pixels = [1_u8, 2, 3, 4, 5, 6, 7, 8];
    source.upload(&pixels)?;
    destination.copy_from(&source)?;
    assert_eq!(destination.download()?, pixels);
    destination.clear(&[9, 10, 11, 12])?;
    assert_eq!(destination.download()?, [9, 10, 11, 12, 9, 10, 11, 12]);
    destination.reset()?;
    assert_eq!(destination.download()?, [0; 8]);
    assert!(matches!(
        source.upload(&[1, 2]),
        Err(ComputeError::ImageDataSizeMismatch { .. })
    ));

    for (format, pixel) in [
        (ImageFormat::R32ui, vec![1, 0, 0, 0]),
        (ImageFormat::Rgba32f, vec![0; 16]),
        (ImageFormat::Rgba32i, vec![2; 16]),
        (ImageFormat::Rgba32ui, vec![3; 16]),
    ] {
        let image = device.create_storage_image_2d(1, 1, format)?;
        image.upload(&pixel)?;
        assert_eq!(image.download()?, pixel);
    }

    let volume = device.create_storage_image_3d(1, 1, 2, ImageFormat::Rgba8)?;
    let volume_pixels = [11_u8, 12, 13, 14, 21, 22, 23, 24];
    volume.upload(&volume_pixels)?;
    assert_eq!(volume.download()?, volume_pixels);
    Ok(())
}

fn check_atomic_counter_dispatch(device: &ComputeDevice) -> Result<(), Box<dyn std::error::Error>> {
    const GLSL: &str = r#"
#version 430 core
layout(local_size_x = 64) in;
layout(binding = 0) uniform atomic_uint counter;

void main() {
    atomicCounterIncrement(counter);
}
"#;
    let mut counters = device.atomic_counter_buffer(1)?;
    let kernel = device.create_kernel_from_glsl(GLSL)?;
    kernel
        .dispatch()
        .bind_atomic_counter(0, &counters)
        .run_1d(64)?;
    device.finish()?;
    assert_eq!(counters.read()?, [64]);
    counters.clear(5)?;
    assert_eq!(counters.read()?, [5]);
    counters.reset()?;
    assert_eq!(counters.read()?, [0]);
    Ok(())
}

macro_rules! gpu_tests {
    ($($test:ident => $check:ident),* $(,)?) => {
        $(
            #[test]
            fn $test() {
                with_device(|device| $check(device).unwrap());
            }
        )*
    };
}

gpu_tests! {
    storage_image_dispatch => check_storage_image_dispatch,
    storage_image_transfer_and_reset => check_storage_image_transfer_and_reset,
    atomic_counter_dispatch => check_atomic_counter_dispatch,
    buffer_write_and_read_roundtrip => check_buffer_write_and_read_roundtrip,
    buffer_copy_clear_and_reset => check_buffer_copy_clear_and_reset,
    indirect_dispatch_and_buffer_range => check_indirect_dispatch_and_buffer_range,
    buffer_out_of_bounds_errors => check_buffer_out_of_bounds_errors,
    mapped_out_of_bounds_errors => check_mapped_out_of_bounds_errors,
    zero_length_buffer_operations => check_zero_length_buffer_operations,
    zero_and_repeated_dispatch_operations => check_zero_and_repeated_dispatch_operations,
    non_multiple_of_256_dispatch => check_non_multiple_of_256_dispatch,
    local_size => check_local_size,
    workgroup_count_exceeded => check_workgroup_count_exceeded,
    resource_lifetime_is_owned_by_resources => check_resource_lifetime_is_owned_by_resources,
    thread_confined_context_operations => check_thread_confined_context_operations,
    shader_edge_cases => check_shader_edge_cases,
    chained_multipass_with_barrier => check_chained_multipass_with_barrier,
    invalid_shader => check_invalid_shader,
    shader_compile_diagnostics_include_source_context => check_shader_compile_diagnostics_include_source_context,
    missing_uniform => check_missing_uniform,
    uniform_type_mismatch => check_uniform_type_mismatch,
    read_range => check_read_range,
    uniform_variants => check_uniform_variants,
    shader_source_arrays_ubo_and_metadata => check_shader_source_arrays_ubo_and_metadata,
    set_uniform_if_present => check_set_uniform_if_present,
    no_barrier => check_no_barrier,
    invalid_binding => check_invalid_binding,
    builder_error_prevents_dispatch => check_builder_error_prevents_dispatch,
    first_builder_error_wins => check_first_builder_error_wins,
    ping_pong_odd_and_even_steps => check_ping_pong_odd_and_even_steps,
    ping_pong_swap_exposes_other_buffer => check_ping_pong_swap_exposes_other_buffer,
    ping_pong_cpu_updates_are_checked => check_ping_pong_cpu_updates_are_checked,
    ping_pong_length_mismatch => check_ping_pong_length_mismatch,
    ping_pong_rejects_read_only => check_ping_pong_rejects_read_only,
    missing_file_returns_io_error => check_missing_file_returns_io_error,
    loads_valid_comp_file => check_loads_valid_comp_file,
    broken_comp_file_fails_to_compile => check_broken_comp_file_fails_to_compile,
    mapped_roundtrip => check_mapped_roundtrip,
    mapped_zero_length => check_mapped_zero_length,
    mapped_write_then_dispatch => check_mapped_write_then_dispatch,
    typed_uniform_handle => check_typed_uniform_handle,
    typed_uniform_type_checked_at_creation => check_typed_uniform_type_checked_at_creation,
    uniform_handle_rejected_by_other_kernel => check_uniform_handle_rejected_by_other_kernel,
    dispatch_rejects_zero_dimensions => check_dispatch_rejects_zero_dimensions,
}
