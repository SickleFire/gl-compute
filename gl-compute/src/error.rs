use thiserror::Error;

pub type Result<T> = std::result::Result<T, ComputeError>;

#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("OpenGL compute shaders require GL 4.3+ or GLES 3.1+, found {found}")]
    UnsupportedContext { found: String },

    #[error("compute shader compilation failed:\n{0}")]
    ShaderCompile(String),

    #[error("compute program link failed:\n{0}")]
    ProgramLink(String),

    #[error("workgroup size {requested:?} exceeds hardware maximum {max:?}")]
    WorkGroupSizeExceeded {
        requested: [u32; 3],
        max: [u32; 3],
    },

    #[error("total invocations {requested} exceeds max {max}")]
    InvocationsExceeded { requested: u32, max: u32 },

    #[error("buffer access out of bounds: offset={offset}, len={len}, capacity={capacity}")]
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },

    #[error("uniform '{name}' not found or inactive in shader program")]
    UniformNotFound { name: String },

    #[error("OpenGL error: {0}")]
    GlError(String),
}
