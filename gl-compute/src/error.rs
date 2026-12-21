use thiserror::Error;

pub type Result<T> = std::result::Result<T, ComputeError>;

pub(crate) fn from_gl_error(error: u32) -> ComputeError {
    if error == glow::CONTEXT_LOST {
        ComputeError::ContextLost
    } else {
        ComputeError::GlError(format!("{error:#x}"))
    }
}

#[non_exhaustive]
#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("OpenGL compute shaders require GL 4.3+ or GLES 3.1+, found {found}")]
    UnsupportedContext { found: String },

    #[error("compute shader compilation failed:\n{0}")]
    ShaderCompile(String),

    #[error("compute program link failed:\n{0}")]
    ProgramLink(String),

    #[error("invalid shader definition name '{name}' or value")]
    InvalidShaderDefinition { name: String },

    #[error("shader source ID space exhausted")]
    ShaderSourceTooLarge,

    #[error("shader include '{name}' was not registered")]
    ShaderIncludeNotFound { name: String },

    #[error("recursive shader include detected for '{name}'")]
    ShaderIncludeCycle { name: String },

    #[error("workgroup count {requested:?} exceeds hardware maximum {max:?}")]
    WorkGroupCountExceeded { requested: [u32; 3], max: [u32; 3] },

    #[error("total invocations {requested} exceeds max {max}")]
    InvocationsExceeded { requested: u32, max: u32 },

    #[error("dispatch dimensions must be greater than zero")]
    InvalidDispatchDimensions,

    #[error("workgroup count {requested} cannot be represented as u32")]
    DispatchSizeTooLarge { requested: u128 },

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

    #[error("the OpenGL context was lost; all resources created from it are stale")]
    ContextLost,

    #[error("buffer size exceeds i32::MAX bytes")]
    BufferTooLarge,

    #[error("uniform '{name}' rejected the value (type mismatch?)")]
    UniformTypeMismatch { name: String },

    #[error("uniform array '{name}' expects at most {expected} elements, got {actual}")]
    UniformArrayLengthMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("uniform block '{name}' not found or inactive in shader program")]
    UniformBlockNotFound { name: String },

    #[error("uniform block '{name}' requires {required} bytes, buffer range has {actual}")]
    UniformBlockTooSmall {
        name: String,
        required: usize,
        actual: usize,
    },

    #[error("uniform block range size {size} exceeds the maximum uniform block size {max}")]
    UniformBlockRangeTooLarge { size: usize, max: u64 },

    #[error("buffer allocation failed (GL error {0:#x})")]
    AllocationFailed(u32),

    #[error("binding {binding} is out of range (limit {max})")]
    InvalidBinding { binding: u32, max: u32 },

    #[error("buffer is not the same length (front: {front}, back: {back})")]
    BufferLengthMismatch { front: usize, back: usize },

    #[error("buffer range offset is not aligned (offset: {offset}, alignment: {alignment})")]
    BufferRangeMisaligned { offset: usize, alignment: usize },

    #[error("buffer range must have a nonzero size")]
    InvalidBufferRange,

    #[error("buffer range size {size} exceeds the maximum shader-storage block size {max}")]
    BufferRangeTooLarge { size: usize, max: u64 },

    #[error("buffer usage invalid (must be {usage})")]
    BufferInvalidUsage { usage: String },

    #[error("resource belongs to a different OpenGL context")]
    DeviceMismatch,

    #[error("failed to read shader file {}: {source}", path.display())]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to map buffer (GL error {0:#x})")]
    MapFailed(u32),

    #[error("uniform kernel mismatch (Uniform name: {name}")]
    UniformKernelMismatch { name: String },

    #[error("storage image dimensions must be greater than zero")]
    InvalidImageDimensions,

    #[error("image data size mismatch: expected {expected} bytes, got {actual}")]
    ImageDataSizeMismatch { expected: usize, actual: usize },

    #[error("storage images must have matching formats and dimensions")]
    ImageMismatch,

    #[error("image binding {binding} is out of range (limit {max})")]
    InvalidImageBinding { binding: u32, max: u32 },

    #[error("atomic counter binding {binding} is out of range (limit {max})")]
    InvalidAtomicCounterBinding { binding: u32, max: u32 },

    #[error("GL debug output and object labels are unsupported by this context")]
    DebugOutputUnsupported,

    #[error("setting a debug callback requires a device with no clones or live resources")]
    DebugCallbackRequiresUniqueDevice,
}

#[cfg(test)]
mod tests {
    use super::{from_gl_error, ComputeError};

    #[test]
    fn context_loss_has_a_dedicated_error() {
        assert!(matches!(
            from_gl_error(glow::CONTEXT_LOST),
            ComputeError::ContextLost
        ));
    }

    #[test]
    fn other_gl_errors_keep_their_code() {
        assert!(matches!(
            from_gl_error(glow::INVALID_OPERATION),
            ComputeError::GlError(message) if message == "0x502"
        ));
    }
}
