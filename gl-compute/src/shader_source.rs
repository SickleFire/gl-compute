use std::collections::BTreeMap;

use crate::{ComputeError, Result};

/// GLSL source with compile-time definitions and named text includes.
///
/// Definitions are emitted as GLSL `#define`s after `#version`, allowing a
/// kernel to be specialized without requiring SPIR-V support from the driver.
#[derive(Debug, Clone)]
pub struct ShaderSource {
    source: String,
    name: String,
    definitions: BTreeMap<String, String>,
    includes: BTreeMap<String, String>,
}

#[derive(Debug)]
pub(crate) struct ProcessedShader {
    pub source: String,
    pub files: Vec<(String, String)>,
}

impl ShaderSource {
    /// Creates shader source with no compile-time definitions or named includes.
    pub fn new(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            name: "<memory>".to_owned(),
            definitions: BTreeMap::new(),
            includes: BTreeMap::new(),
        }
    }

    /// Sets the displayed name used in compiler diagnostics.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Adds a compile-time GLSL definition, e.g. `define("TILE_SIZE", "16")`.
    pub fn define(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.definitions.insert(name.into(), value.into());
        self
    }

    /// Registers source text for an `#include "name"` directive.
    pub fn include(mut self, name: impl Into<String>, source: impl Into<String>) -> Self {
        self.includes.insert(name.into(), source.into());
        self
    }

    pub(crate) fn process(&self) -> Result<ProcessedShader> {
        for (name, value) in &self.definitions {
            if !is_identifier(name)
                || value.contains('\n')
                || value.contains('\r')
                || value.contains('#')
            {
                return Err(ComputeError::InvalidShaderDefinition { name: name.clone() });
            }
        }

        let mut files = vec![(self.name.clone(), self.source.clone())];
        let mut include_ids = BTreeMap::new();
        for name in self.includes.keys() {
            let id = u32::try_from(files.len()).map_err(|_| ComputeError::ShaderSourceTooLarge)?;
            include_ids.insert(name.clone(), id);
            files.push((name.clone(), self.includes[name].clone()));
        }

        let root_lines: Vec<_> = self.source.lines().collect();
        let version_index = root_lines
            .iter()
            .position(|line| line.trim_start().starts_with("#version"));
        let mut source = String::new();
        let (remaining, start_line) = if let Some(index) = version_index {
            for line in &root_lines[..=index] {
                source.push_str(line);
                source.push('\n');
            }
            for (name, value) in &self.definitions {
                source.push_str(&format!("#define {name} {value}\n"));
            }
            let first_line = index as u32 + 2;
            source.push_str(&format!("#line {first_line} 0\n"));
            (&root_lines[index + 1..], first_line)
        } else {
            for (name, value) in &self.definitions {
                source.push_str(&format!("#define {name} {value}\n"));
            }
            source.push_str("#line 1 0\n");
            (&root_lines[..], 1)
        };
        let mut stack = vec![self.name.clone()];
        append_includes(
            remaining.iter().copied(),
            0,
            start_line,
            &self.includes,
            &include_ids,
            &mut stack,
            &mut source,
        )?;

        Ok(ProcessedShader { source, files })
    }
}

fn append_includes<'a>(
    lines: impl Iterator<Item = &'a str>,
    source_id: u32,
    first_line: u32,
    includes: &BTreeMap<String, String>,
    include_ids: &BTreeMap<String, u32>,
    stack: &mut Vec<String>,
    output: &mut String,
) -> Result<()> {
    for (offset, line) in lines.enumerate() {
        let line_number = first_line + offset as u32;
        let trimmed = line.trim();
        if let Some(include_name) = parse_include(trimmed) {
            let Some(include_source) = includes.get(include_name) else {
                return Err(ComputeError::ShaderIncludeNotFound {
                    name: include_name.to_owned(),
                });
            };
            if stack.iter().any(|entry| entry == include_name) {
                return Err(ComputeError::ShaderIncludeCycle {
                    name: include_name.to_owned(),
                });
            }
            let include_id = include_ids[include_name];
            output.push_str(&format!("#line 1 {include_id}\n"));
            let include_lines: Vec<_> = include_source.lines().collect();
            stack.push(include_name.to_owned());
            append_includes(
                include_lines.iter().copied(),
                include_id,
                1,
                includes,
                include_ids,
                stack,
                output,
            )?;
            stack.pop();
            output.push_str(&format!("#line {} {source_id}\n", line_number + 1));
        } else {
            output.push_str(line);
            output.push('\n');
        }
    }
    Ok(())
}

fn parse_include(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("#include")?.trim();
    let name = rest.strip_prefix('"')?.strip_suffix('"')?;
    (!name.is_empty()).then_some(name)
}

fn is_identifier(value: &str) -> bool {
    let mut chars = value.chars();
    matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

pub(crate) fn format_diagnostics(log: &str, files: &[(String, String)]) -> String {
    let mut diagnostic = log.to_owned();
    let mut has_context = false;
    for line in log.lines() {
        if let Some((source_id, line_number)) = parse_diagnostic_location(line) {
            if let Some((name, source)) = files.get(source_id as usize) {
                let source_lines: Vec<_> = source.lines().collect();
                let start = line_number.saturating_sub(2).max(1);
                let end = (line_number + 2).min(source_lines.len() as u32);
                diagnostic.push_str(&format!("\n --> {name}:{line_number}\n"));
                for number in start..=end {
                    diagnostic.push_str(&format!(
                        "{number:>4} | {}\n",
                        source_lines[(number - 1) as usize]
                    ));
                }
                has_context = true;
            }
        }
    }
    if !has_context {
        for (name, source) in files {
            diagnostic.push_str(&format!("\n --> {name}:1 (source context)\n"));
            for (index, line) in source.lines().take(20).enumerate() {
                diagnostic.push_str(&format!("{:>4} | {line}\n", index + 1));
            }
        }
    }
    diagnostic
}

fn parse_diagnostic_location(line: &str) -> Option<(u32, u32)> {
    let bytes = line.as_bytes();
    for start in 0..bytes.len() {
        if !bytes[start].is_ascii_digit() {
            continue;
        }
        let Some(first_end) = (start..bytes.len()).find(|&i| !bytes[i].is_ascii_digit()) else {
            continue;
        };
        if first_end >= bytes.len() || !matches!(bytes[first_end], b':' | b'(') {
            continue;
        }
        let second_start = first_end + 1;
        if second_start >= bytes.len() || !bytes[second_start].is_ascii_digit() {
            continue;
        }
        let second_end = (second_start..bytes.len())
            .find(|&i| !bytes[i].is_ascii_digit())
            .unwrap_or(bytes.len());
        let Ok(source_id) = line[start..first_end].parse() else {
            continue;
        };
        let Ok(line_number) = line[second_start..second_end].parse() else {
            continue;
        };
        if line_number > 0 {
            return Some((source_id, line_number));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{format_diagnostics, ShaderSource};
    use crate::ComputeError;

    #[test]
    fn definitions_and_includes_preserve_source_locations() {
        let shader = ShaderSource::new("#version 430 core\n#include \"math.glsl\"\nvoid main() {}")
            .with_name("root.comp")
            .define("TILE", "8")
            .include("math.glsl", "float scale(float x) { return x * 2.0; }");
        let processed = shader.process().unwrap();
        assert!(processed.source.contains("#define TILE 8"));
        assert!(processed.source.contains("#line 2 0"));
        assert!(processed.source.contains("#line 1 1"));
        assert!(processed.source.contains("#line 3 0"));
    }

    #[test]
    fn missing_and_recursive_includes_are_errors() {
        assert!(matches!(
            ShaderSource::new("#include \"missing\"").process(),
            Err(ComputeError::ShaderIncludeNotFound { .. })
        ));
        let recursive = ShaderSource::new("#include \"a\"").include("a", "#include \"a\"");
        assert!(matches!(
            recursive.process(),
            Err(ComputeError::ShaderIncludeCycle { .. })
        ));
    }

    #[test]
    fn compile_log_locations_get_source_context() {
        let diagnostic = format_diagnostics(
            "ERROR: 0:2: syntax error",
            &[("root.comp".to_owned(), "first\nbroken\nthird".to_owned())],
        );
        assert!(diagnostic.contains("root.comp:2"));
        assert!(diagnostic.contains("2 | broken"));
    }
}
