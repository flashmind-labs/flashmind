//! Tools for Meshy features beyond text and image to 3D: retexture, remesh,
//! convert, resize, UV unwrap, image generation, 3D printing, Creative Lab,
//! the animation library and account information.
//!
//! Task tools report the Meshy task ID so later tools can chain with
//! `input_task_id` instead of uploading the model again.

mod credits;
mod files;
pub(crate) mod paid;
mod query;
mod specs;
mod task;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use flashmind_llm::three_d::{ThreeDClient, ThreeDProvider};
use flashmind_types::ApiKey;

use crate::Tool;
use crate::three_d::{AnimateThreeDTool, GenerateThreeDTool, RigThreeDTool};

pub use credits::credits;
pub use files::FileKind;
pub use query::MeshyQueryTool;
pub(crate) use task::report_all;
pub use task::{MeshyFetchTool, MeshyTaskTool};

/// Every Meshy tool for the configured key; empty without a Meshy key.
pub fn tools_from_keys(
    keys: impl Fn(ApiKey) -> Option<String>,
    output_dir: PathBuf,
) -> anyhow::Result<Vec<Arc<dyn Tool>>> {
    let Some(key) = keys(ApiKey::Meshy).filter(|key| !key.trim().is_empty()) else {
        return Ok(Vec::new());
    };
    let client = ThreeDClient::new(ThreeDProvider::Meshy, key)?;
    let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
    for spec in specs::TASKS {
        tools.push(Arc::new(MeshyTaskTool::new(
            client.clone(),
            output_dir.clone(),
            spec,
        )));
    }
    for spec in specs::QUERIES {
        tools.push(Arc::new(MeshyQueryTool::new(client.clone(), spec)));
    }
    tools.push(Arc::new(MeshyFetchTool::new(client, output_dir, true)));
    Ok(tools)
}

/// Every Meshy tool, generation, rigging and animation included, for a host that hands over
/// files itself. Results carry their files in [`ToolResult::files`](crate::ToolResult::files)
/// and name no paths; see [`file_arguments`] and [`credits`] for what to do before a call.
pub fn hosted_tools(
    client: &ThreeDClient,
    output_dir: &Path,
) -> anyhow::Result<Vec<Arc<dyn Tool>>> {
    let dir = || output_dir.to_path_buf();
    let mut tools: Vec<Arc<dyn Tool>> = vec![
        Arc::new(GenerateThreeDTool::hosted(client.clone(), dir())?),
        Arc::new(RigThreeDTool::hosted(client.clone(), dir())),
        Arc::new(AnimateThreeDTool::hosted(client.clone(), dir())),
        Arc::new(MeshyFetchTool::new(client.clone(), dir(), false)),
    ];
    for spec in specs::TASKS {
        tools.push(Arc::new(
            MeshyTaskTool::new(client.clone(), dir(), spec).without_links(),
        ));
    }
    for spec in specs::QUERIES {
        tools.push(Arc::new(MeshyQueryTool::new(client.clone(), spec)));
    }
    Ok(tools)
}

/// The arguments of `tool` that take a file: a URL, or a path in the working directory.
pub fn file_arguments(tool: &str) -> &'static [(&'static str, FileKind)] {
    match tool {
        "generate_3d" => &[("images", FileKind::Image)],
        "rig_3d" | "animate_3d" => &[("glb", FileKind::Model)],
        _ => specs::TASKS
            .iter()
            .find(|spec| spec.name == tool)
            .map_or(&[], |spec| spec.files),
    }
}
