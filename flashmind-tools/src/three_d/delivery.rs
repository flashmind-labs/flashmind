//! Downloads what finished 3D tasks made and says what they are.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use flashmind_llm::three_d::{MeshyV2Task, ThreeDClient, ThreeDOutput, ThreeDProvider};
use serde_json::Value;
use url::Url;

use super::paid::{Started, summary};
use crate::{ToolContext, ToolResult};

/// Where the files go, and whether the result names their paths.
#[derive(Clone)]
pub(crate) struct Delivery {
    output_dir: PathBuf,
    pub(crate) links: bool,
}

impl Delivery {
    pub(crate) fn linked(output_dir: PathBuf) -> Self {
        Self {
            output_dir,
            links: true,
        }
    }

    /// For a host that takes the result's files itself, so it names no paths.
    pub(crate) fn hosted(output_dir: PathBuf) -> Self {
        Self {
            output_dir,
            links: false,
        }
    }

    fn dir(&self, ctx: &ToolContext<'_>) -> PathBuf {
        ctx.working_dir
            .map_or_else(|| self.output_dir.clone(), |dir| dir.join(&self.output_dir))
    }

    /// Download the one model a task made.
    pub(crate) async fn save(
        &self,
        ctx: &ToolContext<'_>,
        client: &ThreeDClient,
        started: &Started,
        made: &ThreeDOutput,
    ) -> anyhow::Result<ToolResult> {
        let dir = self.dir(ctx);
        tokio::fs::create_dir_all(&dir).await?;
        let path = dir.join(format!("model_{}.glb", uuid::Uuid::new_v4()));
        let task = started
            .last()
            .filter(|_| matches!(client.provider(), ThreeDProvider::Meshy));
        if let Err(error) = download(ctx, client, &made.url, &path).await {
            return Err(match &task {
                Some(id) => error.context(format!(
                    "It was made and charged, but its file did not arrive. Do not make it again: {}",
                    started.recover(id)
                )),
                None => error,
            });
        }
        let filename = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model.glb");
        let mut text = task.map_or_else(
            || "3D model made.".to_owned(),
            |id| summary(&id, made.consumed_credits),
        );
        if self.links {
            text.push_str(&format!(
                " Saved to {}. Include [{filename}]({}) in your response to send it.",
                path.display(),
                path.display()
            ));
        }
        Ok(ToolResult::success(ctx.tool_call_id, text).with_files(vec![path]))
    }

    /// Download every file of a task and describe the outcome. File names start with `name`;
    /// `extras` are the result fields worth reporting besides files.
    pub(crate) async fn report(
        &self,
        ctx: &ToolContext<'_>,
        client: &ThreeDClient,
        started: &Started,
        name: &str,
        extras: &[&str],
        task: &MeshyV2Task,
    ) -> anyhow::Result<ToolResult> {
        let dir = self.dir(ctx);
        let found = result_files(&task.output);
        if !found.is_empty() {
            tokio::fs::create_dir_all(&dir).await?;
        }
        let stem = format!(
            "{}_{}",
            name,
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        let mut text = summary(&task.id, task.consumed_credits);
        text.push('\n');
        let mut lost = false;
        let mut saved = Vec::new();
        for (label, url) in found {
            let path = dir.join(format!("{stem}_{label}.{}", extension(&url)));
            match download(ctx, client, &url, &path).await {
                Ok(()) => {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
                    if self.links {
                        let _ = writeln!(text, "- {label}: [{name}]({})", path.display());
                    }
                    saved.push(path);
                }
                Err(error) if ctx.cancel_token().is_cancelled() => {
                    return Err(error.context(started.recover(&task.id)));
                }
                Err(error) => {
                    lost = true;
                    let _ = writeln!(text, "- {label}: download failed: {error}");
                }
            }
        }
        if lost {
            let _ = writeln!(text, "{}.", started.recover(&task.id));
        }
        for key in extras {
            if let Some(value) = task.output.get(*key).filter(|value| !value.is_null()) {
                let _ = writeln!(text, "{key}: {value}");
            }
        }
        if self.links && !saved.is_empty() {
            text.push_str("Include a file's link in your response to send it.");
        }
        Ok(ToolResult::success(ctx.tool_call_id, text.trim_end()).with_files(saved))
    }
}

/// How often a finished file is asked for: it is paid for by then.
const DOWNLOAD_TRIES: u32 = 3;

/// Streams `url` to `path`, which must not exist. A failed or cancelled
/// download leaves no file behind.
async fn download(
    ctx: &ToolContext<'_>,
    client: &ThreeDClient,
    url: &Url,
    path: &Path,
) -> anyhow::Result<()> {
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let mut tries = 1;
    let result = loop {
        let mut file = tokio::fs::File::create(&partial).await?;
        let result = tokio::select! {
            biased;
            _ = ctx.cancel_token().cancelled() => break Err(anyhow::anyhow!("3D download cancelled")),
            result = client.save(url, &mut file) => result,
        };
        match result {
            Err(error) if tries < DOWNLOAD_TRIES && url.scheme() == "https" => {
                tracing::warn!(target: "flashmind_tools::three_d", %error, tries, "3D download failed");
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                tries += 1;
            }
            result => break result,
        }
    };
    if let Err(error) = result {
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(error);
    }
    if let Err(error) = tokio::fs::rename(&partial, path).await {
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(error.into());
    }
    Ok(())
}

/// Downloadable files in a finished task, as `(label, url)`.
fn result_files(task: &Value) -> Vec<(String, Url)> {
    let mut found = Vec::new();
    let mut add = |label: String, value: &Value| {
        if let Some(url) = value
            .as_str()
            .filter(|url| !url.is_empty())
            .and_then(|url| Url::parse(url).ok())
        {
            found.push((label, url));
        }
    };
    for (key, value) in task["model_urls"].as_object().into_iter().flatten() {
        add(label(key), value);
    }
    for (index, value) in task["image_urls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        add(format!("image{}", index + 1), value);
    }
    add("depth_map".into(), &task["depth_map_url"]);
    for (key, value) in task["low_poly"]["model_urls"]
        .as_object()
        .into_iter()
        .flatten()
    {
        add(format!("low_poly_{}", label(key)), value);
    }
    add("motion".into(), &task["motion_url"]);
    add("rigged".into(), &task["rigged_character_glb_url"]);
    add("animated".into(), &task["animation_glb_url"]);
    found
}

fn label(key: &str) -> String {
    key.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// File extension from the URL path, or `bin`.
fn extension(url: &Url) -> String {
    url.path_segments()
        .and_then(|mut segments| segments.next_back())
        .and_then(|name| name.rsplit_once('.'))
        .map(|(_, ext)| ext)
        .filter(|ext| {
            (1..=5).contains(&ext.len()) && ext.chars().all(|c| c.is_ascii_alphanumeric())
        })
        .map_or_else(|| "bin".to_owned(), str::to_ascii_lowercase)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn result_files_cover_models_images_and_depth_maps() {
        let task = json!({
            "model_urls": {"glb": "https://x.test/m.glb?sig=1", "3mf": "", "bundle_zip": "https://x.test/b.zip"},
            "image_urls": ["https://x.test/i.png"],
            "depth_map_url": "https://x.test/d.png",
            "thumbnail_url": "https://x.test/t.png",
        });
        let files: Vec<_> = result_files(&task)
            .into_iter()
            .map(|(label, url)| (label, extension(&url)))
            .collect();
        for expected in [
            ("bundle_zip", "zip"),
            ("glb", "glb"),
            ("image1", "png"),
            ("depth_map", "png"),
        ] {
            assert!(
                files.contains(&(expected.0.to_owned(), expected.1.to_owned())),
                "{expected:?} in {files:?}"
            );
        }
        assert_eq!(files.len(), 4);
        assert_eq!(
            extension(&Url::parse("https://x.test/noext").unwrap()),
            "bin"
        );
    }
}
