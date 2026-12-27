//! Meshy API v2, where every endpoint makes a task that is read in one place.
//! <https://docs.meshy.ai/api/v2/tasks>

use std::time::Duration;

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::{Method, Response, StatusCode};
use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;
use tokio::time::{Instant, sleep, timeout_at};
use url::Url;

use super::ThreeDClient;
use crate::video_progress::Poller;

const TASKS: &str = "openapi/v2/tasks";
/// A request can carry a model of 100 MB, and one cut short may still be charged.
const START_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// Meshy asks for at least an hour: in busy periods a task can succeed late.
/// <https://docs.meshy.ai/api/task-lifecycle#how-long-to-wait>
const TASK_TIMEOUT: Duration = Duration::from_secs(60 * 60);

/// A Meshy API v2 task that succeeded.
#[derive(Debug)]
pub struct MeshyV2Task {
    /// Task ID, usable as `input_task_id` or `rig_task_id` in later requests.
    pub id: String,
    /// Credits charged, when reported.
    pub consumed_credits: Option<u64>,
    /// The task's `output`, including download URLs.
    pub output: Value,
}

impl MeshyV2Task {
    /// The GLB the task made: a model, a rigged character or an animated one.
    pub fn glb(&self) -> Result<Url> {
        [
            "/model_urls/glb",
            "/rigged_character_glb_url",
            "/animation_glb_url",
        ]
        .into_iter()
        .filter_map(|file| self.output.pointer(file)?.as_str())
        .find(|url| !url.is_empty())
        .with_context(|| format!("Meshy task {} did not provide a GLB model", self.id))?
        .parse()
        .context("Meshy task provided an invalid GLB URL")
    }
}

/// Meshy refused a request.
#[derive(Debug, Error)]
#[error("Meshy refused the request ({status}): {message}")]
pub struct MeshyError {
    /// HTTP status.
    pub status: u16,
    /// Meshy's stable name for the problem, or empty when it gave none.
    pub code: String,
    /// Meshy's description, meant for people.
    pub message: String,
}

#[derive(Deserialize)]
struct Refusal {
    #[serde(default)]
    code: String,
    message: String,
}

#[derive(Deserialize)]
struct Created {
    id: Option<String>,
    /// The ID on endpoints that are not on v2, such as Creative Lab.
    result: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum Status {
    Pending,
    InProgress,
    Succeeded,
    Failed,
    Canceled,
    /// Creative Lab also has `EXPIRED`.
    #[serde(other)]
    Other,
}

/// What [`ThreeDClient::meshy_cancel`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stopped {
    /// It had not started, and was refunded.
    Refunded,
    /// It is being worked on, and is charged unless it fails.
    Running,
    /// It had ended already.
    Ended,
}

#[derive(Deserialize)]
struct Task {
    status: Status,
    progress: Option<u8>,
    task_error: Option<TaskError>,
}

#[derive(Deserialize)]
struct TaskError {
    message: String,
}

/// Said when a request may have reached Meshy without a clear answer.
const UNSURE: &str = "Meshy gave no clear answer, so the task may have been made and charged. \
                      Check the API usage at meshy.ai before you make it again";

impl ThreeDClient {
    /// Start a task on a v2 endpoint and wait for it. `on_task` receives its ID.
    pub async fn meshy_run(
        &self,
        endpoint: &str,
        body: Value,
        on_task: &mut impl FnMut(&str),
    ) -> Result<MeshyV2Task> {
        let id = self.meshy_start(endpoint, body).await?;
        on_task(&id);
        self.meshy_finish(&id, |_| {}).await
    }

    /// Start a task and return its ID. `endpoint` is a v2 name such as `text-to-3d`.
    /// Never retried, because every accepted request is charged.
    pub async fn meshy_start(&self, endpoint: &str, body: Value) -> Result<String> {
        self.start_at(&format!("openapi/v2/{endpoint}"), body).await
    }

    pub(super) async fn start_at(&self, path: &str, body: Value) -> Result<String> {
        self.require_meshy()?;
        let response = self
            .authed(Method::POST, self.endpoint(path))
            .timeout(START_TIMEOUT)
            .json(&body)
            .send()
            .await
            .map_err(|error| {
                let unsent = error.is_connect() || error.is_builder();
                let error = anyhow::Error::new(error.without_url());
                if unsent {
                    error.context("cannot reach Meshy")
                } else {
                    error.context(UNSURE)
                }
            })?;
        let failed = response.status().is_server_error();
        let response = accepted(response).await;
        let response = if failed {
            response.context(UNSURE)?
        } else {
            response?
        };
        let created: Created = response
            .json()
            .await
            .map_err(reqwest::Error::without_url)
            .context(UNSURE)?;
        created.id.or(created.result).context(UNSURE)
    }

    /// Wait for a task to succeed. `on_progress` gets each new percentage.
    /// Passing network and server failures do not end the wait.
    pub async fn meshy_finish(&self, id: &str, on_progress: impl FnMut(u8)) -> Result<MeshyV2Task> {
        self.require_meshy()?;
        let mut task = self.wait_at(TASKS, id, on_progress).await?;
        Ok(MeshyV2Task {
            id: id.to_owned(),
            consumed_credits: task["consumed_credits"].as_u64(),
            output: task["output"].take(),
        })
    }

    /// Wait for the task `id` read under `path` to succeed, and return its full JSON.
    pub(super) async fn wait_at(
        &self,
        path: &str,
        id: &str,
        mut on_progress: impl FnMut(u8),
    ) -> Result<Value> {
        let url = self.task_url(path, id)?;
        let deadline = Instant::now() + TASK_TIMEOUT;
        let late = || format!("Meshy task {id} timed out. It can still finish and be charged");
        let mut poller = Poller::default();
        let mut shown = 0;

        loop {
            let request = self.authed(Method::GET, url.clone());
            let task = timeout_at(deadline, poller.poll::<Value>(request, id))
                .await
                .with_context(late)??;

            if let Some(json) = task {
                let task = Task::deserialize(&json).context("invalid Meshy task response")?;

                match task.status {
                    Status::Succeeded => return Ok(json),
                    Status::Failed | Status::Canceled | Status::Other => bail!(
                        "Meshy task {id} failed and was refunded: {}",
                        task.task_error
                            .map_or_else(|| "no reason given".to_owned(), |error| error.message)
                    ),
                    Status::Pending | Status::InProgress => {}
                }

                if let Some(percent) = task.progress.filter(|percent| *percent != shown) {
                    shown = percent;
                    on_progress(percent);
                }
            }

            timeout_at(deadline, sleep(self.poll_interval))
                .await
                .with_context(late)?;
        }
    }

    /// Stop a task that has not started, which refunds it. A finished task is left
    /// alone: deleting it would destroy its files.
    pub async fn meshy_cancel(&self, id: &str) -> Result<Stopped> {
        self.require_meshy()?;
        let url = self.task_url(TASKS, id)?;
        let send = async |method: Method| {
            self.authed(method, url.clone())
                .send()
                .await
                .map_err(reqwest::Error::without_url)
                .context("Meshy task request failed")
        };
        let task: Task = accepted(send(Method::GET).await?)
            .await?
            .json()
            .await
            .map_err(reqwest::Error::without_url)
            .context("invalid Meshy task response")?;

        match task.status {
            Status::Pending => {}
            Status::InProgress => return Ok(Stopped::Running),
            _ => return Ok(Stopped::Ended),
        }

        let response = send(Method::DELETE).await?;

        if matches!(
            response.status(),
            StatusCode::CONFLICT | StatusCode::NOT_FOUND
        ) {
            return Ok(Stopped::Running);
        }

        accepted(response).await?;
        Ok(Stopped::Refunded)
    }

    /// Download a task's file of at most `max` bytes, without sending the API key.
    pub async fn meshy_download(&self, url: &Url, max: u64) -> Result<Vec<u8>> {
        if url.scheme() != "https" {
            bail!("Meshy file URL must use HTTPS");
        }

        let response = self
            .http
            .get(url.clone())
            .send()
            .await
            .and_then(Response::error_for_status)
            .map_err(reqwest::Error::without_url)
            .context("Meshy file download failed")?;
        read_limited(response, max).await
    }

    fn task_url(&self, path: &str, id: &str) -> Result<Url> {
        let mut url = self.endpoint(path);
        url.path_segments_mut()
            .map_err(|()| anyhow::anyhow!("invalid Meshy task URL"))?
            .push(id);
        Ok(url)
    }
}

/// `response`, or the [`MeshyError`] it carries.
pub(super) async fn accepted(response: Response) -> Result<Response> {
    let status = response.status();

    if status.is_success() {
        return Ok(response);
    }

    let body = response.text().await.unwrap_or_default();
    let Refusal { code, message } = serde_json::from_str(&body).unwrap_or_else(|_| {
        // A proxy may answer with a page.
        let readable = !body.trim().is_empty() && body.len() < 300 && !body.contains('<');
        Refusal {
            code: String::new(),
            message: if readable {
                body
            } else {
                "it gave no reason".to_owned()
            },
        }
    });
    Err(MeshyError {
        status: status.as_u16(),
        code,
        message,
    }
    .into())
}

pub(super) async fn read_limited(response: Response, max: u64) -> Result<Vec<u8>> {
    let mut stream = response.bytes_stream();
    let mut data = Vec::new();

    while let Some(bytes) = stream.next().await {
        let bytes = bytes
            .map_err(reqwest::Error::without_url)
            .context("Meshy file download failed")?;
        data.extend_from_slice(&bytes);

        if u64::try_from(data.len())? > max {
            bail!("the Meshy file is larger than {max} bytes");
        }
    }

    if data.is_empty() {
        bail!("Meshy sent an empty file");
    }

    Ok(data)
}
