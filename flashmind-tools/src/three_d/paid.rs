//! What the paid 3D tools share: settling a stop, and saying what a task made.

use std::fmt::Write as _;
use std::pin::Pin;
use std::time::Duration;

use anyhow::bail;
use flashmind_llm::three_d::{Stopped, ThreeDClient, ThreeDProvider};
use tokio::sync::watch;
use tokio::time::timeout;

use crate::ToolContext;

/// The tool that gets a task's files again.
pub(crate) const FETCH: &str = "fetch_3d";
/// How long a call may take that waits for up to `tasks` tasks in turn: the hour Meshy may take
/// for each, a slow upload and the downloads.
pub(crate) const fn paid_secs(tasks: u64) -> u64 {
    (tasks * 60 + 20) * 60
}

/// How long a stop waits for each of the provider's answers. A host that shuts down may give
/// only 10 seconds in all.
const STOP_WAIT: Duration = Duration::from_secs(3);

/// The paid tasks a call started, oldest first.
pub(crate) struct Started {
    ids: watch::Sender<Vec<String>>,
    /// What [`FETCH`] needs besides the task ID.
    also: String,
}

impl Started {
    pub(crate) fn new() -> Self {
        Self::with("")
    }

    /// `also` completes the hint on how to fetch a task: ` and product lamp`.
    pub(crate) fn with(also: impl Into<String>) -> Self {
        Self {
            ids: watch::Sender::new(Vec::new()),
            also: also.into(),
        }
    }

    pub(crate) fn add(&self, ctx: &ToolContext<'_>, id: &str) {
        // Kept in the log too: only the ID gets a paid task back after a crash.
        tracing::info!(target: "flashmind_tools::meshy::paid", task = id, call = ctx.tool_call_id, "Started a paid 3D task");
        ctx.progress(&format!("3D task: {id}"));
        self.ids.send_modify(|ids| ids.push(id.to_owned()));
    }

    /// The newest task.
    pub(crate) fn last(&self) -> Option<String> {
        self.ids.borrow().last().cloned()
    }

    /// How to get what task `id` made without paying again.
    pub(crate) fn recover(&self, id: &str) -> String {
        format!(
            "{FETCH} with task_id {id}{} gets what it made for free, for 3 days",
            self.also
        )
    }

    /// What was paid for before the newest task, for an error that would hide it.
    fn earlier(&self) -> Option<String> {
        let ids = self.ids.borrow();
        let (_, earlier) = ids.split_last()?;
        (!earlier.is_empty()).then(|| {
            format!(
                "Made and charged before this: {}. Do not pay for them again: a rig works as \
                 rig_task_id, and {FETCH} gets the files, for 3 days",
                earlier.join(", ")
            )
        })
    }
}

/// Runs `work`, which starts paid tasks and adds them to `started`. When the call is stopped,
/// it cancels the newest task if the provider has not begun, and the error says what is charged
/// and how to get it.
pub(crate) async fn settle<T>(
    ctx: &ToolContext<'_>,
    client: &ThreeDClient,
    started: &Started,
    work: impl Future<Output = anyhow::Result<T>>,
) -> anyhow::Result<T> {
    let cancel = ctx.cancel_token();
    if cancel.is_cancelled() {
        bail!("Stopped before anything was sent");
    }
    tokio::pin!(work);
    let ended = tokio::select! {
        biased;
        done = &mut work => Some(done),
        () = cancel.cancelled() => None,
    };
    let result = match ended {
        Some(done) => done,
        None => stop(client, started, work).await,
    };
    result.map_err(|error| match started.earlier() {
        Some(earlier) => {
            let message = format!("{error:#}. {earlier}");
            error.context(message)
        }
        None => error,
    })
}

/// Settles what is running. A request on its way can be charged too, and only its ID lets the
/// task be cancelled, so it waits a moment for that.
async fn stop<T>(
    client: &ThreeDClient,
    started: &Started,
    mut work: Pin<&mut impl Future<Output = anyhow::Result<T>>>,
) -> anyhow::Result<T> {
    let mut ids = started.ids.subscribe();
    loop {
        let known = ids.borrow_and_update().last().cloned();
        if let Some(id) = &known {
            if !matches!(client.provider(), ThreeDProvider::Meshy) {
                bail!("Stopped waiting, but task {id} goes on, so it can still be charged");
            }
            match timeout(STOP_WAIT, client.meshy_cancel(id)).await {
                Ok(Ok(Stopped::Refunded)) => {
                    bail!("Stopped before Meshy began task {id}, so that one was not charged")
                }
                // The next request is on its way, or the files are.
                Ok(Ok(Stopped::Ended)) => {}
                Ok(Ok(Stopped::Running) | Err(_)) | Err(_) => bail!(
                    "Stopped waiting, but Meshy goes on, so it is charged unless it fails. {}",
                    started.recover(id)
                ),
            }
        }
        let next = timeout(STOP_WAIT, async {
            tokio::select! {
                biased;
                done = &mut work => Some(done),
                _ = ids.changed() => None,
            }
        });
        match next.await {
            Ok(Some(done)) => return done,
            Ok(None) => {}
            Err(_) => bail!(
                "Stopped, but a request may have reached the provider, so it may be charged. \
                 Check the API usage there before you make it again"
            ),
        }
    }
}

/// The first line of a result: the task, for later calls to build on, and its price.
pub(crate) fn summary(id: &str, credits: Option<u64>) -> String {
    let mut text = format!("Meshy task {id} succeeded");
    if let Some(credits) = credits {
        let _ = write!(text, " ({credits} credits)");
    }
    text.push('.');
    text
}
