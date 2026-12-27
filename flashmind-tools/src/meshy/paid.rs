//! What the paid 3D tools share: settling a stop, and saying what a task made.

use std::fmt::Write as _;
use std::time::Duration;

use anyhow::bail;
use flashmind_llm::three_d::{ThreeDClient, ThreeDProvider};
use tokio::sync::watch;
use tokio::time::timeout;

use crate::ToolContext;

/// The tool that gets a task's files again.
pub(crate) const FETCH: &str = "fetch_3d";
/// Longer than a slow upload, the hour Meshy may take and the downloads together.
pub(crate) const PAID_SECS: u64 = 80 * 60;
/// How long a stop waits for each of Meshy's answers, twice at most.
const STOP_WAIT: Duration = Duration::from_secs(4);

/// The newest task a tool started.
pub(crate) struct Started(watch::Sender<Option<String>>);

impl Started {
    pub(crate) fn new() -> Self {
        Self(watch::Sender::new(None))
    }

    pub(crate) fn set(&self, ctx: &ToolContext<'_>, id: &str) {
        ctx.progress(&format!("3D task: {id}"));
        self.0.send_replace(Some(id.to_owned()));
    }

    pub(crate) fn id(&self) -> Option<String> {
        self.0.borrow().clone()
    }
}

/// Runs `work`, which starts paid tasks and reports them to `started`. When the call is
/// stopped, it cancels the newest task if Meshy has not begun, and the error says whether it
/// is charged and how to get it.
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
    tokio::select! {
        biased;
        done = &mut work => return done,
        () = cancel.cancelled() => {}
    }

    // A request on its way can be charged, and only its ID lets the task be cancelled.
    let mut known = started.0.subscribe();
    if started.id().is_none() {
        let answered = timeout(STOP_WAIT, async {
            tokio::select! {
                biased;
                done = &mut work => Some(done),
                _ = known.wait_for(Option::is_some) => None,
            }
        });
        match answered.await {
            Ok(Some(done)) => return done,
            Ok(None) => {}
            Err(_) => bail!(
                "Stopped, but the request may have reached the provider, so it may be charged. \
                 Check the API usage there before you make it again"
            ),
        }
    }
    let id = started.id().unwrap_or_default();
    if !matches!(client.provider(), ThreeDProvider::Meshy) {
        bail!("Stopped waiting, but task {id} goes on, so it can still be charged");
    }
    match timeout(STOP_WAIT, client.meshy_cancel(&id)).await {
        Ok(Ok(true)) => bail!("Stopped before Meshy began, so it was not charged"),
        Ok(Ok(false)) => {}
        Ok(Err(error)) => tracing::warn!(%error, id, "Could not cancel a Meshy task"),
        Err(_) => tracing::warn!(id, "Cancelling a Meshy task took too long"),
    }
    bail!(
        "Stopped waiting, but Meshy goes on, so it is charged unless it fails. {}",
        recover(&id)
    )
}

/// How to get what Meshy task `id` made without paying again.
pub(crate) fn recover(id: &str) -> String {
    format!("{FETCH} with task_id {id} gets what it made for free, for 3 days")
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
