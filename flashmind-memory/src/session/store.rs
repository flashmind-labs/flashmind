//! JSONL conversation storage.
use super::types::{SessionEntry, SessionEntryKind};
use anyhow::{Context, Result, ensure};
use flashmind_types::{Model, ReasoningLevel, RequestUsage, SessionUsage, TokenUsage};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub use super::types::SessionSummary;

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
struct Metadata {
    title: Option<String>,
    model: Option<String>,
    working_dir: Option<String>,
    total_cost: Option<String>,
    last_usage: Option<String>,
    total_usage: Option<SessionUsage>,
    reasoning: Option<ReasoningLevel>,
    /// The key of the session that started this one, for the conversation of
    /// a delegated agent. Such a session is not listed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent: Option<String>,
    /// What each turn spent, oldest first, so readers can tell when the
    /// session's cost was spent. Kept apart from the entries, which a
    /// compaction rewrites.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    usage_log: Vec<TurnUsage>,
}
/// What one turn spent: how much the session totals grew.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TurnUsage {
    /// Unix seconds.
    at: i64,
    model: Option<String>,
    /// Input tokens, cached input included.
    input_tokens: u64,
    cached_input_tokens: u64,
    output_tokens: u64,
    /// USD as a decimal string.
    cost: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cost_known: Option<bool>,
    /// The requests made since the previous entry, with the upstream that
    /// served each and its cached input. Older saves lack them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    requests: Vec<RequestUsage>,
}
impl TurnUsage {
    /// The growth from `before` to `after`; `None` when nothing was spent.
    fn between(
        before: &SessionUsage,
        after: &SessionUsage,
        at: i64,
        model: Option<String>,
    ) -> Option<Self> {
        let cached = |usage: &SessionUsage| usage.cached_input_tokens.unwrap_or(0);
        let turn = Self {
            at,
            model,
            input_tokens: after.input_tokens.saturating_sub(before.input_tokens),
            cached_input_tokens: cached(after).saturating_sub(cached(before)),
            output_tokens: after.output_tokens.saturating_sub(before.output_tokens),
            cost_known: Some(!after.cost_unknown),
            cost: (after.total_cost - before.total_cost)
                .max(Default::default())
                .to_string(),
            requests: Vec::new(),
        };
        let spent =
            turn.input_tokens > 0 || turn.output_tokens > 0 || after.total_cost > before.total_cost;
        spent.then_some(turn)
    }
}
#[derive(Clone, Default, PartialEq)]
struct Session {
    entries: Vec<SessionEntry>,
    meta: Metadata,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum Record {
    Header {
        version: u32,
        chat_key: String,
        metadata: Metadata,
    },
    Entry {
        entry: SessionEntry,
    },
}

// The envelope follows the message-oriented structure used by Claude Code.
// Message fields remain provider independent and preserve the session IR.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MessageRecord {
    #[serde(rename = "type")]
    kind: String,
    uuid: uuid::Uuid,
    parent_uuid: Option<uuid::Uuid>,
    session_id: String,
    timestamp: chrono::DateTime<chrono::Utc>,
    message: StoredMessage,
    entry_id: i64,
    turn_index: i64,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredMessage {
    role: String,
    content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    metadata: Option<serde_json::Value>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionRecord {
    #[serde(rename = "type")]
    kind: String,
    subtype: String,
    version: u32,
    session_id: String,
    metadata: Metadata,
}
impl MessageRecord {
    fn from_entry(
        entry: &SessionEntry,
        uuid: uuid::Uuid,
        parent_uuid: Option<uuid::Uuid>,
    ) -> Result<Self> {
        let (role, tag) = match &entry.entry_kind {
            SessionEntryKind::SystemPrompt => ("system", None),
            SessionEntryKind::Developer { tag } => ("developer", tag.clone()),
            SessionEntryKind::User => ("user", None),
            SessionEntryKind::Assistant => ("assistant", None),
            SessionEntryKind::Tool => ("tool", None),
        };
        Ok(Self {
            kind: role.into(),
            uuid,
            parent_uuid,
            session_id: entry.chat_key.clone(),
            timestamp: chrono::DateTime::from_timestamp(entry.created_at, 0)
                .context("invalid entry timestamp")?,
            entry_id: entry.id,
            turn_index: entry.turn_index,
            message: StoredMessage {
                role: role.into(),
                content: entry.content.clone(),
                tag,
                tool_calls: entry.tool_calls.clone(),
                tool_call_id: entry.tool_call_id.clone(),
                tool_name: entry.tool_name.clone(),
                metadata: entry.metadata.clone(),
            },
        })
    }
    fn into_entry(self) -> Result<SessionEntry> {
        ensure!(
            self.kind == self.message.role,
            "message role does not match record type"
        );
        let entry_kind = match self.kind.as_str() {
            "system" => SessionEntryKind::SystemPrompt,
            "developer" => SessionEntryKind::Developer {
                tag: self.message.tag,
            },
            "user" => SessionEntryKind::User,
            "assistant" => SessionEntryKind::Assistant,
            "tool" => SessionEntryKind::Tool,
            other => anyhow::bail!("unsupported message type {other}"),
        };
        Ok(SessionEntry {
            id: self.entry_id,
            chat_key: self.session_id,
            entry_kind,
            content: self.message.content,
            tool_calls: self.message.tool_calls,
            tool_call_id: self.message.tool_call_id,
            tool_name: self.message.tool_name,
            metadata: self.message.metadata,
            turn_index: self.turn_index,
            created_at: self.timestamp.timestamp(),
        })
    }
}

#[derive(Clone)]
enum Backend {
    Files(PathBuf),
    Memory(Arc<Mutex<BTreeMap<String, Session>>>),
}
/// Session entries and metadata persisted as one JSONL file per conversation.
#[derive(Clone)]
pub struct SessionStore {
    backend: Backend,
    /// Where each open transcript ends, so an append does not reread it.
    tails: Arc<Mutex<HashMap<String, Tail>>>,
    /// Requests recorded per session since its usage was last saved.
    requests: Arc<Mutex<HashMap<String, Vec<RequestUsage>>>>,
}

/// The last record of a transcript and the size it was read at.
#[derive(Clone, Copy)]
struct Tail {
    len: u64,
    last_uuid: Option<uuid::Uuid>,
    last_id: i64,
    last_turn: i64,
}

/// Exclusive access to a file-backed session while its conversation is open.
pub struct SessionWriter(File);

impl Drop for SessionWriter {
    fn drop(&mut self) {
        // Release the lock even if a child briefly inherited the file during spawn.
        let _ = self.0.unlock();
    }
}

impl SessionStore {
    /// Import a legacy database once, keeping the source database unchanged.
    #[cfg(feature = "session-sqlite-import")]
    pub async fn import_sqlite(&self, path: &Path) -> Result<()> {
        let Backend::Files(dir) = &self.backend else {
            anyhow::bail!("SQLite import requires a persistent store");
        };
        let dir = dir.clone();
        let lock = tokio::task::spawn_blocking(move || -> Result<File> {
            let file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(dir.join(".import.lock"))?;
            file.lock()?;
            Ok(file)
        })
        .await??;
        let Backend::Files(dir) = &self.backend else {
            unreachable!()
        };
        let marker = dir.join(".sqlite-imported");
        if marker.exists() || !path.exists() {
            return Ok(());
        }
        let source = path.to_owned();
        let connection = tokio_rusqlite::Connection::open_in_memory().await?;
        connection
            .call(move |target| {
                let source = rusqlite::Connection::open_with_flags(
                    source,
                    rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
                )?;
                {
                    let backup = rusqlite::backup::Backup::new(&source, target)?;
                    backup.run_to_completion(100, std::time::Duration::from_millis(1), None)?;
                }
                super::schema::init_session_schema(target)?;
                Ok::<_, rusqlite::Error>(())
            })
            .await?;
        let legacy = super::sqlite::SqliteSessionStore::new(connection);
        let mut imported = BTreeMap::new();
        for summary in legacy.list_sessions().await? {
            let key = summary.chat_key;
            let reasoning = legacy.reasoning(&key).await?;
            let entries = legacy.load(&key).await?;
            imported.insert(
                key,
                Session {
                    entries,
                    meta: Metadata {
                        title: summary.title,
                        model: summary.model,
                        working_dir: summary.working_dir,
                        total_cost: summary.total_cost,
                        last_usage: summary.last_usage,
                        total_usage: summary.total_usage,
                        reasoning,
                        parent: None,
                        usage_log: Vec::new(),
                    },
                },
            );
        }
        self.access(true, move |data| {
            for (key, session) in imported {
                data.entry(key).or_insert(session);
            }
            Ok(())
        })
        .await?;
        tokio::task::spawn_blocking(move || -> Result<()> {
            File::create(marker)?.sync_all()?;
            drop(lock);
            Ok(())
        })
        .await??;
        Ok(())
    }
    pub fn open(directory: impl AsRef<Path>) -> Result<Self> {
        fs::create_dir_all(directory.as_ref())?;
        Ok(Self {
            backend: Backend::Files(directory.as_ref().to_owned()),
            tails: Arc::default(),
            requests: Arc::default(),
        })
    }
    pub fn in_memory() -> Self {
        Self {
            backend: Backend::Memory(Arc::default()),
            tails: Arc::default(),
            requests: Arc::default(),
        }
    }

    /// Reserve a file-backed transcript for a caller that keeps a writable
    /// snapshot in memory. Hold the returned guard from before load until the
    /// last write. A process exit releases the reservation.
    pub fn claim_writer(&self, key: &str) -> Result<Option<SessionWriter>> {
        let Backend::Files(dir) = &self.backend else {
            return Ok(None);
        };
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(session_path(dir, key).with_extension("writer"))?;
        file.try_lock()
            .context("session is already open for writing")?;
        Ok(Some(SessionWriter(file)))
    }
    async fn access<T: Send + 'static>(
        &self,
        write: bool,
        action: impl FnOnce(&mut BTreeMap<String, Session>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let backend = self.backend.clone();
        let tails = self.tails.clone();
        tokio::task::spawn_blocking(move || match backend {
            Backend::Memory(data) => action(
                &mut *data
                    .lock()
                    .map_err(|_| anyhow::anyhow!("session lock poisoned"))?,
            ),
            Backend::Files(dir) => {
                let _lock = lock_directory(&dir)?;
                let mut sessions = read_sessions(&dir)?;
                let before = if write { Some(sessions.clone()) } else { None };
                let result = action(&mut sessions)?;
                if let Some(before) = before {
                    for (key, session) in &sessions {
                        if before.get(key) != Some(session) {
                            write_session(&dir, key, session)?;
                        }
                    }
                    for key in before.keys().filter(|key| !sessions.contains_key(*key)) {
                        fs::remove_file(session_path(&dir, key))?;
                    }
                    sync_directory(&dir)?;
                    tails
                        .lock()
                        .map_err(|_| anyhow::anyhow!("session tail lock poisoned"))?
                        .clear();
                }
                Ok(result)
            }
        })
        .await?
    }
    /// Add entries to the end of a transcript. Ids, turn indexes and message
    /// links continue from its last line, and each entry is one line written
    /// in one call. `writer` stays alive until the blocking write finishes,
    /// even if the future awaiting it is dropped.
    ///
    /// Returns where the batch starts: a byte offset for a file, a line
    /// index in memory. [`read_back`](Self::read_back) takes it.
    pub async fn append(
        &self,
        key: &str,
        entries: &[SessionEntry],
        writer: Option<Arc<SessionWriter>>,
    ) -> Result<u64> {
        ensure!(
            entries.iter().all(|e| e.chat_key == key),
            "entry belongs to another session"
        );
        let key = key.to_owned();
        let entries = entries.to_vec();
        match &self.backend {
            Backend::Memory(_) => {
                self.access(true, move |data| {
                    let session = data.entry(key).or_default();
                    let start = u64::try_from(session.entries.len())?;
                    for mut entry in entries {
                        entry.id = session
                            .entries
                            .iter()
                            .map(|e| e.id)
                            .max()
                            .unwrap_or(0)
                            .checked_add(1)
                            .context("entry ID overflow")?;
                        entry.turn_index = i64::try_from(session.entries.len())?;
                        session.entries.push(entry);
                    }
                    Ok(start)
                })
                .await
            }
            Backend::Files(dir) => {
                let dir = dir.clone();
                let tails = self.tails.clone();
                tokio::task::spawn_blocking(move || {
                    let _writer = writer;
                    let _lock = lock_directory(&dir)?;
                    append_entries(&dir, &tails, &key, entries)
                })
                .await?
            }
        }
    }

    /// Read a transcript one entry at a time. A transcript that does not
    /// exist reads as empty.
    pub fn read(&self, key: &str) -> Result<EntryReader> {
        match &self.backend {
            Backend::Memory(data) => {
                let mut entries = data
                    .lock()
                    .map_err(|_| anyhow::anyhow!("session lock poisoned"))?
                    .get(key)
                    .map(|s| s.entries.clone())
                    .unwrap_or_default();
                entries.sort_by_key(|e| e.turn_index);
                Ok(EntryReader(ReaderSource::Memory(entries.into_iter())))
            }
            Backend::Files(dir) => {
                let path = session_path(dir, key);
                if !path.exists() {
                    return Ok(EntryReader(ReaderSource::Memory(Vec::new().into_iter())));
                }
                Ok(EntryReader(ReaderSource::File(Box::new(FileReader::open(
                    &path,
                )?))))
            }
        }
    }

    /// Read a transcript backward, newest line first, from the lines that
    /// come before `before`: a position [`append`](Self::append) returned,
    /// or `u64::MAX` for the whole transcript. A position counts bytes from
    /// the end of the first line, which a session rewrites as it goes. Each entry comes with where
    /// its line starts. A transcript in the first file format is read
    /// forward and reversed.
    pub fn read_back(&self, key: &str, before: u64) -> Result<BackReader> {
        match &self.backend {
            Backend::Memory(_) => {
                let mut stack = Vec::new();
                for (index, entry) in self.read(key)?.enumerate() {
                    let index = index as u64;
                    if index < before {
                        stack.push((index, entry?));
                    }
                }
                Ok(BackReader::Stack(stack))
            }
            Backend::Files(dir) => {
                let path = session_path(dir, key);
                if !path.exists() {
                    return Ok(BackReader::Stack(Vec::new()));
                }
                current_header(dir, key, &path)?;
                Ok(BackReader::File(Box::new(FileBack::open(
                    &path, before, BACK_BLOCK,
                )?)))
            }
        }
    }

    /// Read a transcript forward with where each line starts, counted as
    /// [`read_back`](Self::read_back) counts.
    pub fn read_positions(&self, key: &str) -> Result<PositionReader> {
        match &self.backend {
            Backend::Memory(_) => Ok(PositionReader(PositionSource::Memory(
                self.read(key)?.collect::<Vec<_>>().into_iter().enumerate(),
            ))),
            Backend::Files(dir) => {
                let path = session_path(dir, key);
                if !path.exists() {
                    return Ok(PositionReader(PositionSource::Memory(
                        Vec::new().into_iter().enumerate(),
                    )));
                }
                current_header(dir, key, &path)?;
                Ok(PositionReader(PositionSource::File(Box::new(
                    FileReader::open(&path)?,
                ))))
            }
        }
    }

    /// How much of the transcript is saved, in bytes of the file or lines
    /// in memory. It changes when something is added.
    pub fn size(&self, key: &str) -> Result<u64> {
        match &self.backend {
            Backend::Memory(data) => Ok(data
                .lock()
                .map_err(|_| anyhow::anyhow!("session lock poisoned"))?
                .get(key)
                .map_or(0, |session| session.entries.len() as u64)),
            Backend::Files(dir) => Ok(fs::metadata(session_path(dir, key)).map_or(0, |m| m.len())),
        }
    }

    pub async fn load(&self, key: &str) -> Result<Vec<SessionEntry>> {
        let store = self.clone();
        let key = key.to_owned();
        tokio::task::spawn_blocking(move || {
            let mut entries = store.read(&key)?.collect::<Result<Vec<_>>>()?;
            entries.sort_by_key(|e| e.turn_index);
            Ok(entries)
        })
        .await?
    }

    /// The saved settings of one session, read from its first line alone.
    /// The entry counts and previews of the summary are left empty.
    pub async fn header(&self, key: &str) -> Result<Option<SessionSummary>> {
        let key = key.to_owned();
        let store = self.clone();
        tokio::task::spawn_blocking(move || {
            let meta = match &store.backend {
                Backend::Memory(data) => data
                    .lock()
                    .map_err(|_| anyhow::anyhow!("session lock poisoned"))?
                    .get(&key)
                    .map(|s| s.meta.clone()),
                Backend::Files(dir) => {
                    let path = session_path(dir, &key);
                    if !path.exists() {
                        return Ok(None);
                    }
                    Some(read_header(&path)?.meta)
                }
            };
            Ok(meta.map(|m| SessionSummary {
                chat_key: key,
                entry_count: 0,
                last_updated: 0,
                title: m.title,
                model: m.model,
                first_message: None,
                last_message: None,
                working_dir: m.working_dir,
                total_cost: m.total_cost,
                last_usage: m.last_usage,
                total_usage: m.total_usage,
            }))
        })
        .await?
    }
    pub async fn delete_session(&self, key: &str) -> Result<u64> {
        let key = key.to_owned();
        self.access(true, move |data| {
            let s = data.entry(key).or_default();
            let count = s.entries.len() as u64;
            s.entries.clear();
            Ok(count)
        })
        .await
    }
    pub async fn delete_sessions_by_prefix(&self, prefix: &str) -> Result<u64> {
        let prefix = prefix.to_owned();
        self.access(true, move |data| {
            let mut count = 0;
            for (key, s) in data {
                if key.starts_with(&prefix) {
                    count += s.entries.len() as u64;
                    s.entries.clear();
                }
            }
            Ok(count)
        })
        .await
    }
    pub async fn branch(&self, from: &str, to: &str) -> Result<u64> {
        let from = from.to_owned();
        let to = to.to_owned();
        self.access(true, move |data| {
            let mut entries = data
                .get(&from)
                .map(|s| s.entries.clone())
                .unwrap_or_default();
            entries.sort_by_key(|e| e.turn_index);
            for (i, e) in entries.iter_mut().enumerate() {
                e.chat_key = to.clone();
                e.turn_index = i64::try_from(i)?;
            }
            let count = entries.len() as u64;
            data.entry(to).or_default().entries.extend(entries);
            Ok(count)
        })
        .await
    }
    /// Clear sessions whose last entry is older than `days`, and the agents
    /// they delegated to, whatever those agents' age. An agent whose parent
    /// is missing is cleared when it is old itself. Returns how many entries were cleared.
    pub async fn prune(&self, days: u32) -> Result<u64> {
        let cutoff = chrono::Utc::now().timestamp() - i64::from(days) * 86400;
        self.access(true, move |data| {
            let mut count = 0;
            for key in expired(data, cutoff) {
                if let Some(session) = data.get_mut(&key) {
                    count += session.entries.len() as u64;
                    session.entries.clear();
                }
            }
            Ok(count)
        })
        .await
    }
    /// How many entries [`prune`](Self::prune) would clear.
    pub async fn prunable(&self, days: u32) -> Result<u64> {
        let cutoff = chrono::Utc::now().timestamp() - i64::from(days) * 86400;
        self.access(false, move |data| {
            Ok(expired(data, cutoff)
                .iter()
                .filter_map(|key| data.get(key))
                .map(|session| session.entries.len() as u64)
                .sum())
        })
        .await
    }
    pub async fn list_sessions(&self) -> Result<Vec<SessionSummary>> {
        self.access(false, |data| {
            let mut result = Vec::new();
            for (key, s) in data.iter() {
                if s.entries.is_empty() || s.meta.parent.is_some() {
                    continue;
                }
                let mut entries = s.entries.iter().collect::<Vec<_>>();
                entries.sort_by_key(|e| e.turn_index);
                result.push(SessionSummary {
                    chat_key: key.clone(),
                    entry_count: i64::try_from(entries.len())?,
                    last_updated: entries.iter().map(|e| e.created_at).max().unwrap_or(0),
                    title: s.meta.title.clone(),
                    model: s.meta.model.clone(),
                    working_dir: s.meta.working_dir.clone(),
                    total_cost: s.meta.total_cost.clone(),
                    last_usage: s.meta.last_usage.clone(),
                    total_usage: s.meta.total_usage.clone(),
                    first_message: entries
                        .iter()
                        .find(|e| matches!(e.entry_kind, SessionEntryKind::User))
                        .map(|e| e.content.clone()),
                    last_message: entries
                        .iter()
                        .rev()
                        .find(|e| {
                            matches!(
                                e.entry_kind,
                                SessionEntryKind::User | SessionEntryKind::Assistant
                            ) && !e.content.is_empty()
                        })
                        .map(|e| e.content.clone()),
                });
            }
            result.sort_by(|a, b| {
                b.last_updated
                    .cmp(&a.last_updated)
                    .then(a.chat_key.cmp(&b.chat_key))
            });
            Ok(result)
        })
        .await
    }
    async fn meta(
        &self,
        key: &str,
        action: impl FnOnce(&mut Metadata) + Send + 'static,
    ) -> Result<()> {
        let key = key.to_owned();
        match &self.backend {
            Backend::Memory(_) => {
                self.access(true, move |data| {
                    action(&mut data.entry(key).or_default().meta);
                    Ok(())
                })
                .await
            }
            Backend::Files(dir) => {
                let dir = dir.clone();
                let tails = self.tails.clone();
                tokio::task::spawn_blocking(move || {
                    let _lock = lock_directory(&dir)?;
                    update_header(&dir, &tails, &key, action)
                })
                .await?
            }
        }
    }
    pub async fn save_meta(
        &self,
        key: &str,
        title: Option<&str>,
        model: Option<&str>,
        working_dir: Option<&str>,
    ) -> Result<()> {
        let (title, model, working_dir) = (
            title.map(str::to_owned),
            model.map(str::to_owned),
            working_dir.map(str::to_owned),
        );
        self.meta(key, move |m| {
            m.title = title;
            m.model = model;
            m.working_dir = working_dir;
        })
        .await
    }
    /// Create the session of an agent that `parent` delegated to, with its
    /// settings, in one write. It is left out of
    /// [`list_sessions`](Self::list_sessions), cleared by
    /// [`prune`](Self::prune) with its parent, and still opens by its own
    /// key. Call it before the first entry, so the header never lacks them.
    pub async fn save_child(
        &self,
        key: &str,
        parent: &str,
        title: Option<&str>,
        model: Option<&str>,
        working_dir: Option<&str>,
    ) -> Result<()> {
        let parent = parent.to_owned();
        let (title, model, working_dir) = (
            title.map(str::to_owned),
            model.map(str::to_owned),
            working_dir.map(str::to_owned),
        );
        self.meta(key, move |m| {
            m.parent = Some(parent);
            m.title = title;
            m.model = model;
            m.working_dir = working_dir;
        })
        .await
    }
    pub async fn update_reasoning(&self, key: &str, level: ReasoningLevel) -> Result<()> {
        self.meta(key, move |m| m.reasoning = Some(level)).await
    }
    pub async fn reasoning(&self, key: &str) -> Result<Option<ReasoningLevel>> {
        let key = key.to_owned();
        let store = self.clone();
        tokio::task::spawn_blocking(move || match &store.backend {
            Backend::Memory(data) => Ok(data
                .lock()
                .map_err(|_| anyhow::anyhow!("session lock poisoned"))?
                .get(&key)
                .and_then(|s| s.meta.reasoning)),
            Backend::Files(dir) => {
                let path = session_path(dir, &key);
                if !path.exists() {
                    return Ok(None);
                }
                Ok(read_header(&path)?.meta.reasoning)
            }
        })
        .await?
    }
    pub async fn update_model(&self, key: &str, model: &Model) -> Result<()> {
        let model = model.to_string();
        self.meta(key, move |m| m.model = Some(model)).await
    }
    pub async fn update_working_dir(&self, key: &str, path: &Path) -> Result<()> {
        let path = path
            .to_str()
            .context("session directory is not UTF-8")?
            .to_owned();
        self.meta(key, move |m| m.working_dir = Some(path)).await
    }
    pub async fn update_title(&self, key: &str, title: &str) -> Result<()> {
        let title = title.to_owned();
        self.meta(key, move |m| m.title = Some(title)).await
    }
    pub async fn update_cost_usage(&self, key: &str, cost: &str, usage: &str) -> Result<()> {
        let (cost, usage) = (cost.to_owned(), usage.to_owned());
        self.meta(key, move |m| {
            m.total_cost = Some(cost);
            m.last_usage = Some(usage);
        })
        .await
    }
    pub async fn update_session_usage(
        &self,
        key: &str,
        total: &SessionUsage,
        last: Option<&TokenUsage>,
    ) -> Result<()> {
        self.update_session_usage_by_model(key, total, last, &BTreeMap::new())
            .await
    }

    /// Keeps one request of session `key` until its usage is next saved,
    /// which writes it into that save's usage log entry.
    pub fn record_request(&self, key: &str, request: RequestUsage) {
        // A panic while holding the lock cannot leave the lists half-updated.
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key.to_owned())
            .or_default()
            .push(request);
    }

    fn take_requests(&self, key: &str) -> Vec<RequestUsage> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(key)
            .unwrap_or_default()
    }

    /// Saves the session total and the usage of each model since the last save.
    pub async fn update_session_usage_by_model(
        &self,
        key: &str,
        total: &SessionUsage,
        last: Option<&TokenUsage>,
        by_model: &BTreeMap<String, SessionUsage>,
    ) -> Result<()> {
        let at = chrono::Utc::now().timestamp();
        let zero = SessionUsage::default();
        let turns: Vec<_> = by_model
            .iter()
            .filter_map(|(model, usage)| TurnUsage::between(&zero, usage, at, Some(model.clone())))
            .collect();
        let total = total.clone();
        let last = last.map(serde_json::to_string).transpose()?;
        let requests = self.take_requests(key);
        self.meta(key, move |m| {
            let before = m.total_usage.clone().unwrap_or_default();
            if before != total {
                let logged = m.usage_log.len();
                if turns.is_empty() {
                    m.usage_log
                        .extend(TurnUsage::between(&before, &total, at, m.model.clone()));
                } else {
                    m.usage_log.extend(turns);
                }
                if m.usage_log.len() > logged
                    && let Some(entry) = m.usage_log.last_mut()
                {
                    entry.requests = requests;
                }
            }
            m.total_cost = Some(total.total_cost.to_string());
            m.total_usage = Some(total);
            m.last_usage = last;
        })
        .await
    }
    pub async fn delete_meta(&self, key: &str) -> Result<()> {
        self.meta(key, |m| *m = Metadata::default()).await
    }
}
/// The sessions to clear: those last written before `cutoff`, and agents
/// whose parent is cleared, empty or expired. An agent whose parent has no
/// file yet goes by its own age.
fn expired(data: &BTreeMap<String, Session>, cutoff: i64) -> Vec<String> {
    let old = |session: &Session| {
        session
            .entries
            .iter()
            .map(|e| e.created_at)
            .max()
            .is_some_and(|ts| ts < cutoff)
    };
    data.iter()
        .filter(|(_, session)| match &session.meta.parent {
            None => old(session),
            Some(parent) => match data.get(parent) {
                // Its parent may not be saved yet.
                None => old(session),
                Some(parent) => parent.entries.is_empty() || old(parent),
            },
        })
        .map(|(key, _)| key.clone())
        .collect()
}
fn session_path(dir: &Path, key: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    let name: String = Sha256::digest(key.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    dir.join(format!("{name}.jsonl"))
}

/// Holds the directory lock until dropped. It orders appends and header
/// rewrites against each other and against whole-directory operations.
fn lock_directory(dir: &Path) -> Result<File> {
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".lock"))?;
    lock.lock()?;
    Ok(lock)
}

struct Header {
    key: String,
    meta: Metadata,
    /// The first line uses the first JSONL format, whose entries differ.
    legacy: bool,
    /// Bytes of the header line, newline included.
    len: u64,
}

fn parse_header(line: &str) -> Result<(String, Metadata, bool)> {
    let value: serde_json::Value = serde_json::from_str(line)?;
    if value.get("record").is_some() {
        let Record::Header {
            version,
            chat_key,
            metadata,
        } = serde_json::from_value(value)?
        else {
            anyhow::bail!("missing session header");
        };
        ensure!(version == 1, "unsupported session version {version}");
        Ok((chat_key, metadata, true))
    } else {
        let header: SessionRecord = serde_json::from_value(value)?;
        ensure!(
            header.kind == "system" && header.subtype == "session_metadata",
            "missing session metadata"
        );
        ensure!(
            header.version == 2,
            "unsupported session version {}",
            header.version
        );
        Ok((header.session_id, header.metadata, false))
    }
}

fn read_header_from(path: &Path, lines: &mut impl BufRead) -> Result<Header> {
    let mut line = String::new();
    let len = lines.read_line(&mut line)?;
    ensure!(
        line.ends_with('\n'),
        "missing session header in {}",
        path.display()
    );
    let (key, meta, legacy) = parse_header(&line)?;
    ensure!(
        path.parent()
            .is_some_and(|dir| session_path(dir, &key) == path),
        "session filename does not match key"
    );
    Ok(Header {
        key,
        meta,
        legacy,
        len: len as u64,
    })
}

fn read_header(path: &Path) -> Result<Header> {
    read_header_from(path, &mut BufReader::new(File::open(path)?))
}

/// Streams the entries of one transcript. A final line without a newline is
/// a write that did not finish, and reads as absent.
struct FileReader {
    path: PathBuf,
    lines: BufReader<File>,
    line: String,
    key: String,
    meta: Metadata,
    legacy: bool,
    parent: Option<uuid::Uuid>,
    /// Bytes read so far, which is where the next line starts.
    position: u64,
    /// Bytes of the first line, from the same open file as the lines.
    header_len: u64,
}

impl FileReader {
    fn open(path: &Path) -> Result<Self> {
        let mut lines = BufReader::new(File::open(path)?);
        let header = read_header_from(path, &mut lines)?;
        Ok(Self {
            path: path.to_owned(),
            lines,
            line: String::new(),
            key: header.key,
            meta: header.meta,
            legacy: header.legacy,
            parent: None,
            position: header.len,
            header_len: header.len,
        })
    }

    fn next_entry(&mut self) -> Result<Option<SessionEntry>> {
        self.line.clear();
        let read = self.lines.read_line(&mut self.line)?;
        if read == 0 || !self.line.ends_with('\n') {
            return Ok(None);
        }
        self.position += read as u64;
        let entry = if self.legacy {
            let Record::Entry { entry } = serde_json::from_str(&self.line)? else {
                anyhow::bail!("unexpected session header");
            };
            entry
        } else {
            let record: MessageRecord = serde_json::from_str(&self.line)
                .with_context(|| format!("invalid session record in {}", self.path.display()))?;
            ensure!(
                record.parent_uuid == self.parent,
                "broken session message chain"
            );
            self.parent = Some(record.uuid);
            record.into_entry()?
        };
        ensure!(
            entry.chat_key == self.key,
            "entry belongs to another session"
        );
        Ok(Some(entry))
    }
}

/// The entries of a transcript, read one at a time.
pub struct EntryReader(ReaderSource);

enum ReaderSource {
    Memory(std::vec::IntoIter<SessionEntry>),
    File(Box<FileReader>),
}

impl Iterator for EntryReader {
    type Item = Result<SessionEntry>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.0 {
            ReaderSource::Memory(entries) => entries.next().map(Ok),
            ReaderSource::File(reader) => reader.next_entry().transpose(),
        }
    }
}

/// The first line of a transcript. Positions are counted from its end, since
/// it is rewritten as the session's totals change. A transcript in the first
/// file format is rewritten on its first save, so it is converted before any
/// position is given out.
fn current_header(dir: &Path, key: &str, path: &Path) -> Result<Header> {
    let header = read_header(path)?;
    if !header.legacy {
        return Ok(header);
    }
    let _lock = lock_directory(dir)?;
    if read_header(path)?.legacy {
        write_session(dir, key, &read_session(path)?)?;
    }
    read_header(path)
}

/// A transcript read forward, with where each line starts.
pub struct PositionReader(PositionSource);

enum PositionSource {
    Memory(std::iter::Enumerate<std::vec::IntoIter<Result<SessionEntry>>>),
    File(Box<FileReader>),
}

impl Iterator for PositionReader {
    type Item = Result<(u64, SessionEntry)>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.0 {
            PositionSource::Memory(lines) => lines
                .next()
                .map(|(at, line)| line.map(|entry| (at as u64, entry))),
            PositionSource::File(reader) => {
                let start = reader.position.checked_sub(reader.header_len);
                let entry = reader.next_entry().transpose()?;
                Some(match start {
                    Some(start) => entry.map(|entry| (start, entry)),
                    None => Err(anyhow::anyhow!("transcript position before its first line")),
                })
            }
        }
    }
}

/// Bytes read at a time when reading a transcript backward.
const BACK_BLOCK: usize = 64 * 1024;

/// A transcript read newest line first.
pub enum BackReader {
    /// Lines already read, the newest last.
    Stack(Vec<(u64, SessionEntry)>),
    File(Box<FileBack>),
}

impl Iterator for BackReader {
    /// Where the line starts, and the entry.
    type Item = Result<(u64, SessionEntry)>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Stack(stack) => stack.pop().map(Ok),
            Self::File(back) => back.next_line().transpose(),
        }
    }
}

/// Reads the lines of a file backward in blocks, without the checks that
/// need the lines before them.
pub struct FileBack {
    file: File,
    key: String,
    header_len: u64,
    block: usize,
    /// Where the unread part of the file ends.
    position: u64,
    /// The start of the line that began before the last block, and its end.
    carry: Vec<u8>,
    /// Lines of the last block not yet returned, the newest last.
    ready: Vec<(u64, Vec<u8>)>,
}

impl FileBack {
    /// Open a transcript to read backward from `before`, a position counted
    /// from the end of its first line. The first line is read through the
    /// same open file as the rest, which a rewrite of the first line
    /// replaces with another file.
    fn open(path: &Path, before: u64, block: usize) -> Result<Self> {
        let mut file = File::open(path)?;
        let header = read_header_from(path, &mut BufReader::new(&mut file))?;
        ensure!(!header.legacy, "transcript is in the first file format");
        let header_len = header.len;
        let len = file.metadata()?.len();
        let before = before.saturating_add(header_len);
        // A position a caller got from `append` is a line boundary. The end
        // of the file may follow a write that did not finish.
        let position = if before >= len {
            last_newline(&mut file, len)?.map_or(header_len, |at| at + 1)
        } else {
            before
        }
        .max(header_len);
        Ok(Self {
            file,
            key: header.key,
            header_len,
            block,
            position,
            carry: Vec::new(),
            ready: Vec::new(),
        })
    }

    fn next_line(&mut self) -> Result<Option<(u64, SessionEntry)>> {
        while self.ready.is_empty() {
            if self.position <= self.header_len {
                return Ok(None);
            }
            self.read_block()?;
        }
        let Some((start, line)) = self.ready.pop() else {
            return Ok(None);
        };
        let start = start
            .checked_sub(self.header_len)
            .context("line before the first line")?;
        let record: MessageRecord =
            serde_json::from_slice(&line).context("invalid session record")?;
        let entry = record.into_entry()?;
        ensure!(
            entry.chat_key == self.key,
            "entry belongs to another session"
        );
        Ok(Some((start, entry)))
    }

    fn read_block(&mut self) -> Result<()> {
        let size = self
            .position
            .saturating_sub(self.header_len)
            .min(self.block as u64);
        let start = self.position - size;
        let mut data = vec![0u8; usize::try_from(size)?];
        self.file.seek(SeekFrom::Start(start))?;
        self.file.read_exact(&mut data)?;
        data.append(&mut self.carry);
        self.position = start;
        let mut line_start = 0;
        let mut lines = Vec::new();
        for (at, byte) in data.iter().enumerate() {
            if *byte == b'\n' {
                lines.push((start + line_start as u64, data[line_start..at].to_vec()));
                line_start = at + 1;
            }
        }
        // The text before the first newline began in an earlier block, unless
        // this block starts the body.
        if start > self.header_len && !lines.is_empty() {
            let (_, partial) = lines.remove(0);
            let mut carry = partial;
            carry.push(b'\n');
            self.carry = carry;
        }
        self.ready = lines;
        Ok(())
    }
}

fn read_session(path: &Path) -> Result<Session> {
    let mut reader = FileReader::open(path)?;
    let mut entries = Vec::new();
    while let Some(entry) = reader.next_entry()? {
        entries.push(entry);
    }
    Ok(Session {
        entries,
        meta: reader.meta,
    })
}

fn read_sessions(dir: &Path) -> Result<BTreeMap<String, Session>> {
    let mut data = BTreeMap::new();
    for file in fs::read_dir(dir)? {
        let path = file?.path();
        if path.extension().is_none_or(|e| e != "jsonl") {
            continue;
        }
        let key = read_header(&path)?.key;
        data.insert(key, read_session(&path)?);
    }
    Ok(data)
}

fn sync_directory(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

/// Write a new file next to `path` and move it into place.
fn replace_file(dir: &Path, path: &Path, fill: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let temporary = dir.join(format!(".{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?;
        fill(&mut file)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        sync_directory(dir)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

fn write_header(writer: &mut impl Write, key: &str, meta: &Metadata) -> Result<()> {
    serde_json::to_writer(
        &mut *writer,
        &SessionRecord {
            kind: "system".into(),
            subtype: "session_metadata".into(),
            version: 2,
            session_id: key.to_owned(),
            metadata: meta.clone(),
        },
    )?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn write_session(dir: &Path, key: &str, session: &Session) -> Result<()> {
    replace_file(dir, &session_path(dir, key), |file| {
        write_session_records(file, key, session)
    })
}

fn write_session_records(writer: impl Write, key: &str, session: &Session) -> Result<()> {
    let mut writer = BufWriter::new(writer);
    write_header(&mut writer, key, &session.meta)?;
    let mut parent = None;
    for entry in &session.entries {
        let record = MessageRecord::from_entry(entry, uuid::Uuid::new_v4(), parent)?;
        parent = Some(record.uuid);
        serde_json::to_writer(&mut writer, &record)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Change the header of a transcript. The body is copied as it is, never
/// parsed, so the cost does not grow with the session.
fn update_header(
    dir: &Path,
    tails: &Mutex<HashMap<String, Tail>>,
    key: &str,
    action: impl FnOnce(&mut Metadata),
) -> Result<()> {
    let path = session_path(dir, key);
    tails
        .lock()
        .map_err(|_| anyhow::anyhow!("session tail lock poisoned"))?
        .remove(key);
    if !path.exists() {
        let mut meta = Metadata::default();
        action(&mut meta);
        return replace_file(dir, &path, |file| write_header(file, key, &meta));
    }
    let header = read_header(&path)?;
    if header.legacy {
        let mut session = read_session(&path)?;
        action(&mut session.meta);
        return write_session(dir, key, &session);
    }
    let mut meta = header.meta.clone();
    action(&mut meta);
    if meta == header.meta {
        return Ok(());
    }
    replace_file(dir, &path, |file| {
        write_header(file, key, &meta)?;
        let mut body = File::open(&path)?;
        body.seek(SeekFrom::Start(header.len))?;
        std::io::copy(&mut body, file)?;
        Ok(())
    })
}

/// Position of the last newline before `end`.
fn last_newline(file: &mut File, end: u64) -> Result<Option<u64>> {
    let mut buffer = vec![0u8; 64 * 1024];
    let mut position = end;
    while position > 0 {
        let size = position.min(buffer.len() as u64);
        position -= size;
        let chunk = &mut buffer[..usize::try_from(size)?];
        file.seek(SeekFrom::Start(position))?;
        file.read_exact(chunk)?;
        if let Some(at) = chunk.iter().rposition(|byte| *byte == b'\n') {
            return Ok(Some(position + at as u64));
        }
    }
    Ok(None)
}

/// Find where a transcript ends. A last line without a newline is a write
/// that did not finish; the writer cuts it off.
fn read_tail(file: &mut File) -> Result<Tail> {
    let len = file.metadata()?.len();
    let last = last_newline(file, len)?.context("missing session header")?;
    if last + 1 != len {
        file.set_len(last + 1)?;
    }
    let start = last_newline(file, last)?.map(|at| at + 1);
    let Some(start) = start else {
        return Ok(Tail {
            len: last + 1,
            last_uuid: None,
            last_id: 0,
            last_turn: -1,
        });
    };
    let mut line = vec![0u8; usize::try_from(last - start)?];
    file.seek(SeekFrom::Start(start))?;
    file.read_exact(&mut line)?;
    let record: MessageRecord =
        serde_json::from_slice(&line).context("invalid last session record")?;
    Ok(Tail {
        len: last + 1,
        last_uuid: Some(record.uuid),
        last_id: record.entry_id,
        last_turn: record.turn_index,
    })
}

fn append_entries(
    dir: &Path,
    tails: &Mutex<HashMap<String, Tail>>,
    key: &str,
    entries: Vec<SessionEntry>,
) -> Result<u64> {
    let path = session_path(dir, key);
    if !path.exists() {
        replace_file(dir, &path, |file| {
            write_header(file, key, &Metadata::default())
        })?;
    } else if read_header(&path)?.legacy {
        let session = read_session(&path)?;
        write_session(dir, key, &session)?;
    }
    // Not opened for append: cutting a torn line off needs write access
    // everywhere, and the directory lock makes this the only writer.
    let header_len = read_header(&path)?.len;
    let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
    let len = file.metadata()?.len();
    let cached = tails
        .lock()
        .map_err(|_| anyhow::anyhow!("session tail lock poisoned"))?
        .remove(key)
        .filter(|tail| tail.len == len);
    let mut tail = match cached {
        Some(tail) => tail,
        None => read_tail(&mut file)?,
    };
    let start = tail.len;
    let written = (|| -> Result<()> {
        file.seek(SeekFrom::End(0))?;
        let mut line = Vec::new();
        for mut entry in entries {
            tail.last_id = tail.last_id.checked_add(1).context("entry ID overflow")?;
            tail.last_turn = tail.last_turn.checked_add(1).context("turn overflow")?;
            entry.id = tail.last_id;
            entry.turn_index = tail.last_turn;
            let record = MessageRecord::from_entry(&entry, uuid::Uuid::new_v4(), tail.last_uuid)?;
            line.clear();
            serde_json::to_writer(&mut line, &record)?;
            line.push(b'\n');
            file.write_all(&line)?;
            tail.last_uuid = Some(record.uuid);
        }
        file.sync_data()?;
        Ok(())
    })();
    if let Err(error) = written {
        // Nothing of a failed batch stays, so the caller can retry it whole.
        file.set_len(start)?;
        return Err(error);
    }
    tail.len = file.metadata()?.len();
    tails
        .lock()
        .map_err(|_| anyhow::anyhow!("session tail lock poisoned"))?
        .insert(key.to_owned(), tail);
    // Counted from the end of the first line, which changes size.
    Ok(start.saturating_sub(header_len))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn entry(key: &str, content: &str, turn_index: i64) -> SessionEntry {
        SessionEntry {
            id: 0,
            chat_key: key.into(),
            entry_kind: SessionEntryKind::User,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
            metadata: Some(serde_json::json!({"parts": [{"type":"text","text":"example"}]})),
            turn_index,
            created_at: 100,
        }
    }
    #[derive(Default)]
    struct CountingWriter {
        bytes: Vec<u8>,
        writes: usize,
    }

    impl Write for CountingWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.writes += 1;
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn multiline_session() -> Session {
        let text = "example \"quoted\" line\n".repeat(64);
        Session {
            entries: (0..1000)
                .map(|index| entry("example", &text, index))
                .collect(),
            ..Session::default()
        }
    }

    #[cfg(unix)]
    #[test]
    fn closing_a_writer_releases_the_lock_with_an_inherited_descriptor() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let writer = store.claim_writer("example").unwrap().unwrap();
        let inherited = writer.0.try_clone().unwrap();
        assert!(store.claim_writer("example").is_err());
        drop(writer);
        let next = store.claim_writer("example").unwrap().unwrap();
        drop(inherited);
        assert!(store.claim_writer("example").is_err());
        drop(next);
    }

    #[test]
    fn session_serialization_batches_small_writes() {
        let session = multiline_session();
        let mut writer = CountingWriter::default();
        write_session_records(&mut writer, "example", &session).unwrap();
        assert!(
            writer.writes < session.entries.len(),
            "{} writes for {} records",
            writer.writes,
            session.entries.len()
        );
        let lines: Vec<_> = writer
            .bytes
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(lines.len(), session.entries.len() + 1);
        for (line, entry) in lines[1..].iter().zip(&session.entries) {
            let record: MessageRecord = serde_json::from_slice(line).unwrap();
            assert_eq!(record.message.content, entry.content);
        }
    }

    #[test]
    fn large_multiline_sessions_round_trip() {
        let directory = tempfile::tempdir().unwrap();
        let session = multiline_session();
        write_session(directory.path(), "example", &session).unwrap();
        assert_eq!(
            read_session(&session_path(directory.path(), "example"))
                .unwrap()
                .entries,
            session.entries
        );
    }

    #[test]
    fn session_serialization_propagates_buffer_flush_errors() {
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("write failed"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        assert!(write_session_records(FailingWriter, "example", &Session::default()).is_err());
    }

    #[tokio::test]
    async fn message_envelopes_preserve_fields_and_stable_parent_links() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let mut assistant = entry("example", "answer", 1);
        assistant.entry_kind = SessionEntryKind::Assistant;
        assistant.tool_calls =
            Some(serde_json::json!([{ "id": "call", "name": "example", "arguments": {} }]));
        let entries = [entry("example", "question", 0), assistant];
        store.append("example", &entries, None).await.unwrap();
        let path = session_path(dir.path(), "example");
        let text = fs::read_to_string(&path).unwrap();
        let records: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records[0]["type"], "system");
        assert_eq!(records[1]["type"], "user");
        assert_eq!(records[1]["sessionId"], "example");
        assert!(records[1]["parentUuid"].is_null());
        assert_eq!(records[2]["parentUuid"], records[1]["uuid"]);
        assert_eq!(records[2]["message"]["role"], "assistant");
        assert_eq!(records[2]["message"]["content"], "answer");
        assert!(records[2]["timestamp"].as_str().unwrap().ends_with('Z'));
        let loaded = store.load("example").await.unwrap();
        assert_eq!(loaded[1].tool_calls, entries[1].tool_calls);
        assert_eq!(loaded[1].content, "answer");
        store.update_title("example", "Title").await.unwrap();
        let updated = fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().nth(1), updated.lines().nth(1));
        // A branch into an existing conversation can contain identical entries.
        store.branch("example", "example").await.unwrap();
        assert_eq!(store.load("example").await.unwrap().len(), 4);
    }

    fn body(path: &Path) -> Vec<u8> {
        let bytes = fs::read(path).unwrap();
        let start = bytes.iter().position(|b| *b == b'\n').unwrap() + 1;
        bytes[start..].to_vec()
    }

    #[tokio::test]
    async fn appends_extend_the_chain_and_leave_earlier_bytes_alone() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let path = session_path(dir.path(), key);
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append(key, &[entry(key, "one", 7), entry(key, "two", 7)], None)
            .await
            .unwrap();
        let before = fs::read(&path).unwrap();

        // A new handle reads the last line; the same handle uses its cache.
        let reopened = SessionStore::open(dir.path()).unwrap();
        reopened
            .append(key, &[entry(key, "three", 0)], None)
            .await
            .unwrap();
        reopened
            .append(key, &[entry(key, "four", 0)], None)
            .await
            .unwrap();
        let after = fs::read(&path).unwrap();
        assert!(after.starts_with(&before));

        let records: Vec<serde_json::Value> = String::from_utf8(after)
            .unwrap()
            .lines()
            .skip(1)
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records.len(), 4);
        assert!(records[0]["parentUuid"].is_null());
        for pair in records.windows(2) {
            assert_eq!(pair[1]["parentUuid"], pair[0]["uuid"]);
        }
        let ids: Vec<_> = records.iter().map(|r| r["entryId"].as_i64()).collect();
        let turns: Vec<_> = records.iter().map(|r| r["turnIndex"].as_i64()).collect();
        assert_eq!(ids, [Some(1), Some(2), Some(3), Some(4)]);
        assert_eq!(turns, [Some(0), Some(1), Some(2), Some(3)]);
        let loaded = reopened.load(key).await.unwrap();
        let text: Vec<_> = loaded.iter().map(|e| e.content.as_str()).collect();
        assert_eq!(text, ["one", "two", "three", "four"]);
    }

    #[tokio::test]
    async fn a_header_change_keeps_the_body_and_later_appends_continue() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let path = session_path(dir.path(), key);
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append(key, &[entry(key, "one", 0)], None)
            .await
            .unwrap();
        let body_before = body(&path);
        store.update_title(key, "Title").await.unwrap();
        assert_eq!(body(&path), body_before);
        let header: serde_json::Value =
            serde_json::from_str(fs::read_to_string(&path).unwrap().lines().next().unwrap())
                .unwrap();
        assert_eq!(header["metadata"]["title"], "Title");

        store
            .append(key, &[entry(key, "two", 0)], None)
            .await
            .unwrap();
        assert!(body(&path).starts_with(&body_before));
        let loaded = store.load(key).await.unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[1].id, 2);
        let summary = store.header(key).await.unwrap().unwrap();
        assert_eq!(summary.title.as_deref(), Some("Title"));
    }

    #[tokio::test]
    async fn a_failed_batch_leaves_no_lines_behind() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let path = session_path(dir.path(), key);
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append(key, &[entry(key, "saved", 0)], None)
            .await
            .unwrap();
        let before = fs::read(&path).unwrap();

        // The second entry cannot be written, after the first was.
        let mut bad = entry(key, "bad", 0);
        bad.created_at = i64::MAX;
        let batch = [entry(key, "good", 0), bad];
        assert!(store.append(key, &batch, None).await.is_err());
        assert_eq!(fs::read(&path).unwrap(), before);

        store.append(key, &batch[..1], None).await.unwrap();
        let loaded = store.load(key).await.unwrap();
        let text: Vec<_> = loaded.iter().map(|e| e.content.as_str()).collect();
        assert_eq!(text, ["saved", "good"]);
    }

    #[tokio::test]
    async fn append_returns_where_the_batch_starts_and_reading_back_matches_forward() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let path = session_path(dir.path(), key);
        let store = SessionStore::open(dir.path()).unwrap();
        let mut starts = Vec::new();
        for batch in 0..6 {
            let entries: Vec<_> = (0..5)
                .map(|n| {
                    entry(
                        key,
                        &format!("{batch}-{n} {}", "x".repeat(batch * 53 + n * 7)),
                        0,
                    )
                })
                .collect();
            starts.push(store.append(key, &entries, None).await.unwrap());
        }
        assert_eq!(starts[0], 0);
        let forward: Vec<_> = store
            .read(key)
            .unwrap()
            .map(|entry| entry.unwrap().content)
            .collect();
        assert_eq!(forward.len(), 30);

        // Every block size, including ones smaller than a line.
        for block in [1, 7, 64, 500, BACK_BLOCK] {
            let back = FileBack::open(&path, u64::MAX, block).unwrap();
            let mut offsets = Vec::new();
            let mut got = Vec::new();
            for line in BackReader::File(Box::new(back)) {
                let (at, entry) = line.unwrap();
                offsets.push(at);
                got.push(entry.content);
            }
            got.reverse();
            assert_eq!(got, forward, "block {block}");
            assert!(offsets.windows(2).all(|pair| pair[0] > pair[1]));
        }

        // The first line is rewritten as totals change; positions hold.
        store
            .update_title(key, &"a longer title ".repeat(40))
            .await
            .unwrap();
        // Reading back from a batch start leaves out that batch.
        let lines: Vec<_> = store
            .read_back(key, starts[3])
            .unwrap()
            .map(|line| line.unwrap().1.content)
            .collect();
        assert_eq!(lines.len(), 15);
        assert_eq!(lines[0], forward[14]);
        assert_eq!(lines[14], forward[0]);
    }

    #[tokio::test]
    async fn reading_back_ignores_a_torn_tail_and_reads_old_and_memory_transcripts() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let path = session_path(dir.path(), key);
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append(key, &[entry(key, "one", 0), entry(key, "two", 0)], None)
            .await
            .unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes.extend_from_slice(b"{\"type\":\"user\",\"uu");
        fs::write(&path, &bytes).unwrap();
        let text: Vec<_> = store
            .read_back(key, u64::MAX)
            .unwrap()
            .map(|line| line.unwrap().1.content)
            .collect();
        assert_eq!(text, ["two", "one"]);

        let old = format!(
            "{}\n{}\n{}\n",
            serde_json::to_string(&Record::Header {
                version: 1,
                chat_key: "legacy".into(),
                metadata: Metadata::default()
            })
            .unwrap(),
            serde_json::to_string(&Record::Entry {
                entry: entry("legacy", "saved", 0)
            })
            .unwrap(),
            serde_json::to_string(&Record::Entry {
                entry: entry("legacy", "later", 1)
            })
            .unwrap()
        );
        fs::write(session_path(dir.path(), "legacy"), old).unwrap();
        let text: Vec<_> = store
            .read_back("legacy", u64::MAX)
            .unwrap()
            .map(|line| line.unwrap().1.content)
            .collect();
        assert_eq!(text, ["later", "saved"]);

        let memory = SessionStore::in_memory();
        let first = memory
            .append(key, &[entry(key, "a", 0), entry(key, "b", 0)], None)
            .await
            .unwrap();
        let second = memory
            .append(key, &[entry(key, "c", 0)], None)
            .await
            .unwrap();
        assert_eq!((first, second), (0, 2));
        let text: Vec<_> = memory
            .read_back(key, second)
            .unwrap()
            .map(|line| line.unwrap().1.content)
            .collect();
        assert_eq!(text, ["b", "a"]);
    }

    #[tokio::test]
    async fn positions_from_an_old_format_transcript_survive_its_first_save() {
        let dir = tempfile::tempdir().unwrap();
        let key = "legacy";
        let old = format!(
            "{}\n{}\n{}\n",
            serde_json::to_string(&Record::Header {
                version: 1,
                chat_key: key.into(),
                metadata: Metadata::default()
            })
            .unwrap(),
            serde_json::to_string(&Record::Entry {
                entry: entry(key, "saved", 0)
            })
            .unwrap(),
            serde_json::to_string(&Record::Entry {
                entry: entry(key, "later", 1)
            })
            .unwrap()
        );
        fs::write(session_path(dir.path(), key), old).unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let positions: Vec<_> = store
            .read_back(key, u64::MAX)
            .unwrap()
            .map(|line| line.unwrap().0)
            .collect();
        // The first save rewrites the file and the first line.
        let start = store
            .append(key, &[entry(key, "new", 0)], None)
            .await
            .unwrap();
        store.update_title(key, "Title").await.unwrap();
        let text: Vec<_> = store
            .read_back(key, positions[0])
            .unwrap()
            .map(|line| line.unwrap().1.content)
            .collect();
        assert_eq!(text, ["saved"]);
        let text: Vec<_> = store
            .read_back(key, start)
            .unwrap()
            .map(|line| line.unwrap().1.content)
            .collect();
        assert_eq!(text, ["later", "saved"]);
    }

    #[tokio::test]
    async fn readers_keep_their_own_first_line_when_the_file_is_replaced_under_them() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let store = SessionStore::open(dir.path()).unwrap();
        let entries: Vec<_> = (0..20)
            .map(|n| entry(key, &format!("line {n}"), 0))
            .collect();
        store.append(key, &entries, None).await.unwrap();

        let mut back = store.read_back(key, u64::MAX).unwrap();
        let mut forward = store.read_positions(key).unwrap();
        // The first line is rewritten, which puts a new file in place.
        store
            .update_title(key, &"a title that makes the first line longer ".repeat(30))
            .await
            .unwrap();
        let back: Vec<_> = back.by_ref().map(|line| line.unwrap().1.content).collect();
        assert_eq!(back.len(), 20);
        assert_eq!(back[0], "line 19");
        let forward: Vec<_> = forward.by_ref().map(|line| line.unwrap()).collect();
        assert_eq!(forward.len(), 20);
        assert_eq!(forward[0].0, 0);
        assert!(forward.windows(2).all(|pair| pair[0].0 < pair[1].0));
    }

    #[tokio::test]
    async fn a_torn_last_line_is_ignored_and_cut_off_by_the_next_append() {
        let dir = tempfile::tempdir().unwrap();
        let key = "example";
        let path = session_path(dir.path(), key);
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append(key, &[entry(key, "saved", 0)], None)
            .await
            .unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes.extend_from_slice(b"{\"type\":\"user\",\"uu");
        fs::write(&path, &bytes).unwrap();

        let reopened = SessionStore::open(dir.path()).unwrap();
        assert_eq!(reopened.load(key).await.unwrap().len(), 1);
        reopened
            .append(key, &[entry(key, "next", 0)], None)
            .await
            .unwrap();
        let loaded = reopened.load(key).await.unwrap();
        let text: Vec<_> = loaded.iter().map(|e| e.content.as_str()).collect();
        assert_eq!(text, ["saved", "next"]);
    }

    #[tokio::test]
    async fn reads_previous_jsonl_format_and_upgrades_on_write() {
        let dir = tempfile::tempdir().unwrap();
        let path = session_path(dir.path(), "example");
        let old = format!(
            "{}\n{}\n",
            serde_json::to_string(&Record::Header {
                version: 1,
                chat_key: "example".into(),
                metadata: Metadata::default()
            })
            .unwrap(),
            serde_json::to_string(&Record::Entry {
                entry: entry("example", "saved", 0)
            })
            .unwrap()
        );
        fs::write(&path, old).unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        assert_eq!(store.load("example").await.unwrap()[0].content, "saved");
        store.update_title("example", "Updated").await.unwrap();
        let text = fs::read_to_string(path).unwrap();
        let header: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(header["version"], 2);
        assert_eq!(store.load("example").await.unwrap()[0].content, "saved");
    }
    #[tokio::test]
    async fn rejects_broken_parent_chain() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append(
                "example",
                &[entry("example", "one", 0), entry("example", "two", 1)],
                None,
            )
            .await
            .unwrap();
        let path = session_path(dir.path(), "example");
        let text = fs::read_to_string(&path).unwrap();
        let mut records: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        records[2]["parentUuid"] = serde_json::Value::Null;
        let broken = records.iter().map(|r| format!("{r}\n")).collect::<String>();
        fs::write(&path, &broken).unwrap();
        assert!(store.load("example").await.is_err());
        store.update_title("example", "Title").await.unwrap();
        assert_eq!(body(&path), body_of(&broken));
    }

    fn body_of(text: &str) -> Vec<u8> {
        text.split_once('\n').unwrap().1.as_bytes().to_vec()
    }
    #[tokio::test]
    async fn saved_usage_lists_each_request_since_the_previous_save() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let key = "chat";
        let model: Model = "openrouter:google/gemini-4-carbon".parse().unwrap();
        let request = |cached, provider: &str| {
            RequestUsage::new(
                &model,
                &TokenUsage {
                    prompt_tokens: 1_000,
                    cache_read_tokens: cached,
                    completion_tokens: 10,
                    provider: Some(provider.to_owned()),
                    ..TokenUsage::default()
                },
            )
        };
        let total = |input_tokens| SessionUsage {
            input_tokens,
            ..SessionUsage::default()
        };
        store.record_request(key, request(900, "Google AI Studio"));
        store.record_request(key, request(0, "Google Vertex"));
        store
            .update_session_usage(key, &total(2_000), None)
            .await
            .unwrap();
        store.record_request(key, request(950, "Google AI Studio"));
        store
            .update_session_usage(key, &total(3_000), None)
            .await
            .unwrap();

        let saved = fs::read_to_string(session_path(dir.path(), key)).unwrap();
        let header: serde_json::Value =
            serde_json::from_str(saved.lines().next().unwrap()).unwrap();
        let log = header["metadata"]["usage_log"].as_array().unwrap();
        let requests = |row: usize| log[row]["requests"].as_array().unwrap().clone();
        assert_eq!(requests(0).len(), 2);
        assert_eq!(requests(0)[1]["provider"], "Google Vertex");
        assert_eq!(requests(0)[1]["cached_tokens"], 0);
        assert_eq!(requests(0)[1]["prompt_tokens"], 1_000);
        assert_eq!(requests(0)[1]["model"], "openrouter:google/gemini-4-carbon");
        assert_eq!(requests(1).len(), 1);
        assert_eq!(requests(1)[0]["cached_tokens"], 950);

        // Entries saved before requests were logged still read.
        let old: TurnUsage = serde_json::from_value(serde_json::json!({
            "at": 1, "model": "provider:model", "input_tokens": 5,
            "cached_input_tokens": 0, "output_tokens": 1, "cost": "0"
        }))
        .unwrap();
        assert!(old.requests.is_empty());
    }

    #[tokio::test]
    async fn a_mixed_model_turn_is_saved_once_with_its_billed_costs() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let key = "chat";
        let part = |input_tokens, cost: &str| SessionUsage {
            input_tokens,
            total_cost: cost.parse().unwrap(),
            ..SessionUsage::default()
        };
        let by_model = BTreeMap::from([
            ("openrouter:first".to_owned(), part(30, "0.25")),
            ("openrouter:second".to_owned(), part(5, "0.10")),
        ]);
        for _ in 0..2 {
            store
                .update_session_usage_by_model(key, &part(35, "0.35"), None, &by_model)
                .await
                .unwrap();
        }
        let saved = fs::read_to_string(session_path(dir.path(), key)).unwrap();
        let header: serde_json::Value =
            serde_json::from_str(saved.lines().next().unwrap()).unwrap();
        let rows = header["metadata"]["usage_log"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (row, (model, usage)) in rows.iter().zip(by_model) {
            assert_eq!(row["model"], model);
            assert_eq!(row["input_tokens"], usage.input_tokens);
            assert_eq!(row["cost"], usage.total_cost.to_string());
            assert_eq!(row["cost_known"], true);
        }
    }

    #[tokio::test]
    async fn round_trip_append_branch_and_prune() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let key = "../".repeat(100);
        store
            .append(&key, &[entry(&key, "hello\nworld", 0)], None)
            .await
            .unwrap();
        store
            .save_meta(
                &key,
                Some("Title"),
                Some("provider:model"),
                Some("/path/to/work"),
            )
            .await
            .unwrap();
        store
            .update_reasoning(&key, ReasoningLevel::High)
            .await
            .unwrap();
        let usage = SessionUsage {
            input_tokens: 123,
            ..SessionUsage::default()
        };
        store
            .update_session_usage(&key, &usage, None)
            .await
            .unwrap();
        let reopened = SessionStore::open(dir.path()).unwrap();
        assert_eq!(
            reopened.load(&key).await.unwrap()[0].content,
            "hello\nworld"
        );
        let summary = &reopened.list_sessions().await.unwrap()[0];
        assert_eq!(summary.total_usage.as_ref(), Some(&usage));
        let more = SessionUsage {
            input_tokens: 200,
            cached_input_tokens: Some(50),
            output_tokens: 10,
            total_cost: "0.25".parse().unwrap(),
            ..SessionUsage::default()
        };
        reopened
            .update_session_usage(&key, &more, None)
            .await
            .unwrap();
        reopened
            .update_session_usage(&key, &more, None)
            .await
            .unwrap();
        let header = fs::read_to_string(session_path(dir.path(), &key)).unwrap();
        let header: serde_json::Value =
            serde_json::from_str(header.lines().next().unwrap()).unwrap();
        let log = &header["metadata"]["usage_log"];
        assert_eq!(log.as_array().unwrap().len(), 2);
        assert_eq!(log[0]["input_tokens"], 123);
        assert_eq!(log[1]["input_tokens"], 77);
        assert_eq!(log[1]["cached_input_tokens"], 50);
        assert_eq!(log[1]["output_tokens"], 10);
        assert_eq!(log[1]["cost"], "0.25");
        assert_eq!(log[1]["model"], "provider:model");
        assert_eq!(summary.title.as_deref(), Some("Title"));
        assert_eq!(
            reopened.reasoning(&key).await.unwrap(),
            Some(ReasoningLevel::High)
        );
        reopened
            .append(&key, &[entry(&key, "second", 0)], None)
            .await
            .unwrap();
        assert_eq!(reopened.branch(&key, "branch").await.unwrap(), 2);
        assert_eq!(reopened.load("branch").await.unwrap()[0].chat_key, "branch");
        assert_eq!(reopened.prune(1).await.unwrap(), 4);
        assert!(reopened.list_sessions().await.unwrap().is_empty());
    }
    #[tokio::test]
    async fn independent_handles_do_not_lose_updates() {
        let dir = tempfile::tempdir().unwrap();
        let a = SessionStore::open(dir.path()).unwrap();
        let b = SessionStore::open(dir.path()).unwrap();
        let one = entry("same", "one", 0);
        let two = entry("same", "two", 1);
        let (one, two) = ([one], [two]);
        let (a, b) = tokio::join!(a.append("same", &one, None), b.append("same", &two, None));
        a.unwrap();
        b.unwrap();
        assert_eq!(
            SessionStore::open(dir.path())
                .unwrap()
                .load("same")
                .await
                .unwrap()
                .len(),
            2
        );
    }
    #[tokio::test]
    async fn a_child_session_has_its_parent_in_the_header_and_is_not_listed() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append("parent", &[entry("parent", "question", 0)], None)
            .await
            .unwrap();
        store
            .save_child(
                "agent_1",
                "parent",
                Some("Scout"),
                Some("p:m"),
                Some("/path/to/work"),
            )
            .await
            .unwrap();
        store
            .append("agent_1", &[entry("agent_1", "task", 0)], None)
            .await
            .unwrap();

        let header = fs::read_to_string(session_path(dir.path(), "agent_1")).unwrap();
        let header: serde_json::Value =
            serde_json::from_str(header.lines().next().unwrap()).unwrap();
        assert_eq!(header["metadata"]["parent"], "parent");
        assert_eq!(header["metadata"]["working_dir"], "/path/to/work");
        assert_eq!(store.load("agent_1").await.unwrap()[0].content, "task");
        let listed = store.list_sessions().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].chat_key, "parent");
        let parent = fs::read_to_string(session_path(dir.path(), "parent")).unwrap();
        let parent: serde_json::Value =
            serde_json::from_str(parent.lines().next().unwrap()).unwrap();
        assert!(parent["metadata"].get("parent").is_none());
    }
    #[tokio::test]
    async fn agents_are_pruned_with_their_parent_and_counted_the_same() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let now = chrono::Utc::now().timestamp();
        let write = |key: &'static str, parent: Option<&'static str>, at: i64| {
            let store = store.clone();
            async move {
                if let Some(parent) = parent {
                    store
                        .save_child(key, parent, None, None, None)
                        .await
                        .unwrap();
                }
                let mut line = entry(key, "text", 0);
                line.created_at = at;
                store.append(key, &[line], None).await.unwrap();
            }
        };
        write("old_parent", None, 100).await;
        write("agent_of_old", Some("old_parent"), now).await;
        write("new_parent", None, now).await;
        write("agent_of_new", Some("new_parent"), 100).await;
        write("agent_orphan", Some("missing"), now).await;
        write("agent_old_orphan", Some("missing"), 100).await;

        assert_eq!(store.prunable(30).await.unwrap(), 3);
        assert_eq!(store.prune(30).await.unwrap(), 3);
        assert!(store.load("old_parent").await.unwrap().is_empty());
        assert!(store.load("agent_of_old").await.unwrap().is_empty());
        assert!(store.load("agent_old_orphan").await.unwrap().is_empty());
        assert_eq!(store.load("agent_orphan").await.unwrap().len(), 1);
        assert_eq!(store.load("new_parent").await.unwrap().len(), 1);
        assert_eq!(store.load("agent_of_new").await.unwrap().len(), 1);
        assert_eq!(store.prunable(30).await.unwrap(), 0);
    }
    #[tokio::test]
    async fn malformed_record_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        store
            .append("key", &[entry("key", "saved", 0)], None)
            .await
            .unwrap();
        let path = session_path(dir.path(), "key");
        let mut bytes = fs::read(&path).unwrap();
        bytes.extend_from_slice(b"{broken\n");
        fs::write(&path, &bytes).unwrap();
        assert!(store.load("key").await.is_err());
        assert!(store.list_sessions().await.is_err());
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    #[cfg(feature = "session-sqlite-import")]
    #[tokio::test]
    async fn imports_old_schema_without_changing_source_or_resurrecting_deleted_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("sessions.db");
        {
            let conn = rusqlite::Connection::open(&source).unwrap();
            conn.execute_batch("CREATE TABLE sessions (id INTEGER PRIMARY KEY,chat_key TEXT,entry_kind TEXT,content TEXT,tool_calls TEXT,tool_call_id TEXT,tool_name TEXT,metadata TEXT,turn_index INTEGER,created_at INTEGER);
          CREATE TABLE session_meta(chat_key TEXT PRIMARY KEY,title TEXT,model TEXT,created_at INTEGER);
          INSERT INTO sessions VALUES (1,'old','{\"type\":\"user\"}','question',NULL,NULL,NULL,NULL,0,100);
          INSERT INTO session_meta VALUES ('old','Title','provider:model',100);").unwrap();
        }
        let original = fs::read(&source).unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        store.import_sqlite(&source).await.unwrap();
        assert_eq!(store.load("old").await.unwrap()[0].content, "question");
        assert_eq!(
            store.list_sessions().await.unwrap()[0].title.as_deref(),
            Some("Title")
        );
        assert_eq!(fs::read(&source).unwrap(), original);
        store.delete_session("old").await.unwrap();
        store.delete_meta("old").await.unwrap();
        let reopened = SessionStore::open(dir.path()).unwrap();
        reopened.import_sqlite(&source).await.unwrap();
        assert!(reopened.load("old").await.unwrap().is_empty());
    }
}
