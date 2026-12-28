use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};

use async_trait::async_trait;
use flashmind_core::{
    ChildInfo, ChildTranscripts, CompletedToolCall, Conversation, ConversationEntry, EntryKind,
};
use flashmind_memory::session::{
    SessionEntry, SessionEntryKind, SessionStore, SessionSummary, SessionWriter,
};
use flashmind_types::llm::TokenUsage;
use flashmind_types::{AgentEvent, Model, SessionId, SessionUsage};
use rust_decimal::Decimal;

use crate::lock;
use crate::paths::data_dir;

pub(crate) async fn open_session_directory(directory: PathBuf) -> Result<SessionStore> {
    SessionStore::open(directory)
}

pub(crate) async fn open_ephemeral_store() -> Result<SessionStore> {
    Ok(SessionStore::in_memory())
}

pub async fn open_session_store() -> Result<SessionStore> {
    let cwd = std::env::current_dir()?;
    open_session_store_for(&cwd).await
}

pub async fn open_session_store_for(cwd: &Path) -> Result<SessionStore> {
    let dir_hash = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        cwd.hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    };
    let sessions_dir = data_dir()?.join("sessions").join(&dir_hash);
    std::fs::create_dir_all(&sessions_dir)?;
    open_session_directory(sessions_dir).await
}

/// Open every session store across all working directories.
/// Returns `(store, sessions)` pairs so the caller can load from the right store.
pub async fn list_all_sessions() -> Result<Vec<(SessionStore, Vec<SessionSummary>)>> {
    let sessions_root = data_dir()?.join("sessions");
    if !sessions_root.exists() {
        return Ok(Vec::new());
    }

    let mut results = Vec::new();
    let entries = std::fs::read_dir(&sessions_root)?;
    for entry in entries {
        let entry = entry?;
        let directory = entry.path();
        if !directory.is_dir() || entry.file_name() == "display" {
            continue;
        }
        let store = match open_session_directory(directory).await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let sessions = store.list_sessions().await.unwrap_or_default();
        if !sessions.is_empty() {
            results.push((store, sessions));
        }
    }

    Ok(results)
}

pub fn new_session_key() -> String {
    format!("session_{}", uuid::Uuid::new_v4().as_simple())
}

/// Saves each delegated agent as its own session beside its parent, under
/// the key `agent_<id>`. The header names the parent, so the agent is not
/// listed.
pub(crate) struct ChildSaver {
    /// The open session and where it is saved.
    current: Mutex<(SessionStore, String)>,
    /// Each opened agent's store and write claim, which stay put when the
    /// session changes. The claim keeps another session from opening the
    /// agent while it runs.
    homes: Mutex<HashMap<uuid::Uuid, Home>>,
}

struct Home {
    store: SessionStore,
    writer: Option<Arc<SessionWriter>>,
}

impl ChildSaver {
    pub(crate) fn new(store: SessionStore, parent: &str) -> Self {
        Self {
            current: Mutex::new((store, parent.to_owned())),
            homes: Mutex::default(),
        }
    }

    /// Agents spawned from now on belong to `parent`, saved in `store`.
    pub(crate) fn follow(&self, store: &SessionStore, parent: &str) {
        *lock(&self.current) = (store.clone(), parent.to_owned());
    }

    fn key(id: uuid::Uuid) -> String {
        format!("agent_{}", id.as_simple())
    }

    fn home(&self, id: uuid::Uuid) -> Result<(SessionStore, Option<Arc<SessionWriter>>)> {
        let homes = lock(&self.homes);
        let home = homes.get(&id).context("the agent was not opened")?;
        Ok((home.store.clone(), home.writer.clone()))
    }
}

#[async_trait]
impl ChildTranscripts for ChildSaver {
    async fn opened(&self, child: &ChildInfo<'_>) -> Result<()> {
        let key = Self::key(child.id);
        let (store, parent) = lock(&self.current).clone();
        let title: String = child.name.map_or_else(
            || {
                child
                    .task
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .chars()
                    .take(80)
                    .collect()
            },
            str::to_owned,
        );
        let writer = store.claim_writer(&key)?.map(Arc::new);
        store
            .save_child(
                &key,
                &parent,
                Some(&title),
                Some(&child.model.to_string()),
                child.working_dir.and_then(Path::to_str),
            )
            .await?;
        lock(&self.homes).insert(child.id, Home { store, writer });

        Ok(())
    }

    async fn model_changed(&self, id: uuid::Uuid, model: &Model) -> Result<()> {
        let (store, _) = self.home(id)?;
        store.update_model(&Self::key(id), model).await
    }

    fn closed(&self, id: uuid::Uuid) {
        lock(&self.homes).remove(&id);
    }

    async fn append(&self, id: uuid::Uuid, entries: &[ConversationEntry]) -> Result<()> {
        let key = Self::key(id);
        let (store, writer) = self.home(id)?;
        let entries: Vec<SessionEntry> = entries
            .iter()
            .map(|entry| conv_to_session(entry, &key, 0))
            .collect();
        store.append(&key, &entries, writer).await.map(drop)
    }
}

/// Provider cache routing shared by every session and subagent in `dir`.
///
/// They share their tools and most of their system prompt, so one key per
/// directory sends them to the same backend, where they can read each other's
/// prompt cache. The canonical path is hashed, so aliases share a key and the
/// path never leaves the machine.
pub fn cache_key(dir: &Path) -> Result<SessionId> {
    let dir = dir
        .canonicalize()
        .context("resolving the cache directory")?;
    let mut hash = Sha256::new();
    hash.update(b"flsh:project-cache:v1\0");
    hash.update(dir.as_os_str().as_encoded_bytes());
    let key: String = hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    key.parse().map_err(Into::into)
}

pub fn conv_to_session(entry: &ConversationEntry, chat_key: &str, turn_index: i64) -> SessionEntry {
    let (kind, tool_calls, tool_call_id, metadata) = match &entry.kind {
        EntryKind::SystemPrompt(_) => (SessionEntryKind::SystemPrompt, None, None, None),
        EntryKind::Developer { tag, metadata, .. } => (
            SessionEntryKind::Developer { tag: tag.clone() },
            None,
            None,
            metadata.clone(),
        ),
        EntryKind::User { parts, .. } => (
            SessionEntryKind::User,
            None,
            None,
            parts
                .as_ref()
                .map(|parts| serde_json::json!({ "parts": parts })),
        ),
        EntryKind::Assistant {
            tool_calls,
            reasoning,
            reasoning_details,
            reasoning_model,
            reasoning_prefix,
            ..
        } => {
            let tc = tool_calls
                .as_ref()
                .and_then(|v| serde_json::to_value(v).ok());
            let meta =
                (reasoning.is_some() || !reasoning_details.is_empty() || reasoning_model.is_some())
                    .then(|| {
                        serde_json::json!({
                            "reasoning": reasoning,
                            "reasoning_details": reasoning_details,
                            "reasoning_model": reasoning_model,
                            "reasoning_prefix": reasoning_prefix,
                        })
                    });
            (SessionEntryKind::Assistant, tc, None, meta)
        }
        EntryKind::Tool { call_id, parts, .. } => (
            SessionEntryKind::Tool,
            None,
            Some(call_id.clone()),
            (!parts.is_empty()).then(|| serde_json::json!({ "parts": parts })),
        ),
    };

    SessionEntry {
        id: 0,
        chat_key: chat_key.to_string(),
        entry_kind: kind,
        content: entry.content().to_string(),
        tool_calls,
        tool_call_id,
        tool_name: None,
        metadata,
        turn_index,
        created_at: entry.timestamp.timestamp(),
    }
}

/// A field of the entry's metadata, or `None` when it is absent or not a `T`.
fn metadata<T: DeserializeOwned>(entry: &SessionEntry, field: &str) -> Option<T> {
    let value = entry.metadata.as_ref()?.get(field)?;
    serde_json::from_value(value.clone()).ok()
}

pub fn session_to_conv(entry: &SessionEntry) -> ConversationEntry {
    let ts = chrono::DateTime::from_timestamp(entry.created_at, 0).unwrap_or_else(chrono::Utc::now);

    let kind = match &entry.entry_kind {
        SessionEntryKind::SystemPrompt => EntryKind::SystemPrompt(entry.content.clone()),
        SessionEntryKind::Developer { tag } => EntryKind::Developer {
            content: entry.content.clone(),
            tag: tag.clone(),
            metadata: entry.metadata.clone(),
        },
        SessionEntryKind::User => EntryKind::User {
            content: entry.content.clone(),
            parts: metadata(entry, "parts"),
        },
        SessionEntryKind::Assistant => EntryKind::Assistant {
            content: entry.content.clone(),
            tool_calls: entry
                .tool_calls
                .as_ref()
                .and_then(|calls| serde_json::from_value(calls.clone()).ok()),
            reasoning: metadata(entry, "reasoning"),
            reasoning_details: metadata(entry, "reasoning_details").unwrap_or_default(),
            reasoning_model: metadata(entry, "reasoning_model"),
            reasoning_prefix: metadata(entry, "reasoning_prefix"),
        },
        SessionEntryKind::Tool => EntryKind::Tool {
            call_id: entry.tool_call_id.clone().unwrap_or_default(),
            output: entry.content.clone(),
            parts: metadata(entry, "parts").unwrap_or_default(),
        },
    };

    ConversationEntry {
        kind,
        timestamp: ts,
    }
}

/// Developer lines that carry the extra system instructions of an ACP session.
pub(crate) const SYSTEM_INSTRUCTIONS_TAG: &str = "acp_system_instructions";

/// The result given to a tool call a closed session never saw finish.
pub(crate) const INTERRUPTED_TOOL: &str =
    "The previous session ended before this tool result was saved.";

/// What a transcript rebuilds: the conversation that continues it and the
/// extra system instructions it recorded.
pub(crate) struct Loaded {
    pub conversation: Conversation,
    pub system_additions: Vec<String>,
}

/// A new conversation that writes everything it holds to its transcript.
pub(crate) fn new_conversation(system_prompt: &str) -> Conversation {
    let mut conversation = Conversation::with_system(system_prompt);
    conversation.track_saves();
    conversation
}

/// Rebuilds the active conversation from the lines of a transcript, read in
/// order. A compaction line keeps only the lines it says it kept, so memory
/// holds the active window and no more.
#[derive(Default)]
pub(crate) struct Restore {
    system_time: Option<chrono::DateTime<chrono::Utc>>,
    mode: Option<ConversationEntry>,
    /// How many active entries come before the mode.
    mode_at: Option<usize>,
    active: Vec<ConversationEntry>,
    additions: Vec<String>,
}

/// How a transcript line changes the window of lines that make up the
/// active context.
enum Line {
    /// Undo the last lines of the window.
    Rewind(usize),
    /// A compaction. `kept` lines before it stay, behind the checkpoint.
    Checkpoint {
        kept: Option<usize>,
        summary: bool,
    },
    Plain,
}

impl Line {
    fn of(entry: &ConversationEntry) -> Self {
        if let Some(dropped) = entry.rewound() {
            Self::Rewind(dropped)
        } else if entry.is_summary() || entry.is_native_checkpoint() {
            Self::Checkpoint {
                kept: entry.kept(),
                summary: entry.is_summary(),
            }
        } else {
            Self::Plain
        }
    }

    /// Apply the line, standing for `item` in the window. Returns what a
    /// rewind removed.
    fn apply<T>(self, window: &mut Vec<T>, item: T) -> Vec<T> {
        match self {
            Self::Rewind(dropped) => {
                let keep = window.len().saturating_sub(dropped);
                return window.split_off(keep);
            }
            Self::Checkpoint {
                kept: Some(kept), ..
            } => {
                let tail = window.split_off(window.len().saturating_sub(kept));
                window.clear();
                window.push(item);
                window.extend(tail);
            }
            // A summary saved by an older version sits before the entries it
            // kept, so it replaces what came before.
            Self::Checkpoint {
                kept: None,
                summary: true,
            } => {
                window.clear();
                window.push(item);
            }
            Self::Checkpoint {
                kept: None,
                summary: false,
            }
            | Self::Plain => window.push(item),
        }
        Vec::new()
    }
}

/// Which lines of a transcript a rewind undid, found without keeping the
/// lines. The numbers are positions in the transcript.
pub(crate) fn undone_lines(
    lines: impl Iterator<Item = Result<SessionEntry>>,
) -> Result<HashSet<usize>> {
    undone_by(
        lines
            .enumerate()
            .map(|(number, line)| line.map(|line| (number, line))),
    )
}

/// The entry of a transcript line that compactions and rewinds count.
fn counted(line: &SessionEntry) -> Option<ConversationEntry> {
    let skipped = match &line.entry_kind {
        SessionEntryKind::SystemPrompt => true,
        SessionEntryKind::Developer { tag: Some(tag) } => tag == SYSTEM_INSTRUCTIONS_TAG,
        _ => false,
    };
    if skipped {
        return None;
    }
    let entry = session_to_conv(line);
    (entry.persists() && !entry.is_interaction_mode()).then_some(entry)
}

/// Which of the lines, each with a name of its own, a rewind undid.
fn undone_by<K: Copy + Eq + std::hash::Hash>(
    lines: impl Iterator<Item = Result<(K, SessionEntry)>>,
) -> Result<HashSet<K>> {
    let mut window = Vec::new();
    let mut undone = HashSet::new();
    for line in lines {
        let (name, line) = line?;
        let Some(entry) = counted(&line) else {
            continue;
        };
        undone.extend(Line::of(&entry).apply(&mut window, name));
    }
    Ok(undone)
}

impl Restore {
    pub(crate) fn push(&mut self, line: &SessionEntry) {
        match &line.entry_kind {
            SessionEntryKind::SystemPrompt => {
                self.system_time
                    .get_or_insert_with(|| session_to_conv(line).timestamp);
                // Sessions saved by older versions kept them here.
                if let Some(old) = metadata(line, SYSTEM_INSTRUCTIONS_TAG) {
                    self.additions = old;
                }
            }
            SessionEntryKind::Developer { tag: Some(tag) } if tag == SYSTEM_INSTRUCTIONS_TAG => {
                self.additions.push(line.content.clone());
            }
            _ => self.push_entry(session_to_conv(line)),
        }
    }

    fn push_entry(&mut self, entry: ConversationEntry) {
        // Older versions saved what is rebuilt each turn; it is not counted
        // by compactions and rewinds, so it is left out.
        if !entry.persists() {
            return;
        }
        if entry.is_interaction_mode() {
            // The mode stays where it first appeared.
            self.mode_at.get_or_insert(self.active.len());
            self.mode = Some(entry);
            return;
        }
        let line = Line::of(&entry);
        let compacts = matches!(line, Line::Checkpoint { kept: Some(_), .. })
            || matches!(line, Line::Checkpoint { summary: true, .. });
        let before = self.active.len();
        let kept = match line {
            Line::Checkpoint {
                kept: Some(kept), ..
            } => kept.min(before),
            _ => 0,
        };
        line.apply(&mut self.active, entry);
        if compacts {
            // A compaction moves a mode from before the kept lines ahead of
            // the summary; one among them stays with them, behind it.
            self.mode_at = self.mode_at.map(|at| {
                if at > before - kept {
                    1 + at - (before - kept)
                } else {
                    0
                }
            });
        }
        self.mode_at = self.mode_at.map(|at| at.min(self.active.len()));
    }

    pub(crate) fn finish(mut self, system_prompt: &str) -> Loaded {
        let mut conversation = Conversation::new();
        let mut system = ConversationEntry::system(system_prompt);
        if let Some(time) = self.system_time {
            system.timestamp = time;
        }
        conversation.add(system);
        if let Some((mode, at)) = self.mode.zip(self.mode_at) {
            self.active.insert(at, mode);
        }
        for entry in self.active {
            conversation.add(entry);
        }
        // What is loaded is saved. Answers added below are not.
        conversation.track_saves();
        conversation.mark_saved();
        answer_open_tool_calls(&mut conversation, INTERRUPTED_TOOL);

        Loaded {
            conversation,
            system_additions: self.additions,
        }
    }
}

/// The whole transcript as markdown, including what compactions removed from
/// memory and leaving out what a rewind undid.
pub(crate) async fn export_transcript(store: &SessionStore, chat_key: &str) -> Result<String> {
    let undone = {
        let lines = store.read(chat_key)?;
        tokio::task::spawn_blocking(move || undone_lines(lines)).await??
    };
    let lines = store.read(chat_key)?;
    tokio::task::spawn_blocking(move || -> Result<String> {
        let mut output = String::new();
        for (number, line) in lines.enumerate() {
            let line = line?;
            if undone.contains(&number) {
                continue;
            }
            let entry = session_to_conv(&line);
            if entry.persists() && entry.kept().is_none() && entry.rewound().is_none() {
                export_entry(&mut output, &entry);
            }
        }
        Ok(output)
    })
    .await?
}

/// Entries a page of history holds, before it is extended to start at a user
/// entry.
const PAGE_ENTRIES: usize = 40;

/// Where history stops: lines before it are older than what a page holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Before(pub u64);

impl Before {
    /// Before the whole transcript, so the newest page.
    pub(crate) const END: Self = Self(u64::MAX);
}

/// A page of the transcript, oldest entry first.
pub(crate) struct HistoryPage {
    pub entries: Vec<ConversationEntry>,
    /// Where the next older page ends, or `None` if this one reached the
    /// start of the transcript.
    pub older: Option<Before>,
}

/// The name and instructions in a developer entry that invoked a skill.
pub(crate) fn skill_entry(content: &str) -> Option<(String, String)> {
    let rest = content.strip_prefix("<skill name=\"")?;
    let (name, rest) = rest.split_once("\">\n")?;
    let body = rest.strip_suffix("\n</skill>")?;
    Some((name.to_owned(), body.to_owned()))
}

/// The entry that carries the instructions of an invoked skill, which
/// [`skill_entry`] reads back.
pub(crate) fn skill_message(name: &str, body: &str) -> ConversationEntry {
    ConversationEntry::system_message(format!("<skill name=\"{name}\">\n{body}\n</skill>"))
}

/// The user's message for a skill invoked with `args`.
pub(crate) fn skill_prompt(name: &str, args: &str) -> String {
    match args.trim() {
        "" => format!("Run the /{name} skill."),
        args => args.to_owned(),
    }
}

/// What the user typed to get the message `prompt` with the skill `name`.
pub(crate) fn typed_skill(name: &str, prompt: &str) -> String {
    if prompt == skill_prompt(name, "") {
        format!("/{name}")
    } else {
        format!("/{name} {prompt}")
    }
}

fn is_skill(entry: &ConversationEntry) -> bool {
    matches!(&entry.kind, EntryKind::Developer { content, tag: None, .. } if skill_entry(content).is_some())
}

/// The entry a transcript line shows, if it is one that counts.
fn shown(line: &SessionEntry) -> Option<ConversationEntry> {
    counted(line).filter(|entry| entry.rewound().is_none())
}

/// Which lines of a transcript a rewind undid, by where they start. They are
/// found going forward, as a resumed session keeps its window, since a
/// compaction puts its summary before the entries it kept. Found once per
/// size of the transcript.
#[derive(Default)]
pub(crate) struct Undone {
    found: Mutex<Option<(u64, Arc<HashSet<u64>>)>>,
}

impl Undone {
    pub(crate) fn get(&self, store: &SessionStore, chat_key: &str) -> Result<Arc<HashSet<u64>>> {
        let size = store.size(chat_key)?;
        let mut found = self
            .found
            .lock()
            .map_err(|_| anyhow::anyhow!("undone lines lock poisoned"))?;
        if let Some((known, undone)) = found.as_ref()
            && *known == size
        {
            return Ok(undone.clone());
        }
        let undone = Arc::new(undone_by(store.read_positions(chat_key)?)?);
        *found = Some((size, undone.clone()));

        Ok(undone)
    }
}

/// Entries of a span read for a gap row before it is cut at a prompt.
const SPAN_SCAN: usize = 120;

/// The start of the transcript between `start` and `end`, which a gap row
/// stands for: about a page, ending before a user entry, and where the rest
/// begins.
pub(crate) fn read_span(
    store: &SessionStore,
    chat_key: &str,
    start: Before,
    end: Before,
    undone: &HashSet<u64>,
) -> Result<(Vec<ConversationEntry>, Option<Before>)> {
    // The oldest entries found come last, so those are the ones kept.
    let mut found = std::collections::VecDeque::new();
    let mut newer = None;
    for line in store.read_back(chat_key, end.0)? {
        let (at, line) = line?;
        if at < start.0 {
            break;
        }
        if undone.contains(&at) {
            continue;
        }
        let Some(entry) = shown(&line) else {
            continue;
        };
        found.push_back((at, entry));
        if found.len() > SPAN_SCAN
            && let Some((dropped, _)) = found.pop_front()
        {
            newer = Some(dropped);
        }
    }
    let found: Vec<_> = found.into_iter().rev().collect();
    let boundary = found
        .iter()
        .enumerate()
        .skip(PAGE_ENTRIES)
        .find(|(_, (_, entry))| entry.is_user())
        .map(|(index, _)| index);
    // A skill block before a prompt goes with it.
    let boundary = boundary.map(|index| {
        if index > 0 && is_skill(&found[index - 1].1) {
            index - 1
        } else {
            index
        }
    });
    let (kept, rest) = match boundary {
        Some(index) => (index, Some(Before(found[index].0))),
        None => (found.len(), newer.map(Before)),
    };

    Ok((
        found
            .into_iter()
            .take(kept)
            .map(|(_, entry)| entry)
            .collect(),
        rest,
    ))
}

/// Read the page of the transcript that ends at `before`, reading the file
/// backward and leaving out what rewinds undid.
pub(crate) fn read_page(
    store: &SessionStore,
    chat_key: &str,
    before: Before,
    undone: &HashSet<u64>,
) -> Result<HistoryPage> {
    let mut entries = Vec::new();
    let mut oldest = None;
    let mut boundary = None;
    for line in store.read_back(chat_key, before.0)? {
        let (start, line) = line?;
        if undone.contains(&start) {
            continue;
        }
        let Some(entry) = shown(&line) else {
            continue;
        };
        if let Some(prompt) = boundary {
            // A skill block sits just before the prompt it ran with and is
            // shown with it.
            if is_skill(&entry) {
                entries.push(entry);
                oldest = Some(Before(start));
            } else {
                oldest = Some(Before(prompt));
            }
            boundary = None;
            break;
        }
        let user = entry.is_user();
        entries.push(entry);
        if entries.len() >= PAGE_ENTRIES && user {
            boundary = Some(start);
        }
    }
    // The page ran to the start of what there is, right after a prompt.
    if let Some(prompt) = boundary {
        oldest = Some(Before(prompt));
    }
    entries.reverse();

    Ok(HistoryPage {
        entries,
        older: oldest,
    })
}

/// How many entries of each kind `conversation` holds.
pub(crate) fn entry_counts(conversation: &Conversation) -> [(&'static str, usize); 5] {
    let count = |is: fn(&ConversationEntry) -> bool| {
        conversation
            .entries()
            .iter()
            .filter(|entry| is(entry))
            .count()
    };
    [
        ("system", count(ConversationEntry::is_system)),
        ("user", count(ConversationEntry::is_user)),
        ("assistant", count(ConversationEntry::is_assistant)),
        ("tool", count(ConversationEntry::is_tool)),
        ("developer", count(ConversationEntry::is_developer)),
    ]
}

/// Read a transcript line by line into the conversation that continues it.
pub(crate) async fn load_session(
    store: &SessionStore,
    chat_key: &str,
    system_prompt: &str,
) -> Result<Loaded> {
    let lines = store.read(chat_key)?;
    let restore = tokio::task::spawn_blocking(move || -> Result<Restore> {
        let mut restore = Restore::default();
        for line in lines {
            restore.push(&line?);
        }
        Ok(restore)
    })
    .await??;

    Ok(restore.finish(system_prompt))
}

pub async fn load_conversation_from(
    store: &SessionStore,
    chat_key: &str,
    system_prompt: &str,
) -> Result<Conversation> {
    Ok(load_session(store, chat_key, system_prompt)
        .await?
        .conversation)
}

/// Keep an interrupted tool's output in history along with its display event.
pub(crate) fn record_tool(
    tool: CompletedToolCall,
    conversation: &mut Conversation,
) -> Vec<AgentEvent> {
    if tool.result.is_interrupt() {
        conversation.add(ConversationEntry::tool(&tool.call.id, tool.result.output()));
    }
    tool.finish(conversation)
}

/// Close calls from the last tool round without running them again.
pub(crate) fn answer_open_tool_calls(conversation: &mut Conversation, output: &str) {
    let entries = conversation.entries();
    let Some((last_call, calls)) =
        entries
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, entry)| match &entry.kind {
                EntryKind::Assistant {
                    tool_calls: Some(calls),
                    ..
                } if !calls.is_empty() => Some((index, calls)),
                _ => None,
            })
    else {
        return;
    };
    let answered: std::collections::HashSet<&str> = entries[last_call + 1..]
        .iter()
        .filter_map(|entry| match &entry.kind {
            EntryKind::Tool { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    let missing: Vec<_> = calls
        .iter()
        .filter(|call| !answered.contains(call.id.as_str()))
        .map(|call| ConversationEntry::tool(&call.id, output))
        .collect();
    for entry in missing {
        conversation.add(entry);
    }
}

/// Append what the conversation has not saved yet to its transcript. The
/// entries stay queued if the write fails. Returns where in the transcript
/// they start, or `None` if there was nothing to save.
pub(crate) async fn append_unsaved(
    store: &SessionStore,
    chat_key: &str,
    conversation: &mut Conversation,
) -> Result<Option<u64>> {
    append_unsaved_after(store, chat_key, conversation, None, Vec::new()).await
}

/// Like [`append_unsaved`], with lines of the session that are not part of
/// the conversation written first.
pub(crate) async fn append_unsaved_after(
    store: &SessionStore,
    chat_key: &str,
    conversation: &mut Conversation,
    writer: Option<Arc<SessionWriter>>,
    extra: Vec<ConversationEntry>,
) -> Result<Option<u64>> {
    let unsaved = conversation.take_unsaved();
    if unsaved.is_empty() && extra.is_empty() {
        return Ok(None);
    }
    let entries: Vec<SessionEntry> = extra
        .iter()
        .chain(&unsaved)
        .map(|entry| conv_to_session(entry, chat_key, 0))
        .collect();
    match store.append(chat_key, &entries, writer).await {
        Ok(start) => Ok(Some(start)),
        Err(error) => {
            conversation.restore_unsaved(unsaved);
            Err(error)
        }
    }
}

pub fn format_session_age(unix_ts: i64) -> String {
    format_session_age_at(unix_ts, chrono::Utc::now())
}

/// Format a session's age relative to `now`. Recent sessions use a relative
/// label (`just now`, `Nm ago`, `Nh ago`, `Nd ago` up to a week); older
/// sessions fall back to an absolute date (`Jun 17`, or `Jun 17 2025` when the
/// year differs).
fn format_session_age_at(unix_ts: i64, now: chrono::DateTime<chrono::Utc>) -> String {
    use chrono::{Datelike, TimeZone};

    let now_ts = now.timestamp();
    let secs = (now_ts - unix_ts).max(0);
    if secs < 60 {
        "just now".to_string()
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86400 {
        format!("{}h ago", secs / 3600)
    } else if secs < 7 * 86400 {
        format!("{}d ago", secs / 86400)
    } else {
        let dt = chrono::Local.timestamp_opt(unix_ts, 0).single();
        match dt {
            Some(dt) if dt.year() == now.with_timezone(&chrono::Local).year() => {
                dt.format("%b %-d").to_string()
            }
            Some(dt) => dt.format("%b %-d %Y").to_string(),
            None => format!("{}d ago", secs / 86400),
        }
    }
}

/// Running cost saved with a session, stored as a decimal string.
pub(crate) fn summary_cost(s: &SessionSummary) -> Option<Decimal> {
    s.total_cost.as_deref().and_then(|c| c.parse().ok())
}

pub(crate) fn summary_totals(summary: &SessionSummary) -> SessionUsage {
    summary.total_usage.clone().unwrap_or_else(|| SessionUsage {
        total_cost: summary_cost(summary).unwrap_or_default(),
        tokens_unknown: true,
        cost_unknown: summary_cost(summary).is_none(),
        ..Default::default()
    })
}

/// Last token usage saved with a session, stored as JSON.
pub(crate) fn summary_usage(s: &SessionSummary) -> Option<TokenUsage> {
    s.last_usage
        .as_deref()
        .and_then(|u| serde_json::from_str(u).ok())
}

/// Add one entry to a markdown export.
pub(crate) fn export_entry(output: &mut String, entry: &ConversationEntry) {
    match &entry.kind {
        EntryKind::SystemPrompt(s) => {
            output.push_str("## System Prompt\n\n");
            output.push_str(s);
            output.push_str("\n\n---\n\n");
        }
        EntryKind::User { content, .. } => {
            output.push_str("## User\n\n");
            output.push_str(content);
            output.push_str("\n\n");
        }
        EntryKind::Assistant { content, .. } => {
            output.push_str("## Assistant\n\n");
            output.push_str(content);
            output.push_str("\n\n");
        }
        EntryKind::Tool {
            call_id, output: o, ..
        } => {
            output.push_str(&format!("### Tool Result ({call_id})\n\n```\n{o}\n```\n\n"));
        }
        EntryKind::Developer { content, tag, .. } => {
            let tag_str = tag.as_deref().unwrap_or("developer");
            output.push_str(&format!("### {tag_str}\n\n{content}\n\n"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    #[tokio::test]
    async fn a_delegated_agent_is_saved_beside_its_parent_and_not_listed() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::open(dir.path()).unwrap();
        let mut parent = new_conversation("system");
        parent.add(ConversationEntry::user("delegate this"));
        append_unsaved(&store, "session_parent", &mut parent)
            .await
            .unwrap();
        let saver = ChildSaver::new(store.clone(), "session_parent");
        let id = uuid::Uuid::new_v4();
        let model: flashmind_types::Model = "ollama:example".parse().unwrap();
        let info = ChildInfo {
            id,
            name: None,
            task: "Inspect the code.\nThen report.",
            model: &model,
            working_dir: Some(Path::new("/path/to/work")),
        };
        saver.opened(&info).await.unwrap();
        let key = format!("agent_{}", id.as_simple());
        // While the agent runs, no other session can open it for writing.
        assert!(store.claim_writer(&key).is_err());
        saver
            .append(
                id,
                &[
                    ConversationEntry::user("Inspect the code."),
                    ConversationEntry::assistant("Done."),
                ],
            )
            .await
            .unwrap();

        let loaded = store.load(&key).await.unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[1].content, "Done.");
        let header = store.header(&key).await.unwrap().unwrap();
        saver
            .model_changed(id, &"ollama:other".parse().unwrap())
            .await
            .unwrap();
        assert_eq!(
            store.header(&key).await.unwrap().unwrap().model.as_deref(),
            Some("ollama:other")
        );
        assert_eq!(header.title.as_deref(), Some("Inspect the code."));
        assert_eq!(header.model.as_deref(), Some("ollama:example"));
        assert_eq!(header.working_dir.as_deref(), Some("/path/to/work"));
        let listed = store.list_sessions().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].chat_key, "session_parent");
        let file = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|f| std::fs::read_to_string(f.unwrap().path()).unwrap())
            .find(|text| text.contains(&key) && text.contains("\"parent\":\"session_parent\""));
        assert!(file.is_some(), "the child header names its parent");
        saver.closed(id);
        assert!(
            store.claim_writer(&key).is_ok(),
            "the claim ends with the agent"
        );
    }

    #[tokio::test]
    async fn ephemeral_sessions_are_not_available_to_a_new_store() {
        let store = open_ephemeral_store().await.unwrap();
        let mut conversation = new_conversation("Instructions");
        conversation.add(ConversationEntry::user("Private prompt"));
        append_unsaved(&store, "example", &mut conversation)
            .await
            .unwrap();
        assert_eq!(store.list_sessions().await.unwrap().len(), 1);
        drop(store);

        let fresh = open_ephemeral_store().await.unwrap();
        assert!(fresh.list_sessions().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn resuming_accounts_for_unfinished_tool_calls_once() {
        let store = open_ephemeral_store().await.unwrap();
        let key = "example";
        let mut conversation = new_conversation("Example instructions.");
        conversation.add(ConversationEntry::user("Use both tools."));
        let calls = ["pending", "completed"].map(|id| flashmind_types::ToolCall {
            id: id.into(),
            name: "example".into(),
            arguments: serde_json::json!({}),
        });
        conversation.add(ConversationEntry::assistant_with_tool_calls(
            "Checking.",
            calls.into(),
            None,
        ));
        conversation.add(ConversationEntry::tool("completed", "Saved result."));
        append_unsaved(&store, key, &mut conversation)
            .await
            .unwrap();

        let mut restored = load_conversation_from(&store, key, "Example instructions.")
            .await
            .unwrap();
        assert_eq!(restored.entries()[3].content(), "Saved result.");
        assert_eq!(
            restored.entries()[4].content(),
            "The previous session ended before this tool result was saved."
        );
        append_unsaved(&store, key, &mut restored).await.unwrap();
        let replayed = load_conversation_from(&store, key, "Example instructions.")
            .await
            .unwrap();
        assert_eq!(replayed.entries().len(), restored.entries().len());
        assert_eq!(
            replayed
                .entries()
                .iter()
                .filter(|entry| entry.is_tool())
                .count(),
            2
        );
    }

    /// A checkpoint made before a new message is saved after it, and says how
    /// many lines before it are still to be read.
    #[tokio::test]
    async fn a_native_checkpoint_reloads_with_the_message_that_came_before_it() {
        use async_trait::async_trait;
        use flashmind_core::{Agent, AgentRun, CancellationToken, RunBoundary};
        use flashmind_types::{
            AgentInput, CompletionRequest, CompletionStream, FinishReason, LlmProvider,
            NativeCompaction, NativeReasoningFormat, Provider, ReasoningDetails, StreamEvent,
            TokenUsage,
        };
        use futures_util::stream;

        struct Native;
        #[async_trait]
        impl LlmProvider for Native {
            fn name(&self) -> &str {
                "native"
            }
            fn provider(&self) -> Provider {
                Provider::OpenAi
            }
            async fn context_window(&self, _: &Model) -> Option<u32> {
                Some(100_000)
            }
            fn complete(&self, _: CompletionRequest) -> CompletionStream {
                Box::pin(stream::iter([
                    Ok(StreamEvent::ContentDelta("answer".into())),
                    Ok(StreamEvent::Usage(TokenUsage {
                        prompt_tokens: 80_000,
                        ..TokenUsage::default()
                    })),
                    Ok(StreamEvent::Finished(FinishReason::Stop)),
                ]))
            }
            async fn compact(
                &self,
                _: CompletionRequest,
                _: &str,
            ) -> Result<Option<NativeCompaction>> {
                let block = serde_json::json!({"type":"compaction","encrypted_content":"opaque"});
                Ok(Some(NativeCompaction {
                    context: ReasoningDetails::native(
                        NativeReasoningFormat::Responses,
                        vec![block],
                    ),
                    summary: "native checkpoint".into(),
                    usage: TokenUsage::default(),
                }))
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let store = open_session_directory(directory.path().join("sessions"))
            .await
            .unwrap();
        let mut agent = Agent::builder(Arc::new(Native)).build().await;
        agent.llm_mut().model = "openai:example-model".parse().unwrap();
        let mut conversation = new_conversation("instructions");
        let cancel = CancellationToken::new();
        let paste = "word ".repeat(10_000);
        let mut run = AgentRun::new(&mut conversation, AgentInput::user("old task"), None);
        let mut again = true;
        loop {
            let mut step = run.advance(&mut agent, &mut conversation, &cancel);
            while step.next().await.is_some() {}
            let boundary = step.take_result().unwrap().unwrap();
            drop(step);
            // Before the request, the message is saved ahead of the checkpoint.
            append_unsaved(&store, "example", &mut conversation)
                .await
                .unwrap();
            if matches!(boundary, RunBoundary::Done(_)) {
                if !std::mem::take(&mut again) {
                    break;
                }
                run = AgentRun::new(&mut conversation, AgentInput::user(&paste), None);
            }
        }

        let model = &agent.llm().model;
        let live = conversation.to_messages_for_model(model);
        let restored = load_conversation_from(&store, "example", "instructions")
            .await
            .unwrap()
            .to_messages_for_model(model);
        for messages in [&live, &restored] {
            let contents: Vec<_> = messages.iter().map(|m| m.content.as_str()).collect();
            assert_eq!(contents, ["instructions", "", &paste, "answer"]);
            assert!(!messages[1].reasoning_details.is_empty());
        }
    }

    #[tokio::test]
    async fn native_compaction_checkpoints_survive_database_reload_and_the_transcript_keeps_history()
     {
        use async_trait::async_trait;
        use flashmind_types::{
            CompletionRequest, CompletionStream, LlmProvider, NativeCompaction,
            NativeReasoningFormat, Provider, ReasoningDetails, TokenUsage,
        };
        struct NativeProvider(NativeReasoningFormat);
        #[async_trait]
        impl LlmProvider for NativeProvider {
            fn name(&self) -> &str {
                "native"
            }
            fn provider(&self) -> Provider {
                Provider::OpenAi
            }
            fn complete(&self, _: CompletionRequest) -> CompletionStream {
                panic!("native compaction must not use local summarization")
            }
            async fn compact(
                &self,
                _: CompletionRequest,
                _: &str,
            ) -> Result<Option<NativeCompaction>> {
                let block = match self.0 {
                    NativeReasoningFormat::Responses => {
                        serde_json::json!({"type":"compaction","encrypted_content":"opaque","extra":"keep"})
                    }
                    NativeReasoningFormat::Anthropic => {
                        serde_json::json!({"type":"compaction","content":"summary","signature":"signed-summary"})
                    }
                    NativeReasoningFormat::Mistral => unreachable!(),
                };
                Ok(Some(NativeCompaction {
                    context: ReasoningDetails::native(self.0, vec![block]),
                    summary: "native checkpoint".into(),
                    usage: TokenUsage::default(),
                }))
            }
        }
        for (format, model) in [
            (NativeReasoningFormat::Responses, "openai:example-model"),
            (NativeReasoningFormat::Anthropic, "anthropic:example-model"),
        ] {
            let model = model.parse().unwrap();
            let directory = tempfile::tempdir().unwrap();
            let database = directory.path().join("sessions");
            let store = open_session_directory(database.clone()).await.unwrap();
            let mut conversation = new_conversation("original instructions");
            conversation.add(ConversationEntry::user("original task"));
            conversation.add(ConversationEntry::assistant("original answer"));
            conversation
                .compact_with_llm_keeping_tokens(&NativeProvider(format), &model, 0)
                .await
                .unwrap()
                .unwrap();
            let expected = conversation.to_messages_for_model(&model)[1]
                .reasoning_details
                .clone();
            append_unsaved(&store, "example", &mut conversation)
                .await
                .unwrap();
            drop(store);
            let store = open_session_directory(database).await.unwrap();
            let restored = load_conversation_from(&store, "example", "original instructions")
                .await
                .unwrap();
            let messages = restored.to_messages_for_model(&model);
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[1].reasoning_details, expected);
            let other =
                restored.to_messages_for_model(&"openrouter:example/other-model".parse().unwrap());
            assert_eq!(other.len(), 2);
            assert!(other[1].content.starts_with("native checkpoint"));
            assert!(other[1].content.contains("original task"));
            let transcript: Vec<_> = store
                .load("example")
                .await
                .unwrap()
                .into_iter()
                .map(|entry| entry.content)
                .collect();
            assert_eq!(
                &transcript[..3],
                ["original instructions", "original task", "original answer"]
            );
            assert!(transcript[3].starts_with("native checkpoint"));
            let shown = crate::interactive::conversation_display_events(restored.entries());
            let status = shown.into_iter().find_map(|event| match event {
                flashmind_tui::widgets::repl::HistoryEvent::Agent(
                    flashmind_types::AgentEvent::Status(text),
                ) => Some(text),
                _ => None,
            });
            assert_eq!(status.as_deref(), Some("native checkpoint"));
        }
    }

    #[tokio::test]
    async fn llm_summary_compaction_reloads_the_active_window_and_the_transcript_keeps_history() {
        use async_trait::async_trait;
        use flashmind_types::{
            CompletionRequest, CompletionStream, FinishReason, LlmProvider, Provider, StreamEvent,
        };
        struct SummaryProvider;
        #[async_trait]
        impl LlmProvider for SummaryProvider {
            fn name(&self) -> &str {
                "summary"
            }
            fn provider(&self) -> Provider {
                Provider::OpenRouter
            }
            fn complete(&self, _: CompletionRequest) -> CompletionStream {
                Box::pin(futures_util::stream::iter([
                    Ok(StreamEvent::ContentDelta("brief summary".into())),
                    Ok(StreamEvent::Finished(FinishReason::Stop)),
                ]))
            }
        }
        let model = "openrouter:example/model".parse().unwrap();
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sessions");
        let store = open_session_directory(database.clone()).await.unwrap();
        let mut conversation = new_conversation("original instructions");
        conversation.add(ConversationEntry::user("first task"));
        conversation.add(ConversationEntry::assistant("first answer"));
        conversation.add(ConversationEntry::user("second task"));
        conversation.add(ConversationEntry::assistant("second answer"));
        conversation
            .compact_with_llm_keeping(&SummaryProvider, &model, 1)
            .await
            .unwrap()
            .unwrap();
        append_unsaved(&store, "example", &mut conversation)
            .await
            .unwrap();
        drop(store);

        let store = open_session_directory(database).await.unwrap();
        let restored = load_conversation_from(&store, "example", "original instructions")
            .await
            .unwrap();
        let visible: Vec<_> = restored
            .entries()
            .iter()
            .filter(|entry| entry.is_user() || entry.is_assistant())
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(visible, ["second task", "second answer"]);
        let transcript: Vec<_> = store
            .load("example")
            .await
            .unwrap()
            .into_iter()
            .filter(|entry| {
                matches!(
                    entry.entry_kind,
                    SessionEntryKind::User | SessionEntryKind::Assistant
                )
            })
            .map(|entry| entry.content)
            .collect();
        assert_eq!(
            transcript,
            ["first task", "first answer", "second task", "second answer"]
        );
        let wire: Vec<_> = restored
            .to_messages_for_model(&model)
            .into_iter()
            .map(|message| message.content)
            .collect();
        assert_eq!(
            wire,
            [
                "original instructions",
                "brief summary\n\n## User Messages\nWhat the user wrote in the summarized part, \
                 verbatim, oldest first:\n\n<user_message>\nfirst task\n</user_message>",
                "second task",
                "second answer",
            ]
        );
    }

    #[tokio::test]
    async fn reasoning_state_survives_saving_and_reopening_a_session() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sessions");
        let store = open_session_directory(database.clone()).await.unwrap();
        let model = "openrouter:example/model".parse().unwrap();
        let details = serde_json::json!([
            {"type":"reasoning.text","text":"Check facts","signature":"signature","index":0},
            {"type":"reasoning.encrypted","data":"opaque","index":1,"extra":{"keep":true}}
        ]);
        let mut original =
            ConversationEntry::assistant_with_reasoning("answer", Some("Check facts".into()))
                .with_reasoning_details(serde_json::from_value(details.clone()).unwrap(), model);
        if let EntryKind::Assistant {
            reasoning_prefix, ..
        } = &mut original.kind
        {
            *reasoning_prefix = Some("example-fingerprint".into());
        }
        let mut conversation = new_conversation("Example instructions.");
        conversation.add(ConversationEntry::user("Example question."));
        conversation.add(original.clone());
        append_unsaved(&store, "example", &mut conversation)
            .await
            .unwrap();
        drop(store);
        let store = open_session_directory(database).await.unwrap();
        let restored = load_conversation_from(&store, "example", "Example instructions.")
            .await
            .unwrap();
        let entry = restored
            .entries()
            .iter()
            .find(|entry| entry.is_assistant())
            .unwrap();
        assert_eq!(
            serde_json::to_value(&entry.kind).unwrap(),
            serde_json::to_value(&original.kind).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&entry.to_message().reasoning_details).unwrap(),
            details
        );
    }

    #[test]
    fn old_plaintext_reasoning_sessions_still_load() {
        let original =
            ConversationEntry::assistant_with_reasoning("answer", Some("thinking".into()));
        let mut stored = conv_to_session(&original, "example", 0);
        stored.metadata = Some(serde_json::json!({"reasoning":"thinking"}));
        let restored = session_to_conv(&stored).to_message();
        assert_eq!(restored.reasoning.as_deref(), Some("thinking"));
        assert!(restored.reasoning_details.is_empty());
    }

    #[tokio::test]
    async fn selected_mode_survives_saving_and_reopening_a_session() {
        use flashmind_types::InteractionMode;
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sessions");
        let store = open_session_directory(database.clone()).await.unwrap();
        let mut conversation = new_conversation("Example instructions.");
        conversation.set_interaction_mode(InteractionMode::Read);
        conversation.add(ConversationEntry::user("Example question."));
        append_unsaved(&store, "example", &mut conversation)
            .await
            .unwrap();
        drop(store);
        let store = open_session_directory(database).await.unwrap();
        let restored = load_conversation_from(&store, "example", "Example instructions.")
            .await
            .unwrap();
        assert_eq!(restored.interaction_mode(), InteractionMode::Read);
    }

    #[tokio::test]
    async fn tool_images_survive_saving_and_reopening_a_session() {
        use flashmind_types::{ContentPart, ToolCall};

        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sessions");
        let store = open_session_directory(database.clone()).await.unwrap();
        let mut conversation = new_conversation("Example instructions.");
        conversation.add(ConversationEntry::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call".into(),
                name: "image_read".into(),
                arguments: serde_json::json!({}),
            }],
            None,
        ));
        conversation.add(ConversationEntry::tool_with_parts(
            "call",
            "Image loaded",
            vec![ContentPart::Image {
                media_type: "image/png".into(),
                data: "aW1hZ2U=".into(),
            }],
        ));
        append_unsaved(&store, "example", &mut conversation)
            .await
            .unwrap();
        drop(store);
        let store = open_session_directory(database).await.unwrap();
        let restored = load_conversation_from(&store, "example", "Example instructions.")
            .await
            .unwrap();
        let messages = restored.to_messages();
        assert!(messages.iter().any(|message| matches!(message.parts.as_deref(), Some([ContentPart::Image { media_type, data }]) if media_type == "image/png" && data == "aW1hZ2U=")));
    }

    #[test]
    fn old_tool_entries_load_without_parts() {
        let mut stored = conv_to_session(&ConversationEntry::tool("call", "output"), "example", 0);
        stored.metadata = None;
        let entry = session_to_conv(&stored);
        assert!(matches!(entry.kind, EntryKind::Tool { parts, .. } if parts.is_empty()));
    }

    #[test]
    fn age_relative_branches() {
        let now = Utc.timestamp_opt(1_700_000_000, 0).single().unwrap();
        let now_ts = now.timestamp();
        assert_eq!(format_session_age_at(now_ts - 10, now), "just now");
        assert_eq!(format_session_age_at(now_ts - 120, now), "2m ago");
        assert_eq!(format_session_age_at(now_ts - 7200, now), "2h ago");
        assert_eq!(format_session_age_at(now_ts - 2 * 86400, now), "2d ago");
    }

    #[test]
    fn age_absolute_for_old_sessions() {
        let now = Utc.timestamp_opt(1_700_000_000, 0).single().unwrap();
        let now_ts = now.timestamp();
        // Older than a week -> absolute date (format depends on local tz, but
        // must not be a relative "ago" label).
        let s = format_session_age_at(now_ts - 30 * 86400, now);
        assert!(!s.ends_with("ago"), "expected absolute date, got {s}");
        assert!(!s.is_empty());
    }
    #[tokio::test]
    async fn pinned_directory_survives_reopening_the_session_store() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sessions");
        let worktree = directory.path().join(".worktrees/task");
        tokio::fs::create_dir_all(&worktree).await.unwrap();
        {
            let store = open_session_directory(database.clone()).await.unwrap();
            let mut conversation = Conversation::new();
            conversation.track_saves();
            conversation.add(ConversationEntry::user("Example task"));
            append_unsaved(&store, "example-session", &mut conversation)
                .await
                .unwrap();
            store
                .save_meta(
                    "example-session",
                    Some("Example"),
                    Some("provider:model"),
                    directory.path().to_str(),
                )
                .await
                .unwrap();
            store
                .update_working_dir("example-session", &worktree)
                .await
                .unwrap();
        }
        let reopened = open_session_directory(database).await.unwrap();
        let sessions = reopened.list_sessions().await.unwrap();
        let summary = &sessions[0];
        assert_eq!(summary.working_dir.as_deref(), worktree.to_str());
        assert_eq!(summary.title.as_deref(), Some("Example"));
        let restored = load_conversation_from(&reopened, &summary.chat_key, "Example instructions")
            .await
            .unwrap();
        assert!(
            restored
                .entries()
                .iter()
                .any(|entry| entry.is_user() && entry.content() == "Example task")
        );
    }
    #[tokio::test]
    async fn every_save_appends_lines_and_a_reload_continues_them() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sessions");
        let store = open_session_directory(database.clone()).await.unwrap();
        let mut conversation = new_conversation("Example instructions.");
        let mut sizes = Vec::new();
        for turn in 0..3 {
            conversation.add(ConversationEntry::user(format!("question {turn}")));
            conversation.add(ConversationEntry::assistant(format!("answer {turn}")));
            append_unsaved(&store, "example", &mut conversation)
                .await
                .unwrap();
            let files: Vec<_> = std::fs::read_dir(&database)
                .unwrap()
                .map(|file| file.unwrap().path())
                .filter(|path| path.extension().is_some_and(|e| e == "jsonl"))
                .collect();
            assert_eq!(files.len(), 1);
            sizes.push(std::fs::read(&files[0]).unwrap());
        }
        for pair in sizes.windows(2) {
            assert!(pair[1].starts_with(&pair[0]));
        }
        // A save with nothing new writes nothing.
        append_unsaved(&store, "example", &mut conversation)
            .await
            .unwrap();

        let mut restored = load_conversation_from(&store, "example", "Example instructions.")
            .await
            .unwrap();
        assert_eq!(restored.entries().len(), conversation.entries().len());
        assert!(restored.take_unsaved().is_empty());
        restored.add(ConversationEntry::user("question 3"));
        append_unsaved(&store, "example", &mut restored)
            .await
            .unwrap();
        let lines = store.load("example").await.unwrap();
        assert_eq!(lines.len(), conversation.entries().len() + 1);
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.content == "question 3")
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn rewinds_and_checkpoints_shape_the_loaded_window() {
        let store = open_ephemeral_store().await.unwrap();
        let line = |kind, content: &str, metadata| SessionEntry {
            id: 0,
            chat_key: "example".into(),
            entry_kind: kind,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
            metadata,
            turn_index: 0,
            created_at: 100,
        };
        let developer = |tag: &str| SessionEntryKind::Developer {
            tag: Some(tag.into()),
        };
        let lines = vec![
            line(SessionEntryKind::SystemPrompt, "saved system", None),
            line(SessionEntryKind::User, "one", None),
            line(SessionEntryKind::Assistant, "answer one", None),
            line(SessionEntryKind::User, "two", None),
            line(SessionEntryKind::Assistant, "answer two", None),
            line(SessionEntryKind::User, "three", None),
            // Undo "three".
            line(
                developer("rewind"),
                "",
                Some(serde_json::json!({"dropped": 1})),
            ),
            line(developer("acp_system_instructions"), "extra rules", None),
            // Keep the last two lines before the summary.
            line(
                developer("summary"),
                "summary of one",
                Some(serde_json::json!({"kept": 2})),
            ),
            line(SessionEntryKind::User, "four", None),
        ];
        store.append("example", &lines, None).await.unwrap();

        let loaded = load_session(&store, "example", "fresh instructions")
            .await
            .unwrap();
        let text: Vec<_> = loaded
            .conversation
            .entries()
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(
            text,
            [
                "fresh instructions",
                "summary of one",
                "two",
                "answer two",
                "four"
            ]
        );
        assert_eq!(loaded.system_additions, ["extra rules"]);
    }
    #[tokio::test]
    async fn lines_that_are_no_longer_saved_do_not_count_toward_a_rewind() {
        let store = open_ephemeral_store().await.unwrap();
        let line = |kind, content: &str, metadata| SessionEntry {
            id: 0,
            chat_key: "example".into(),
            entry_kind: kind,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
            metadata,
            turn_index: 0,
            created_at: 100,
        };
        let developer = |tag: &str| SessionEntryKind::Developer {
            tag: Some(tag.into()),
        };
        let lines = vec![
            line(SessionEntryKind::User, "one", None),
            line(developer("reminder"), "old reminder", None),
            line(SessionEntryKind::Assistant, "answer one", None),
            line(developer("memory"), "old memory", None),
            line(SessionEntryKind::User, "two", None),
            line(
                developer("rewind"),
                "",
                Some(serde_json::json!({"dropped": 1})),
            ),
        ];
        store.append("example", &lines, None).await.unwrap();
        let loaded = load_session(&store, "example", "sys").await.unwrap();
        let text: Vec<_> = loaded
            .conversation
            .entries()
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(text, ["sys", "one", "answer one"]);
    }
    fn page_before(store: &SessionStore, before: Before) -> HistoryPage {
        let undone = Undone::default().get(store, "example").unwrap();
        read_page(store, "example", before, &undone).unwrap()
    }

    fn transcript_line(
        kind: SessionEntryKind,
        content: &str,
        metadata: Option<serde_json::Value>,
    ) -> SessionEntry {
        SessionEntry {
            id: 0,
            chat_key: "example".into(),
            entry_kind: kind,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
            metadata,
            turn_index: 0,
            created_at: 100,
        }
    }

    #[tokio::test]
    async fn the_mode_keeps_its_place_until_a_compaction_moves_it() {
        let store = open_ephemeral_store().await.unwrap();
        let mode = |instruction: &str| {
            transcript_line(
                SessionEntryKind::Developer {
                    tag: Some("interaction_mode".into()),
                },
                instruction,
                Some(serde_json::json!("read")),
            )
        };
        let text = |loaded: &Loaded| -> Vec<String> {
            loaded
                .conversation
                .entries()
                .iter()
                .map(|entry| entry.content().to_owned())
                .collect()
        };
        let mut lines = vec![
            transcript_line(SessionEntryKind::User, "one", None),
            transcript_line(SessionEntryKind::Assistant, "answer one", None),
            mode("first mode"),
            transcript_line(SessionEntryKind::User, "two", None),
            mode("second mode"),
        ];
        store.append("example", &lines, None).await.unwrap();
        let loaded = load_session(&store, "example", "sys").await.unwrap();
        assert_eq!(
            text(&loaded),
            ["sys", "one", "answer one", "second mode", "two"]
        );

        lines = vec![transcript_line(
            SessionEntryKind::Developer {
                tag: Some("summary".into()),
            },
            "summary",
            Some(serde_json::json!({"kept": 1})),
        )];
        store.append("example", &lines, None).await.unwrap();
        let loaded = load_session(&store, "example", "sys").await.unwrap();
        assert_eq!(text(&loaded), ["sys", "second mode", "summary", "two"]);

        // A mode among the kept lines stays with them.
        let store = open_ephemeral_store().await.unwrap();
        let lines = vec![
            transcript_line(SessionEntryKind::User, "one", None),
            transcript_line(SessionEntryKind::Assistant, "answer one", None),
            transcript_line(SessionEntryKind::User, "two", None),
            mode("mode"),
            transcript_line(SessionEntryKind::Assistant, "answer two", None),
            transcript_line(
                SessionEntryKind::Developer {
                    tag: Some("summary".into()),
                },
                "summary",
                Some(serde_json::json!({"kept": 2})),
            ),
        ];
        store.append("example", &lines, None).await.unwrap();
        let loaded = load_session(&store, "example", "sys").await.unwrap();
        assert_eq!(
            text(&loaded),
            ["sys", "summary", "two", "mode", "answer two"]
        );
    }

    #[tokio::test]
    async fn undone_lines_are_found_without_keeping_the_transcript() {
        let developer = |tag: &str| SessionEntryKind::Developer {
            tag: Some(tag.into()),
        };
        let lines = vec![
            transcript_line(SessionEntryKind::User, "one", None),
            transcript_line(SessionEntryKind::Assistant, "answer one", None),
            transcript_line(SessionEntryKind::User, "two", None),
            transcript_line(
                developer("rewind"),
                "",
                Some(serde_json::json!({"dropped": 1})),
            ),
            transcript_line(SessionEntryKind::User, "three", None),
            // A clear: everything in the window.
            transcript_line(
                developer("rewind"),
                "",
                Some(serde_json::json!({"dropped": 3})),
            ),
            transcript_line(SessionEntryKind::User, "four", None),
        ];
        let undone = undone_lines(lines.into_iter().map(Ok)).unwrap();
        let mut undone: Vec<_> = undone.into_iter().collect();
        undone.sort();
        assert_eq!(undone, [0, 1, 2, 4]);
    }
    #[tokio::test]
    async fn exports_include_history_a_compaction_removed_from_memory() {
        let store = open_ephemeral_store().await.unwrap();
        let mut conversation = new_conversation("sys");
        conversation.add(ConversationEntry::user("first question"));
        conversation.add(ConversationEntry::assistant("first answer"));
        conversation.add(ConversationEntry::user("second question"));
        conversation.add(ConversationEntry::assistant("second answer"));
        let queued = conversation.take_unsaved();
        let mut lines: Vec<_> = queued
            .iter()
            .map(|entry| conv_to_session(entry, "example", 0))
            .collect();
        lines.push(transcript_line(
            SessionEntryKind::Developer {
                tag: Some("summary".into()),
            },
            "the summary",
            Some(serde_json::json!({"kept": 2})),
        ));
        store.append("example", &lines, None).await.unwrap();

        let exported = export_transcript(&store, "example").await.unwrap();
        assert!(exported.contains("first question"));
        assert!(exported.contains("second answer"));
    }
    #[tokio::test]
    async fn history_pages_leave_out_what_a_clear_or_undo_hid() {
        let store = open_ephemeral_store().await.unwrap();
        let rewind = |dropped: u64| {
            transcript_line(
                SessionEntryKind::Developer {
                    tag: Some("rewind".into()),
                },
                "",
                Some(serde_json::json!({ "dropped": dropped })),
            )
        };
        let lines = vec![
            transcript_line(SessionEntryKind::User, "before the clear", None),
            transcript_line(SessionEntryKind::Assistant, "old answer", None),
            rewind(2),
            transcript_line(SessionEntryKind::User, "kept", None),
            transcript_line(SessionEntryKind::Assistant, "kept answer", None),
            transcript_line(SessionEntryKind::User, "undone", None),
            rewind(1),
            transcript_line(SessionEntryKind::User, "last", None),
        ];
        store.append("example", &lines, None).await.unwrap();
        let page = page_before(&store, Before::END);
        let text: Vec<_> = page
            .entries
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(text, ["kept", "kept answer", "last"]);
        assert!(page.older.is_none());
    }

    #[tokio::test]
    async fn reading_pages_backward_finds_what_forward_loading_does_not_undo() {
        let store = open_ephemeral_store().await.unwrap();
        let mut lines = Vec::new();
        let mut live = Vec::new();
        for turn in 0..60 {
            lines.push(transcript_line(
                SessionEntryKind::User,
                &format!("q{turn}"),
                None,
            ));
            lines.push(transcript_line(
                SessionEntryKind::Assistant,
                &format!("a{turn}"),
                None,
            ));
            live.push(format!("q{turn}"));
            live.push(format!("a{turn}"));
            if turn % 7 == 3 {
                // Undo the turn just written.
                lines.push(transcript_line(
                    SessionEntryKind::Developer {
                        tag: Some("rewind".into()),
                    },
                    "",
                    Some(serde_json::json!({"dropped": 2})),
                ));
                live.truncate(live.len() - 2);
            }
        }
        store.append("example", &lines, None).await.unwrap();

        let forward = undone_lines(store.read("example").unwrap()).unwrap();
        let expected: Vec<String> = store
            .read("example")
            .unwrap()
            .map(Result::unwrap)
            .enumerate()
            .filter(|(number, line)| {
                !forward.contains(number)
                    && !matches!(&line.entry_kind, SessionEntryKind::Developer { .. })
            })
            .map(|(_, line)| line.content)
            .collect();
        assert_eq!(expected, live);

        let mut before = Before::END;
        let mut pages = Vec::new();
        loop {
            let page = page_before(&store, before);
            pages.push(
                page.entries
                    .iter()
                    .map(|e| e.content().to_owned())
                    .collect::<Vec<_>>(),
            );
            match page.older {
                Some(older) => before = older,
                None => break,
            }
        }
        assert!(pages.len() > 1);
        assert!(
            pages[1..]
                .iter()
                .all(|page| page.first().is_some_and(|c| c.starts_with('q')))
        );
        let got: Vec<String> = pages.into_iter().rev().flatten().collect();
        assert_eq!(got, live);
    }
    #[tokio::test]
    async fn a_gap_is_read_forward_in_chunks_that_match_the_visible_transcript() {
        let store = open_ephemeral_store().await.unwrap();
        let mut lines = Vec::new();
        let mut live = Vec::new();
        for turn in 0..200 {
            lines.push(transcript_line(
                SessionEntryKind::User,
                &format!("q{turn}"),
                None,
            ));
            lines.push(transcript_line(
                SessionEntryKind::Assistant,
                &format!("a{turn}"),
                None,
            ));
            live.push(format!("q{turn}"));
            live.push(format!("a{turn}"));
            if turn % 9 == 4 {
                lines.push(transcript_line(
                    SessionEntryKind::Developer {
                        tag: Some("rewind".into()),
                    },
                    "",
                    Some(serde_json::json!({"dropped": 2})),
                ));
                live.truncate(live.len() - 2);
            }
        }
        store.append("example", &lines, None).await.unwrap();

        let mut start = Before(0);
        let mut got = Vec::new();
        let mut chunks = 0;
        loop {
            let (entries, rest) = read_span(
                &store,
                "example",
                start,
                Before::END,
                &Undone::default().get(&store, "example").unwrap(),
            )
            .unwrap();
            assert!(!entries.is_empty());
            got.extend(entries.iter().map(|entry| entry.content().to_owned()));
            chunks += 1;
            match rest {
                Some(rest) => {
                    assert!(rest.0 > start.0);
                    start = rest;
                }
                None => break,
            }
        }
        assert!(chunks > 1);
        assert_eq!(got, live);
    }
    #[tokio::test]
    async fn paging_back_is_exact_while_the_first_line_grows_every_turn() {
        let directory = tempfile::tempdir().unwrap();
        let store = open_session_directory(directory.path().join("sessions"))
            .await
            .unwrap();
        let mut starts = Vec::new();
        for turn in 0..60 {
            let lines = vec![
                transcript_line(SessionEntryKind::User, &format!("q{turn}"), None),
                transcript_line(SessionEntryKind::Assistant, &format!("a{turn}"), None),
            ];
            starts.push(store.append("example", &lines, None).await.unwrap());
            // The totals of a session change after every turn.
            store
                .update_title("example", &"title ".repeat(turn * 3 + 1))
                .await
                .unwrap();
        }
        let page = page_before(&store, Before(starts[50]));
        let text: Vec<_> = page
            .entries
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(text.last(), Some(&"a49"));
        let expected: Vec<String> = (0..50)
            .flat_map(|turn| [format!("q{turn}"), format!("a{turn}")])
            .collect();
        let mut all = Vec::new();
        let mut before = Before(starts[50]);
        loop {
            let page = page_before(&store, before);
            all.splice(
                0..0,
                page.entries.iter().map(|entry| entry.content().to_owned()),
            );
            match page.older {
                Some(older) => before = older,
                None => break,
            }
        }
        assert_eq!(all, expected);
    }
    #[tokio::test]
    async fn history_hides_what_a_rewind_after_a_compaction_undid_as_a_resume_does() {
        let store = open_ephemeral_store().await.unwrap();
        let developer = |tag: &str| SessionEntryKind::Developer {
            tag: Some(tag.into()),
        };
        let lines = vec![
            transcript_line(SessionEntryKind::User, "u1", None),
            transcript_line(SessionEntryKind::Assistant, "a1", None),
            transcript_line(SessionEntryKind::User, "u2", None),
            transcript_line(SessionEntryKind::Assistant, "a2", None),
            transcript_line(
                developer("summary"),
                "summary",
                Some(serde_json::json!({"kept": 2})),
            ),
            transcript_line(SessionEntryKind::User, "x", None),
            transcript_line(
                developer("rewind"),
                "",
                Some(serde_json::json!({"dropped": 3})),
            ),
        ];
        store.append("example", &lines, None).await.unwrap();

        let loaded = load_session(&store, "example", "sys").await.unwrap();
        let resumed: Vec<_> = loaded
            .conversation
            .entries()
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(resumed, ["sys", "summary"]);
        let page = page_before(&store, Before::END);
        let shown: Vec<_> = page
            .entries
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(shown, ["u1", "a1", "summary"]);
    }
    #[tokio::test]
    async fn pages_and_gaps_split_before_a_skill_block_not_between_it_and_its_prompt() {
        let store = open_ephemeral_store().await.unwrap();
        let mut lines = Vec::new();
        for turn in 0..120 {
            lines.push(transcript_line(
                SessionEntryKind::Developer { tag: None },
                &format!("<skill name=\"s{turn}\">\nbody {turn}\n</skill>"),
                None,
            ));
            lines.push(transcript_line(
                SessionEntryKind::User,
                &format!("q{turn}"),
                None,
            ));
            lines.push(transcript_line(
                SessionEntryKind::Assistant,
                &format!("a{turn}"),
                None,
            ));
        }
        store.append("example", &lines, None).await.unwrap();
        let undone = Undone::default().get(&store, "example").unwrap();

        let starts_with_skill = |entries: &[ConversationEntry]| {
            entries
                .first()
                .is_some_and(|entry| entry.content().starts_with("<skill"))
        };
        let mut before = Before::END;
        let mut shown = 0;
        let mut pages = 0;
        loop {
            let page = read_page(&store, "example", before, &undone).unwrap();
            if page.older.is_some() {
                assert!(starts_with_skill(&page.entries));
            }
            shown += page.entries.len();
            pages += 1;
            match page.older {
                Some(older) => before = older,
                None => break,
            }
        }
        assert!(pages > 1);
        assert_eq!(shown, 360);

        let mut start = Before(0);
        let mut spans = 0;
        loop {
            let (entries, rest) =
                read_span(&store, "example", start, Before::END, &undone).unwrap();
            spans += 1;
            match rest {
                Some(rest) => {
                    // The next chunk starts at a skill block.
                    let next = read_span(&store, "example", rest, Before::END, &undone).unwrap();
                    assert!(starts_with_skill(&next.0));
                    assert!(!entries.last().is_some_and(is_skill));
                    start = rest;
                }
                None => break,
            }
        }
        assert!(spans > 1);
    }
}
