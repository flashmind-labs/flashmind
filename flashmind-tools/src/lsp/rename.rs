//! Plans a symbol rename through the language server. Writes nothing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::protected::ProtectedPaths;

use super::client::{LspClient, file_uri};
use super::manager::{LspManager, is_dependency_source};
use super::protocol::Position;
use super::tool::{LINE_SLACK, READY_TIMEOUT, Target, locate_in_file};

/// A rename touching more files than this is refused.
const MAX_FILES: usize = 200;

/// The symbol to rename and its new name.
pub struct RenameRequest<'a> {
    /// File in which the symbol appears.
    pub file: &'a Path,
    /// The symbol as written there.
    pub symbol: &'a str,
    /// 1-based line of the occurrence. Without it, the first one.
    pub line: Option<usize>,
    pub new_name: &'a str,
}

/// Every change a rename makes, in path order.
#[derive(Debug)]
pub struct RenamePlan {
    pub files: Vec<PlannedFile>,
}

#[derive(Debug)]
pub struct PlannedFile {
    pub path: PathBuf,
    /// Text the plan was made from.
    pub before: String,
    pub after: String,
    pub changes: Vec<LineChange>,
}

/// One changed line, for showing the plan.
#[derive(Debug)]
pub struct LineChange {
    /// 1-based line in the old text.
    pub line: u32,
    pub before: String,
    pub after: String,
}

#[derive(Debug, Clone, Deserialize)]
struct EditRange {
    start: Position,
    end: Position,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ServerEdit {
    range: EditRange,
    new_text: String,
}

#[derive(Deserialize)]
struct VersionedDocument {
    uri: String,
    version: Option<i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentEdit {
    text_document: VersionedDocument,
    edits: Vec<ServerEdit>,
}

#[derive(Default)]
struct FileEdits {
    version: Option<i32>,
    edits: Vec<ServerEdit>,
}

impl LspManager {
    /// Ask the language server which text a rename changes.
    ///
    /// Fails, rather than returning part of a plan, if any target is outside
    /// the server's workspace, is dependency source, is write-protected or
    /// changes while planning.
    pub async fn plan_rename(
        &self,
        request: RenameRequest<'_>,
        cwd: Option<&Path>,
        protected: &ProtectedPaths,
        cancel: &CancellationToken,
    ) -> anyhow::Result<RenamePlan> {
        if protected.holds_secrets(request.file) {
            bail!("Cannot read protected file: {}", request.file.display());
        }
        let selection = self.select(Some(request.file), cwd).await?;
        let client = self.client(&selection).await?;
        if !client.wait_ready(Duration::ZERO, cancel).await
            && !client.wait_ready(READY_TIMEOUT, cancel).await
        {
            bail!("language server is still indexing. Retry in about 30s.");
        }
        let target = locate_in_file(request.file, request.symbol, request.line)?;
        // A rename must not move to another occurrence on its own.
        let found = target.position.line as usize + 1;
        if let Some(line) = request.line
            && found.abs_diff(line) > LINE_SLACK
        {
            bail!(
                "`{}` is not near line {line}. Its nearest occurrence is on line {found}.",
                request.symbol
            );
        }
        client.refresh_documents().await?;
        client.sync_document(&target.path).await?;

        // The server may hold old text for files it never opened, so sync
        // every file it names and ask again.
        let first = rename_edits(&client, &target, request.new_name, cancel).await?;
        let root = tokio::fs::canonicalize(client.root()).await?;
        let mut texts = BTreeMap::new();
        for path in first.keys() {
            check_target(path, &root, protected).await?;
            client.sync_document(path).await?;
            texts.insert(path.clone(), read(path).await?);
        }
        let second = rename_edits(&client, &target, request.new_name, cancel).await?;
        if !second.keys().eq(texts.keys()) {
            bail!("The files to rename changed while planning. Try again.");
        }

        let mut files = Vec::new();
        for ((path, file), (_, before)) in second.into_iter().zip(texts) {
            let stale_version = match file.version {
                Some(version) => client.document_version(&path).await != Some(version),
                None => false,
            };
            if stale_version || read(&path).await? != before {
                bail!("{} changed while planning. Try again.", path.display());
            }
            let (after, changes) = apply(&before, file.edits)
                .with_context(|| format!("invalid edits for {}", path.display()))?;
            files.push(PlannedFile {
                path,
                before,
                after,
                changes,
            });
        }
        client.touch();
        Ok(RenamePlan { files })
    }
}

async fn read(path: &Path) -> anyhow::Result<String> {
    tokio::fs::read_to_string(path)
        .await
        .with_context(|| format!("failed to read {}", path.display()))
}

async fn check_target(path: &Path, root: &Path, protected: &ProtectedPaths) -> anyhow::Result<()> {
    let real = tokio::fs::canonicalize(path)
        .await
        .with_context(|| format!("cannot resolve {}", path.display()))?;
    if !real.starts_with(root) || is_dependency_source(&real) {
        bail!(
            "Rename would change {}, which is outside the workspace.",
            path.display()
        );
    }
    if protected.is_write_protected(path) || protected.holds_secrets(path) {
        bail!("Rename would change the protected file {}.", path.display());
    }
    Ok(())
}

async fn rename_edits(
    client: &LspClient,
    target: &Target,
    new_name: &str,
    cancel: &CancellationToken,
) -> anyhow::Result<BTreeMap<PathBuf, FileEdits>> {
    let uri = file_uri(&target.path)?;
    let response = client
        .request(
            "textDocument/rename",
            json!({
                "textDocument": {"uri": uri.as_str()},
                "position": {"line": target.position.line, "character": target.position.character},
                "newName": new_name,
            }),
            cancel,
        )
        .await?;
    parse_workspace_edit(response)
}

fn parse_workspace_edit(response: Value) -> anyhow::Result<BTreeMap<PathBuf, FileEdits>> {
    let mut files: BTreeMap<PathBuf, FileEdits> = BTreeMap::new();
    let mut add = |uri: &str, version: Option<i32>, edits: Vec<ServerEdit>| {
        let path = Url::parse(uri)
            .ok()
            .and_then(|uri| uri.to_file_path().ok())
            .with_context(|| format!("Rename would change `{uri}`, which is not a file."))?;
        if !edits.is_empty() {
            let file = files.entry(path).or_default();
            file.version = file.version.or(version);
            file.edits.extend(edits);
        }
        anyhow::Ok(())
    };
    if let Some(changes) = response.get("documentChanges").and_then(Value::as_array) {
        for change in changes {
            if change.get("kind").is_some() {
                bail!("Rename needs to create, move or delete files, which is not supported.");
            }
            let change = DocumentEdit::deserialize(change).context("invalid rename response")?;
            let document = change.text_document;
            add(&document.uri, document.version, change.edits)?;
        }
    } else if let Some(changes) = response.get("changes") {
        let changes = BTreeMap::<String, Vec<ServerEdit>>::deserialize(changes)
            .context("invalid rename response")?;
        for (uri, edits) in changes {
            add(&uri, None, edits)?;
        }
    }
    if files.is_empty() {
        bail!("The language server found nothing to rename here.");
    }
    if files.len() > MAX_FILES {
        bail!(
            "Rename would change {} files, more than the limit of {MAX_FILES}.",
            files.len()
        );
    }
    Ok(files)
}

/// Byte offset of an LSP position, whose columns count UTF-16 units.
fn offset(lines: &[&str], position: Position) -> anyhow::Result<usize> {
    let index = position.line as usize;
    let start: usize = lines.iter().take(index).map(|line| line.len()).sum();
    let Some(line) = lines.get(index) else {
        if index == lines.len() && position.character == 0 {
            return Ok(start);
        }
        bail!("position is past the end of the file");
    };
    let line = line.trim_end_matches(['\r', '\n']);
    let mut units = 0;
    for (byte, character) in line.char_indices() {
        if units >= position.character {
            if units > position.character {
                bail!("position splits a character");
            }
            return Ok(start + byte);
        }
        units += character.len_utf16() as u32;
    }
    // Past the end of a line means its end.
    Ok(start + line.len())
}

/// The text with `edits` applied, and the lines they change.
fn apply(text: &str, mut edits: Vec<ServerEdit>) -> anyhow::Result<(String, Vec<LineChange>)> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    edits.sort_by_key(|edit| (edit.range.start.line, edit.range.start.character));
    let mut after = String::with_capacity(text.len());
    let mut copied = 0;
    // Per old line: its new text so far and how much of the old is in it.
    let mut changed: BTreeMap<u32, (String, usize, usize)> = BTreeMap::new();
    let mut changes = Vec::new();
    for edit in edits {
        let start = offset(&lines, edit.range.start)?;
        let end = offset(&lines, edit.range.end)?;
        if start < copied || end < start {
            bail!("edits overlap");
        }
        after.push_str(&text[copied..start]);
        after.push_str(&edit.new_text);
        copied = end;

        let line = edit.range.start.line;
        if edit.range.end.line != line || edit.new_text.contains('\n') {
            changes.push(LineChange {
                line: line + 1,
                before: text[start..end].to_owned(),
                after: edit.new_text,
            });
            continue;
        }
        let line_start = offset(&lines, Position { line, character: 0 })?;
        let (new, used, _) = changed
            .entry(line)
            .or_insert_with(|| (String::new(), line_start, line_start));
        new.push_str(&text[*used..start]);
        new.push_str(&edit.new_text);
        *used = end;
    }
    after.push_str(&text[copied..]);
    for (line, (mut new, used, line_start)) in changed {
        let old = &text[line_start..];
        let old = old.split(['\r', '\n']).next().unwrap_or_default();
        new.push_str(&text[used..line_start + old.len()]);
        changes.push(LineChange {
            line: line + 1,
            before: old.to_owned(),
            after: new,
        });
    }
    changes.sort_by_key(|change| change.line);
    Ok((after, changes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edit(line: u32, start: u32, end: u32, new_text: &str) -> ServerEdit {
        let position = |character| Position { line, character };
        ServerEdit {
            range: EditRange {
                start: position(start),
                end: position(end),
            },
            new_text: new_text.to_owned(),
        }
    }

    #[test]
    fn edits_use_utf16_columns_and_keep_crlf() {
        // `😀` is two UTF-16 units and four bytes.
        let text = "/* 😀 */ old(old);\r\nold\r\n";
        let edits = vec![
            edit(0, 13, 16, "new"),
            edit(0, 9, 12, "new"),
            edit(1, 0, 3, "new"),
        ];
        let (after, changes) = apply(text, edits).unwrap();
        assert_eq!(after, "/* 😀 */ new(new);\r\nnew\r\n");
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].after, "/* 😀 */ new(new);");
    }

    #[test]
    fn rejects_overlaps_and_file_operations() {
        let edits = vec![edit(0, 0, 3, "a"), edit(0, 2, 4, "b")];
        assert!(apply("abcdef", edits).is_err());
        let response = json!({"documentChanges": [
            {"kind": "rename", "oldUri": "file:///a", "newUri": "file:///b"}
        ]});
        assert!(parse_workspace_edit(response).is_err());
    }
}
