use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, RwLock};

use flashmind_types::ContentPart;
use flashmind_types::tool::ToolResult;
use rmcp::model::{CallToolResult, ContentBlock, ResourceContents};
use serde::{Deserialize, Serialize};

/// The largest file an MCP tool result hands the model.
pub const MAX_BLOB_BYTES: usize = 512 * 1024;

/// Tool definition received from an MCP server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolDef {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: serde_json::Value,
    /// What the server says about the tool; empty when it says nothing.
    #[serde(default, skip_serializing_if = "McpToolAnnotations::is_empty")]
    pub annotations: McpToolAnnotations,
}

/// The annotations an MCP server lists a tool with. Each is absent unless the
/// server sent it.
///
/// Absent is not false. The MCP spec reads a missing hint as its default,
/// which each field names: a tool that says nothing may write, destroy and
/// reach the outside world.
///
/// They are the server's own claims, not facts: decide from them only for a
/// server you trust.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolAnnotations {
    /// A name for the tool to show a person.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Whether the tool leaves its environment unchanged. Absent means it
    /// may change it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_only_hint: Option<bool>,
    /// Whether a change the tool makes can destroy something, rather than
    /// only add. Absent means it can. It means nothing for a tool that only
    /// reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructive_hint: Option<bool>,
    /// Whether calling the tool again with the same arguments changes nothing
    /// more. Absent means it may. It means nothing for a tool that only reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotent_hint: Option<bool>,
    /// Whether the tool reaches things outside its own server, such as the
    /// web. Absent means it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_world_hint: Option<bool>,
}

impl McpToolAnnotations {
    /// Whether the server said nothing about the tool.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Result of calling a tool on an MCP server.
pub struct McpToolCallResult {
    /// Content items returned by the tool (text, images, etc.).
    pub content: Vec<McpContent>,
    /// Whether the MCP server flagged this result as an error.
    pub is_error: bool,
}

impl McpToolCallResult {
    /// The result the model gets: the text, with files as attachments. A file
    /// the model cannot take fails the call with a one-line reason, so its
    /// data never enters the history.
    pub fn into_tool_result(self, tool_call_id: &str) -> ToolResult {
        let mut text = Vec::new();
        let mut parts = Vec::new();
        for content in self.content {
            match content {
                McpContent::Blob(blob) => match blob.into_part() {
                    Ok(part) => parts.push(part),
                    Err(reason) => return ToolResult::failure(tool_call_id, reason),
                },
                McpContent::Text(s) | McpContent::Other(s) => text.push(s),
            }
        }
        let output = text.join("\n");
        if self.is_error {
            ToolResult::failure(tool_call_id, output)
        } else {
            ToolResult::success(tool_call_id, output).with_parts(parts)
        }
    }
}

/// A content item from an MCP tool call result.
///
/// Text and text resources are `Text`; images, audio and binary resources
/// are `Blob`; anything else is `Other` with a debug string.
pub enum McpContent {
    /// Plain text content.
    Text(String),
    /// A file: an image, audio, or a binary resource.
    Blob(McpBlob),
    /// Other non-text content (debug representation of the original).
    Other(String),
}

impl McpContent {
    /// The content as text the model can read; `None` for a file.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            McpContent::Text(s) | McpContent::Other(s) => Some(s),
            McpContent::Blob(_) => None,
        }
    }
}

/// A file an MCP tool returned, still base64 encoded.
pub struct McpBlob {
    /// The resource URI, when the server gave one.
    pub uri: Option<String>,
    pub mime_type: Option<String>,
    /// The file, base64 encoded.
    pub data: String,
}

impl McpBlob {
    /// The file's size once decoded.
    pub fn size(&self) -> usize {
        let padding = self.data.bytes().rev().take_while(|b| *b == b'=').count();
        (self.data.len() / 4 * 3).saturating_sub(padding)
    }

    /// The name to call it by: the last segment of its URI.
    pub fn name(&self) -> &str {
        self.uri
            .as_deref()
            .and_then(|uri| uri.rsplit(['/', ':']).find(|segment| !segment.is_empty()))
            .unwrap_or("The file")
    }

    /// The file as a part the model can take, or why it cannot.
    pub fn into_part(self) -> Result<ContentPart, String> {
        let name = self.name().to_owned();
        let size = self.size();
        if size > MAX_BLOB_BYTES {
            return Err(format!(
                "{name} is {} KB, over the {} KB the model can take; save it to a file and \
                 read it with a tool instead",
                size.div_ceil(1024),
                MAX_BLOB_BYTES / 1024
            ));
        }
        let mime = self.mime_type.unwrap_or_default();
        match mime.as_str() {
            "image/png" | "image/jpeg" | "image/gif" | "image/webp" => Ok(ContentPart::Image {
                media_type: mime,
                data: self.data,
            }),
            "application/pdf" => Ok(ContentPart::Document {
                media_type: mime,
                filename: name,
                data: self.data,
            }),
            "" => Err(format!(
                "{name} is of an unknown type, which the model cannot read; save it to a file \
                 and read it with a tool instead"
            )),
            _ => Err(format!(
                "{name} is {mime}, which the model cannot read; save it to a file and read it \
                 with a tool instead"
            )),
        }
    }
}

/// Queued operation for the caller to apply to its `ToolRegistry`.
///
/// The MCP registry queues these operations when servers connect or disconnect.
/// The caller (agent loop) should drain them each turn via
/// [`McpRegistry::drain_pending_ops`](super::McpRegistry::drain_pending_ops)
/// and register/unregister wrapper tools.
pub enum McpToolOp {
    /// A server connected and its tools should be registered.
    Register {
        server_name: String,
        tool_defs: Vec<McpToolDef>,
        /// Tool names that require approval before execution.
        restricted: Arc<HashSet<String>>,
        /// Tools approved for the current session (shared across all wrappers
        /// for this server).
        session_approved: Arc<RwLock<HashSet<String>>>,
    },
    /// A server was removed and its tools should be unregistered.
    Unregister { server_name: String },
}

#[derive(Debug)]
pub struct McpAuthRequired {
    pub server: String,
}

impl fmt::Display for McpAuthRequired {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MCP server '{}' requires authentication", self.server)
    }
}

impl std::error::Error for McpAuthRequired {}

pub(crate) fn tool_def_from_rmcp(t: &rmcp::model::Tool) -> McpToolDef {
    let said = t.annotations.as_ref();
    McpToolDef {
        name: t.name.to_string(),
        description: t.description.as_ref().map(|d| d.to_string()),
        input_schema: serde_json::to_value(&*t.input_schema).unwrap_or_default(),
        annotations: McpToolAnnotations {
            // The tool's own title is the newer field; the annotation is the older one.
            title: t
                .title
                .clone()
                .or_else(|| said.and_then(|said| said.title.clone())),
            read_only_hint: said.and_then(|said| said.read_only_hint),
            destructive_hint: said.and_then(|said| said.destructive_hint),
            idempotent_hint: said.and_then(|said| said.idempotent_hint),
            open_world_hint: said.and_then(|said| said.open_world_hint),
        },
    }
}

/// Files keep their bytes out of any text, so the model never reads base64.
fn content_from_rmcp(content: ContentBlock) -> McpContent {
    let blob = |uri, mime_type, data| {
        McpContent::Blob(McpBlob {
            uri,
            mime_type,
            data,
        })
    };
    match content {
        ContentBlock::Text(text) => McpContent::Text(text.text),
        ContentBlock::Image(image) => blob(None, Some(image.mime_type), image.data),
        ContentBlock::Audio(audio) => blob(None, Some(audio.mime_type), audio.data),
        ContentBlock::Resource(resource) => match resource.resource {
            ResourceContents::TextResourceContents { text, .. } => McpContent::Text(text),
            ResourceContents::BlobResourceContents {
                uri,
                mime_type,
                blob: data,
                ..
            } => blob(Some(uri), mime_type, data),
            other => McpContent::Other(format!("{other:?}")),
        },
        other => McpContent::Other(format!("{other:?}")),
    }
}

pub(crate) fn call_result_from_rmcp(r: CallToolResult) -> McpToolCallResult {
    McpToolCallResult {
        content: r.content.into_iter().map(content_from_rmcp).collect(),
        is_error: r.is_error.unwrap_or(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pdf(bytes: usize) -> McpToolCallResult {
        let block = ContentBlock::resource(ResourceContents::BlobResourceContents {
            uri: "fastmail:blob/Statement.pdf".into(),
            mime_type: Some("application/pdf".into()),
            blob: "QUJD".repeat(bytes / 3),
            meta: None,
        });
        McpToolCallResult {
            content: vec![content_from_rmcp(block)],
            is_error: false,
        }
    }

    fn text(result: &ToolResult) -> String {
        result
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// One tool as a server's `tools/list` result carries it.
    fn listed(tool: serde_json::Value) -> McpToolDef {
        let tool: rmcp::model::Tool = serde_json::from_value(tool).expect("a listed tool");
        tool_def_from_rmcp(&tool)
    }

    #[test]
    fn a_listed_tool_keeps_its_annotations() {
        let def = listed(serde_json::json!({
            "name": "delete_page",
            "inputSchema": {"type": "object"},
            "annotations": {
                "title": "Delete a page",
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }));
        assert_eq!(
            def.annotations,
            McpToolAnnotations {
                title: Some("Delete a page".into()),
                read_only_hint: Some(false),
                destructive_hint: Some(true),
                idempotent_hint: Some(true),
                open_world_hint: Some(false),
            }
        );
    }

    #[test]
    fn annotations_a_server_leaves_out_are_absent() {
        let bare = listed(serde_json::json!({
            "name": "search",
            "inputSchema": {"type": "object"}
        }));
        assert!(bare.annotations.is_empty());

        let partial = listed(serde_json::json!({
            "name": "search",
            "inputSchema": {"type": "object"},
            "annotations": {"readOnlyHint": true}
        }));
        assert_eq!(
            partial.annotations,
            McpToolAnnotations {
                read_only_hint: Some(true),
                ..Default::default()
            }
        );
    }

    #[test]
    fn a_tools_own_title_comes_before_the_annotation() {
        let def = listed(serde_json::json!({
            "name": "search",
            "title": "Search pages",
            "inputSchema": {"type": "object"},
            "annotations": {"title": "Search"}
        }));
        assert_eq!(def.annotations.title.as_deref(), Some("Search pages"));
    }

    #[test]
    fn a_cached_tool_reads_with_or_without_annotations() {
        let old: McpToolDef = serde_json::from_value(serde_json::json!({
            "name": "search",
            "description": null,
            "input_schema": {"type": "object"}
        }))
        .expect("a tool cached before annotations");
        assert!(old.annotations.is_empty());
        let cached = serde_json::to_value(&old).expect("it serializes");
        assert!(cached.get("annotations").is_none());

        let read = McpToolDef {
            annotations: McpToolAnnotations {
                read_only_hint: Some(true),
                ..Default::default()
            },
            ..old
        };
        let cached = serde_json::to_value(&read).expect("it serializes");
        assert_eq!(
            cached["annotations"],
            serde_json::json!({"read_only_hint": true})
        );
        assert_eq!(
            serde_json::from_value::<McpToolDef>(cached).expect("it reads back"),
            read
        );
    }

    #[test]
    fn a_small_pdf_is_an_attachment_not_text() {
        let result = pdf(3000).into_tool_result("call");
        assert!(result.is_success());
        assert!(!text(&result).contains("QUJD"));
        assert!(matches!(
            result.content().last(),
            Some(ContentPart::Document { filename, .. }) if filename == "Statement.pdf"
        ));
    }

    #[test]
    fn a_large_pdf_fails_the_call_with_its_size() {
        let result = pdf(916 * 1024).into_tool_result("call");
        assert!(!result.is_success());
        assert_eq!(
            text(&result),
            "Statement.pdf is 916 KB, over the 512 KB the model can take; save it to a \
             file and read it with a tool instead"
        );
    }

    #[test]
    fn an_unsupported_type_fails_the_call() {
        let block = ContentBlock::resource(ResourceContents::BlobResourceContents {
            uri: "x:report.zip".into(),
            mime_type: Some("application/zip".into()),
            blob: "QUJD".into(),
            meta: None,
        });
        let result = McpToolCallResult {
            content: vec![content_from_rmcp(block)],
            is_error: false,
        }
        .into_tool_result("call");
        assert!(!result.is_success());
        assert!(text(&result).starts_with("report.zip is application/zip, which the model"));
    }
}
