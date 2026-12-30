//! Gmail `Tool` trait implementations.

use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::Deserialize;
use serde_json::{Value, json};

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::GmailClient;
use super::types::{
    self, Draft, DraftListResponse, Label, LabelListResponse, Message, Thread, ThreadListResponse,
};

/// The Gmail tools: the read tools, plus the write tools unless `readonly`.
pub(crate) fn service_tools(c: Arc<GmailClient>, readonly: bool) -> Vec<Arc<dyn Tool>> {
    let mut tools: Vec<Arc<dyn Tool>> = vec![
        Arc::new(GmailSearchThreadsTool { client: c.clone() }),
        Arc::new(GmailGetThreadTool { client: c.clone() }),
        Arc::new(GmailListDraftsTool { client: c.clone() }),
        Arc::new(GmailListLabelsTool { client: c.clone() }),
    ];
    if !readonly {
        let write_tools: [Arc<dyn Tool>; 9] = [
            Arc::new(GmailSendTool { client: c.clone() }),
            Arc::new(GmailCreateDraftTool { client: c.clone() }),
            Arc::new(GmailCreateLabelTool { client: c.clone() }),
            Arc::new(GmailLabelMessageTool { client: c.clone() }),
            Arc::new(GmailUnlabelMessageTool { client: c.clone() }),
            Arc::new(GmailLabelThreadTool { client: c.clone() }),
            Arc::new(GmailUnlabelThreadTool { client: c.clone() }),
            Arc::new(GmailBatchModifyTool { client: c.clone() }),
            Arc::new(GmailBatchDeleteTool { client: c.clone() }),
        ];
        tools.extend(write_tools);
    }
    tools
}

// ---------------------------------------------------------------------------
// gmail_search_threads
// ---------------------------------------------------------------------------

/// Search Gmail threads using Gmail search syntax.
pub struct GmailSearchThreadsTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchThreadsArgs {
    query: String,
    max_results: Option<u32>,
    page_token: Option<String>,
}

#[async_trait]
impl Tool for GmailSearchThreadsTool {
    fn name(&self) -> &str {
        "gmail_search_threads"
    }

    fn description(&self) -> &str {
        "Search Gmail threads using Gmail search syntax (same as the Gmail search bar). \
         Returns thread IDs and snippets."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Gmail search query (e.g. 'from:alice subject:meeting is:unread')"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max threads to return (default 10, max 50)"
                },
                "page_token": {
                    "type": "string",
                    "description": "Pagination token from a previous response"
                }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SearchThreadsArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        let max = args.max_results.unwrap_or(10).min(50);

        let mut path = format!(
            "threads?q={}&maxResults={max}",
            urlencoding::encode(&args.query)
        );
        if let Some(token) = &args.page_token {
            path.push_str(&format!("&pageToken={token}"));
        }

        let resp: ThreadListResponse = serde_json::from_value(self.client.get(&path).await?)?;

        let mut out = String::new();
        for t in &resp.threads {
            out.push_str(&format!(
                "- {} {}\n",
                t.id,
                t.snippet.as_deref().unwrap_or("")
            ));
        }
        if let Some(next) = &resp.next_page_token {
            out.push_str(&format!("\nNext page token: {next}"));
        }
        if resp.threads.is_empty() {
            out.push_str("No threads found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let q = args["query"].as_str().unwrap_or("...");
        format!("Searching Gmail for '{q}'")
    }
}

// ---------------------------------------------------------------------------
// gmail_get_thread
// ---------------------------------------------------------------------------

/// Retrieve a full Gmail thread with decoded message bodies.
pub struct GmailGetThreadTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetThreadArgs {
    thread_id: String,
    format: Option<String>,
}

#[async_trait]
impl Tool for GmailGetThreadTool {
    fn name(&self) -> &str {
        "gmail_get_thread"
    }

    fn description(&self) -> &str {
        "Get a Gmail thread by ID, including all messages with decoded bodies."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "thread_id": {
                    "type": "string",
                    "description": "The thread ID"
                },
                "format": {
                    "type": "string",
                    "enum": ["minimal", "full", "metadata"],
                    "description": "Response format (default: full)"
                }
            },
            "required": ["thread_id"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: GetThreadArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        let fmt = args.format.as_deref().unwrap_or("full");
        let path = format!("threads/{}?format={fmt}", args.thread_id);

        let resp: Thread = serde_json::from_value(self.client.get(&path).await?)?;

        let mut out = format!("Thread {} ({} messages)\n\n", resp.id, resp.messages.len());
        for msg in &resp.messages {
            let header = |name: &str| {
                let headers = &msg.payload.as_ref()?.headers;
                let header = headers.iter().find(|h| h.name.eq_ignore_ascii_case(name))?;
                Some(header.value.as_str())
            };
            let from = header("from").unwrap_or("unknown");
            let subject = header("subject").unwrap_or("");
            let date = header("date").unwrap_or("");

            out.push_str(&format!("--- Message {} ---\n", msg.id));
            out.push_str(&format!("From: {from}\nSubject: {subject}\nDate: {date}\n"));
            out.push_str(&format!("Labels: {}\n", msg.label_ids.join(", ")));

            if let Some(payload) = &msg.payload
                && let Some(body) = types::extract_text(payload)
            {
                out.push_str(&format!("\n{body}\n"));
            }
            out.push('\n');
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, args: &Value) -> String {
        let id = args["thread_id"].as_str().unwrap_or("...");
        format!("Reading Gmail thread {id}")
    }
}

// ---------------------------------------------------------------------------
// gmail_create_draft
// ---------------------------------------------------------------------------

/// Create a new Gmail draft email.
pub struct GmailCreateDraftTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateDraftArgs {
    to: String,
    subject: String,
    body: String,
    cc: Option<String>,
    bcc: Option<String>,
    in_reply_to: Option<String>,
    thread_id: Option<String>,
}

fn email_parameters(thread_id_description: &str) -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "to": {
                "type": "string",
                "description": "Recipient email(s), comma-separated"
            },
            "subject": {
                "type": "string",
                "description": "Email subject"
            },
            "body": {
                "type": "string",
                "description": "Email body (plain text)"
            },
            "cc": {
                "type": "string",
                "description": "CC recipients, comma-separated"
            },
            "bcc": {
                "type": "string",
                "description": "BCC recipients, comma-separated"
            },
            "in_reply_to": {
                "type": "string",
                "description": "Message-ID to reply to"
            },
            "thread_id": {
                "type": "string",
                "description": thread_id_description
            }
        },
        "required": ["to", "subject", "body"]
    })
}

fn build_rfc2822(args: &CreateDraftArgs) -> String {
    let mut msg = String::new();
    msg.push_str(&format!("To: {}\r\n", args.to));
    msg.push_str(&format!("Subject: {}\r\n", args.subject));
    if let Some(cc) = &args.cc {
        msg.push_str(&format!("Cc: {cc}\r\n"));
    }
    if let Some(bcc) = &args.bcc {
        msg.push_str(&format!("Bcc: {bcc}\r\n"));
    }
    if let Some(reply_to) = &args.in_reply_to {
        msg.push_str(&format!("In-Reply-To: {reply_to}\r\n"));
        msg.push_str(&format!("References: {reply_to}\r\n"));
    }
    msg.push_str("Content-Type: text/plain; charset=utf-8\r\n");
    msg.push_str("\r\n");
    msg.push_str(&args.body);
    msg
}

#[async_trait]
impl Tool for GmailCreateDraftTool {
    fn name(&self) -> &str {
        "gmail_create_draft"
    }

    fn description(&self) -> &str {
        "Create a new Gmail draft email."
    }

    fn parameters(&self) -> Value {
        email_parameters("Thread ID to attach this draft to")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: CreateDraftArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        let raw = URL_SAFE_NO_PAD.encode(build_rfc2822(&args));

        let mut body = json!({
            "message": {
                "raw": raw
            }
        });
        if let Some(tid) = &args.thread_id {
            body["message"]["threadId"] = json!(tid);
        }

        let resp: Draft = serde_json::from_value(self.client.post("drafts", &body).await?)?;
        let draft_id = &resp.id;
        let msg_id = resp
            .message
            .as_ref()
            .map(|m| m.id.as_str())
            .unwrap_or("unknown");

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Draft created: id={draft_id}, message_id={msg_id}"),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let to = args["to"].as_str().unwrap_or("...");
        format!("Creating Gmail draft to '{to}'")
    }
}

// ---------------------------------------------------------------------------
// gmail_send
// ---------------------------------------------------------------------------

/// Send an email immediately via Gmail.
pub struct GmailSendTool {
    pub client: Arc<GmailClient>,
}

#[async_trait]
impl Tool for GmailSendTool {
    fn name(&self) -> &str {
        "gmail_send"
    }

    fn description(&self) -> &str {
        "Send an email immediately via Gmail."
    }

    fn parameters(&self) -> Value {
        email_parameters("Thread ID to attach this message to")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: CreateDraftArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        let raw = URL_SAFE_NO_PAD.encode(build_rfc2822(&args));

        let mut body = json!({
            "raw": raw
        });
        if let Some(tid) = &args.thread_id {
            body["threadId"] = json!(tid);
        }

        let resp: Message =
            serde_json::from_value(self.client.post("messages/send", &body).await?)?;
        let msg_id = &resp.id;
        let thread_id = resp.thread_id.as_deref().unwrap_or("unknown");

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Email sent: message_id={msg_id}, thread_id={thread_id}"),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let to = args["to"].as_str().unwrap_or("...");
        format!("Sending email to '{to}'")
    }
}

// ---------------------------------------------------------------------------
// gmail_list_drafts
// ---------------------------------------------------------------------------

/// List Gmail drafts with pagination.
pub struct GmailListDraftsTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDraftsArgs {
    max_results: Option<u32>,
    page_token: Option<String>,
}

#[async_trait]
impl Tool for GmailListDraftsTool {
    fn name(&self) -> &str {
        "gmail_list_drafts"
    }

    fn description(&self) -> &str {
        "List Gmail drafts with optional pagination."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "max_results": {
                    "type": "integer",
                    "description": "Max drafts to return (default 10)"
                },
                "page_token": {
                    "type": "string",
                    "description": "Pagination token from a previous response"
                }
            }
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ListDraftsArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        let max = args.max_results.unwrap_or(10).min(50);

        let mut path = format!("drafts?maxResults={max}");
        if let Some(token) = &args.page_token {
            path.push_str(&format!("&pageToken={token}"));
        }

        let resp: DraftListResponse = serde_json::from_value(self.client.get(&path).await?)?;

        let mut out = String::new();
        for d in &resp.drafts {
            let tid = d
                .message
                .as_ref()
                .and_then(|m| m.thread_id.as_deref())
                .unwrap_or("?");
            out.push_str(&format!("- {} (thread: {tid})\n", d.id));
        }
        if let Some(next) = &resp.next_page_token {
            out.push_str(&format!("\nNext page token: {next}"));
        }
        if resp.drafts.is_empty() {
            out.push_str("No drafts found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, _args: &Value) -> String {
        "Listing Gmail drafts".to_string()
    }
}

// ---------------------------------------------------------------------------
// gmail_list_labels
// ---------------------------------------------------------------------------

/// List all Gmail labels (system and user-created).
pub struct GmailListLabelsTool {
    pub client: Arc<GmailClient>,
}

#[async_trait]
impl Tool for GmailListLabelsTool {
    fn name(&self) -> &str {
        "gmail_list_labels"
    }

    fn description(&self) -> &str {
        "List all Gmail labels (system and user-created)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {}
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        crate::utils::validate_tool_args(&ctx.args, &self.parameters())?;
        let resp: LabelListResponse = serde_json::from_value(self.client.get("labels").await?)?;

        let mut out = String::new();
        for label in &resp.labels {
            let kind = label.r#type.as_deref().unwrap_or("user");
            out.push_str(&format!("- {} ({kind}) [{}]\n", label.name, label.id));
        }
        if resp.labels.is_empty() {
            out.push_str("No labels found.");
        }

        Ok(ToolResult::success(ctx.tool_call_id, out))
    }

    fn humanize(&self, _args: &Value) -> String {
        "Listing Gmail labels".to_string()
    }
}

// ---------------------------------------------------------------------------
// gmail_create_label
// ---------------------------------------------------------------------------

/// Create a new user-defined Gmail label.
pub struct GmailCreateLabelTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateLabelArgs {
    name: String,
}

#[async_trait]
impl Tool for GmailCreateLabelTool {
    fn name(&self) -> &str {
        "gmail_create_label"
    }

    fn description(&self) -> &str {
        "Create a new Gmail label."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Label name"
                }
            },
            "required": ["name"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: CreateLabelArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        let body = json!({
            "name": args.name,
            "labelListVisibility": "labelShow",
            "messageListVisibility": "show"
        });

        let resp: Label = serde_json::from_value(self.client.post("labels", &body).await?)?;
        let id = &resp.id;

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Label created: name='{}', id={id}", args.name),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let name = args["name"].as_str().unwrap_or("...");
        format!("Creating Gmail label '{name}'")
    }
}

// ---------------------------------------------------------------------------
// Label modification tools (shared helper)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModifyLabelsArgs {
    #[serde(alias = "message_id", alias = "thread_id")]
    id: String,
    label_ids: Vec<String>,
}

fn label_parameters(id_key: &str, id_description: &str, label_ids_description: &str) -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            (id_key): {
                "type": "string",
                "description": id_description
            },
            "label_ids": {
                "type": "array",
                "items": { "type": "string" },
                "description": label_ids_description
            }
        },
        "required": [id_key, "label_ids"]
    })
}

async fn modify_labels(
    client: &GmailClient,
    entity: &str,
    id: &str,
    add: &[String],
    remove: &[String],
) -> anyhow::Result<Message> {
    let path = format!("{entity}/{id}/modify");
    let body = json!({
        "addLabelIds": add,
        "removeLabelIds": remove,
    });
    let resp = client.post(&path, &body).await?;
    Ok(serde_json::from_value(resp)?)
}

// ---------------------------------------------------------------------------
// gmail_label_message
// ---------------------------------------------------------------------------

/// Add labels to a single Gmail message.
pub struct GmailLabelMessageTool {
    pub client: Arc<GmailClient>,
}

#[async_trait]
impl Tool for GmailLabelMessageTool {
    fn name(&self) -> &str {
        "gmail_label_message"
    }

    fn description(&self) -> &str {
        "Add labels to a Gmail message."
    }

    fn parameters(&self) -> Value {
        label_parameters("message_id", "The message ID", "Label IDs to add")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ModifyLabelsArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        modify_labels(&self.client, "messages", &args.id, &args.label_ids, &[]).await?;
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Added labels {:?} to message {}", args.label_ids, args.id),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let id = args["message_id"].as_str().unwrap_or("...");
        format!("Adding labels to message {id}")
    }
}

// ---------------------------------------------------------------------------
// gmail_label_thread
// ---------------------------------------------------------------------------

/// Add labels to all messages in a Gmail thread.
pub struct GmailLabelThreadTool {
    pub client: Arc<GmailClient>,
}

#[async_trait]
impl Tool for GmailLabelThreadTool {
    fn name(&self) -> &str {
        "gmail_label_thread"
    }

    fn description(&self) -> &str {
        "Add labels to all messages in a Gmail thread."
    }

    fn parameters(&self) -> Value {
        label_parameters("thread_id", "The thread ID", "Label IDs to add")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ModifyLabelsArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        modify_labels(&self.client, "threads", &args.id, &args.label_ids, &[]).await?;
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Added labels {:?} to thread {}", args.label_ids, args.id),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let id = args["thread_id"].as_str().unwrap_or("...");
        format!("Adding labels to thread {id}")
    }
}

// ---------------------------------------------------------------------------
// gmail_unlabel_message
// ---------------------------------------------------------------------------

/// Remove labels from a single Gmail message.
pub struct GmailUnlabelMessageTool {
    pub client: Arc<GmailClient>,
}

#[async_trait]
impl Tool for GmailUnlabelMessageTool {
    fn name(&self) -> &str {
        "gmail_unlabel_message"
    }

    fn description(&self) -> &str {
        "Remove labels from a Gmail message."
    }

    fn parameters(&self) -> Value {
        label_parameters("message_id", "The message ID", "Label IDs to remove")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ModifyLabelsArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        modify_labels(&self.client, "messages", &args.id, &[], &args.label_ids).await?;
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!(
                "Removed labels {:?} from message {}",
                args.label_ids, args.id
            ),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let id = args["message_id"].as_str().unwrap_or("...");
        format!("Removing labels from message {id}")
    }
}

// ---------------------------------------------------------------------------
// gmail_unlabel_thread
// ---------------------------------------------------------------------------

/// Remove labels from all messages in a Gmail thread.
pub struct GmailUnlabelThreadTool {
    pub client: Arc<GmailClient>,
}

#[async_trait]
impl Tool for GmailUnlabelThreadTool {
    fn name(&self) -> &str {
        "gmail_unlabel_thread"
    }

    fn description(&self) -> &str {
        "Remove labels from all messages in a Gmail thread."
    }

    fn parameters(&self) -> Value {
        label_parameters("thread_id", "The thread ID", "Label IDs to remove")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ModifyLabelsArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;
        modify_labels(&self.client, "threads", &args.id, &[], &args.label_ids).await?;
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!(
                "Removed labels {:?} from thread {}",
                args.label_ids, args.id
            ),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let id = args["thread_id"].as_str().unwrap_or("...");
        format!("Removing labels from thread {id}")
    }
}

// ---------------------------------------------------------------------------
// gmail_batch_modify
// ---------------------------------------------------------------------------

/// Add or remove labels from multiple Gmail messages at once.
pub struct GmailBatchModifyTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchModifyArgs {
    message_ids: Vec<String>,
    add_label_ids: Option<Vec<String>>,
    remove_label_ids: Option<Vec<String>>,
}

#[async_trait]
impl Tool for GmailBatchModifyTool {
    fn name(&self) -> &str {
        "gmail_batch_modify"
    }

    fn description(&self) -> &str {
        "Add or remove labels from multiple Gmail messages at once. \
         Useful for bulk archive, mark-read, categorize, etc."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "message_ids": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Message IDs to modify (max 1000)"
                },
                "add_label_ids": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Label IDs to add to all messages"
                },
                "remove_label_ids": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Label IDs to remove from all messages"
                }
            },
            "required": ["message_ids"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: BatchModifyArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        if args.message_ids.is_empty() {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                "No message IDs provided.".to_string(),
            ));
        }
        if args.message_ids.len() > 1000 {
            anyhow::bail!("batch_modify supports at most 1000 messages per call");
        }

        let add = args.add_label_ids.unwrap_or_default();
        let remove = args.remove_label_ids.unwrap_or_default();

        let body = json!({
            "ids": args.message_ids,
            "addLabelIds": add,
            "removeLabelIds": remove,
        });

        self.client
            .post_no_content("messages/batchModify", &body)
            .await?;

        let count = args.message_ids.len();
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Modified {count} messages (added: {add:?}, removed: {remove:?})"),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let n = args["message_ids"].as_array().map(|a| a.len()).unwrap_or(0);
        format!("Batch-modifying labels on {n} messages")
    }
}

// ---------------------------------------------------------------------------
// gmail_batch_delete
// ---------------------------------------------------------------------------

/// Permanently delete multiple Gmail messages at once (bypasses Trash).
pub struct GmailBatchDeleteTool {
    pub client: Arc<GmailClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchDeleteArgs {
    message_ids: Vec<String>,
}

#[async_trait]
impl Tool for GmailBatchDeleteTool {
    fn name(&self) -> &str {
        "gmail_batch_delete"
    }

    fn description(&self) -> &str {
        "Permanently delete multiple Gmail messages at once. \
         This bypasses the Trash — messages cannot be recovered."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "message_ids": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Message IDs to permanently delete (max 1000)"
                }
            },
            "required": ["message_ids"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: BatchDeleteArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        if args.message_ids.is_empty() {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                "No message IDs provided.".to_string(),
            ));
        }
        if args.message_ids.len() > 1000 {
            anyhow::bail!("batch_delete supports at most 1000 messages per call");
        }

        let body = json!({ "ids": args.message_ids });

        self.client
            .post_no_content("messages/batchDelete", &body)
            .await?;

        let count = args.message_ids.len();
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Permanently deleted {count} messages"),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let n = args["message_ids"].as_array().map(|a| a.len()).unwrap_or(0);
        format!("Batch-deleting {n} messages")
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_names_are_correct() {
        let client = Arc::new(dummy_client());

        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(GmailSearchThreadsTool {
                client: client.clone(),
            }),
            Box::new(GmailGetThreadTool {
                client: client.clone(),
            }),
            Box::new(GmailSendTool {
                client: client.clone(),
            }),
            Box::new(GmailCreateDraftTool {
                client: client.clone(),
            }),
            Box::new(GmailListDraftsTool {
                client: client.clone(),
            }),
            Box::new(GmailListLabelsTool {
                client: client.clone(),
            }),
            Box::new(GmailCreateLabelTool {
                client: client.clone(),
            }),
            Box::new(GmailLabelMessageTool {
                client: client.clone(),
            }),
            Box::new(GmailLabelThreadTool {
                client: client.clone(),
            }),
            Box::new(GmailUnlabelMessageTool {
                client: client.clone(),
            }),
            Box::new(GmailUnlabelThreadTool {
                client: client.clone(),
            }),
            Box::new(GmailBatchModifyTool {
                client: client.clone(),
            }),
            Box::new(GmailBatchDeleteTool {
                client: client.clone(),
            }),
        ];

        let expected = [
            "gmail_search_threads",
            "gmail_get_thread",
            "gmail_send",
            "gmail_create_draft",
            "gmail_list_drafts",
            "gmail_list_labels",
            "gmail_create_label",
            "gmail_label_message",
            "gmail_label_thread",
            "gmail_unlabel_message",
            "gmail_unlabel_thread",
            "gmail_batch_modify",
            "gmail_batch_delete",
        ];

        for (tool, name) in tools.iter().zip(expected.iter()) {
            assert_eq!(tool.name(), *name);
            assert!(!tool.description().is_empty());
            let params = tool.parameters();
            assert_eq!(params["type"], "object");
        }
    }

    #[test]
    fn rfc2822_basic() {
        let args = CreateDraftArgs {
            to: "alice@example.com".into(),
            subject: "Hello".into(),
            body: "Hi Alice".into(),
            cc: None,
            bcc: None,
            in_reply_to: None,
            thread_id: None,
        };
        let msg = build_rfc2822(&args);
        assert!(msg.contains("To: alice@example.com\r\n"));
        assert!(msg.contains("Subject: Hello\r\n"));
        assert!(msg.contains("Content-Type: text/plain; charset=utf-8\r\n"));
        assert!(msg.contains("\r\n\r\nHi Alice"));
    }

    #[test]
    fn rfc2822_with_reply() {
        let args = CreateDraftArgs {
            to: "bob@example.com".into(),
            subject: "Re: Test".into(),
            body: "reply body".into(),
            cc: Some("cc@example.com".into()),
            bcc: Some("bcc@example.com".into()),
            in_reply_to: Some("<msg-id@example.com>".into()),
            thread_id: None,
        };
        let msg = build_rfc2822(&args);
        assert!(msg.contains("Cc: cc@example.com\r\n"));
        assert!(msg.contains("Bcc: bcc@example.com\r\n"));
        assert!(msg.contains("In-Reply-To: <msg-id@example.com>\r\n"));
        assert!(msg.contains("References: <msg-id@example.com>\r\n"));
    }

    #[test]
    fn humanize_outputs() {
        let client = Arc::new(dummy_client());

        let search = GmailSearchThreadsTool {
            client: client.clone(),
        };
        assert_eq!(
            search.humanize(&json!({"query": "is:unread"})),
            "Searching Gmail for 'is:unread'"
        );

        let get = GmailGetThreadTool {
            client: client.clone(),
        };
        assert_eq!(
            get.humanize(&json!({"thread_id": "abc123"})),
            "Reading Gmail thread abc123"
        );

        let send = GmailSendTool {
            client: client.clone(),
        };
        assert_eq!(
            send.humanize(&json!({"to": "x@y.com"})),
            "Sending email to 'x@y.com'"
        );

        let draft = GmailCreateDraftTool {
            client: client.clone(),
        };
        assert_eq!(
            draft.humanize(&json!({"to": "x@y.com"})),
            "Creating Gmail draft to 'x@y.com'"
        );

        let batch_mod = GmailBatchModifyTool {
            client: client.clone(),
        };
        assert_eq!(
            batch_mod.humanize(&json!({"message_ids": ["a", "b", "c"]})),
            "Batch-modifying labels on 3 messages"
        );

        let batch_del = GmailBatchDeleteTool {
            client: client.clone(),
        };
        assert_eq!(
            batch_del.humanize(&json!({"message_ids": ["a"]})),
            "Batch-deleting 1 messages"
        );
    }

    fn dummy_client() -> GmailClient {
        // Bypass credential loading; tests never call access_token().
        use crate::google::client::GoogleClient;

        GoogleClient::new_for_test(super::super::BASE_URL, super::super::SCOPE)
    }
}

#[cfg(test)]
mod parameter_regression_tests {
    use super::*;
    use crate::tests::assert_rejects_unknown;

    #[test]
    fn args_reject_unknown_parameters() {
        assert_rejects_unknown::<SearchThreadsArgs>(json!({"query": "sample"}));
        assert_rejects_unknown::<GetThreadArgs>(json!({"thread_id": "sample"}));
        assert_rejects_unknown::<CreateDraftArgs>(
            json!({"to": "sample", "subject": "sample", "body": "sample"}),
        );
        assert_rejects_unknown::<ListDraftsArgs>(json!({}));
        assert_rejects_unknown::<CreateLabelArgs>(json!({"name": "sample"}));
        assert_rejects_unknown::<ModifyLabelsArgs>(
            json!({"message_id": "sample", "label_ids": []}),
        );
        assert_rejects_unknown::<ModifyLabelsArgs>(json!({"thread_id": "sample", "label_ids": []}));
        assert_rejects_unknown::<BatchModifyArgs>(json!({"message_ids": []}));
        assert_rejects_unknown::<BatchDeleteArgs>(json!({"message_ids": []}));
    }

    #[tokio::test]
    async fn gmail_list_labels_rejects_unknown_parameters() {
        let client = Arc::new(crate::google::client::GoogleClient::new_for_test(
            super::super::BASE_URL,
            super::super::SCOPE,
        ));
        crate::tests::assert_accepts_no_args(&GmailListLabelsTool { client }).await;
    }
}
