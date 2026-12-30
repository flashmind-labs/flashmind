# Flashmind

[![Crates.io](https://img.shields.io/crates/v/flashmind.svg)](https://crates.io/crates/flashmind)
[![Documentation](https://docs.rs/flashmind/badge.svg)](https://docs.rs/flashmind)
[![CI](https://github.com/flashmind-labs/flashmind/actions/workflows/ci.yml/badge.svg)](https://github.com/flashmind-labs/flashmind/actions/workflows/ci.yml)
[![License: MPL-2.0](https://img.shields.io/crates/l/flashmind.svg)](LICENSE)

Flashmind is a Rust workspace with two parts:

- **`flsh`:** a terminal coding agent, [Agent Client Protocol](https://agentclientprotocol.com) (ACP) server, and command-line tool for text, images, video, audio, OCR, 3D models, and typed JSON decisions.
- **`flashmind`:** a modular Rust framework for streaming AI agents with caller-owned conversations, tool interrupts, subagents, Model Context Protocol (MCP) clients, hybrid vector memory, context compaction, scheduling, and terminal UI widgets.

| Goal | Section |
|---|---|
| Run the terminal coding agent | [flsh, the terminal agent](#flsh-the-terminal-agent) |
| Limit shell commands and tools | [Safety and command rules](#safety-and-command-rules) |
| Connect MCP servers or an ACP editor | [MCP and editor integration](#mcp-and-editor-integration) |
| Generate images, video, audio, OCR, or 3D | [Models, media, 3D, and decisions](#models-media-3d-and-decisions) |
| Build an agent in Rust | [Rust library quickstart](#rust-library-quickstart) |
| Add tools, approvals, subagents, or memory | [Library guide](#library-guide) |
| Pick Cargo features or individual crates | [Feature flags](#feature-flags) and [Architecture](#architecture) |

---

## flsh, the terminal agent

### Install

macOS or Linux:

```sh
curl -fsSL https://releases.flashmind.com/flashmind/cli/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://releases.flashmind.com/flashmind/cli/install.ps1 | iex
```

Docker (isolates shell commands to the mounted directory):

```sh
docker run -it --rm -v "$PWD:/work" -v flsh:/data -e ANTHROPIC_API_KEY ghcr.io/flashmind-labs/flsh
```

From source (Rust 1.91+):

```sh
cargo install --path flashmind-cli
```

Select a provider and default model, then start `flsh` in your project directory:

```sh
flsh setup
flsh
```

Environment variables such as `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` override `config.toml` for a single run. You can also sign in with a ChatGPT subscription via `flsh login openai`.

### Safety and command rules

> [!WARNING]
> By default, `flsh` edits files and runs shell commands without asking first. Restrict tools, add command rules, or run inside Docker when working on untrusted inputs.

`flsh` includes four layers of local protection:

1. **Secret stripping and redaction:** shell commands run by the model do not inherit configured provider API key variables, and matching key values are replaced with `[REDACTED]` in command output.
2. **Protected paths:** file, search, database, transfer, and media tools refuse to read or overwrite `config.toml`, saved logins, `.env` files, private keys, and gitignored secret directories (`secret`, `secrets`, `credential`, `credentials`).
3. **Tool subsets:** inspect active tools with `flsh tools` and restrict any run or resumed session with `--tools`:

   ```sh
   flsh --tools read,grep,find -p "Audit error handling in flashmind-core"
   flsh resume --tools read,exec
   ```

4. **Prefix command rules:** decide in `config.toml` which commands run, prompt for approval, or are denied:

   ```toml
   [[command_rules]]
   prefix = []
   action = "ask"               # ask by default

   [[command_rules]]
   prefix = ["cargo", "test"]
   action = "allow"             # allow plain cargo test commands

   [[command_rules]]
   prefix = ["git", "push"]
   action = "deny"
   reason = "push manually"
   ```

   Longest prefix wins, `deny` always wins, and compound commands (`&&`, `|`), redirections, variables, or subshells (`$(...)`) fall back to asking.

### Interactive coding and automation

```sh
flsh                                                 # interactive TUI session
flsh -p "Explain how compaction works"               # one-shot prompt, then exit
flsh -p --json "List failing tests"                  # JSONL event stream on stdout
cat diff.patch | flsh -p -                           # read prompt from stdin
flsh --ephemeral                                     # keep session in memory only
flsh resume                                          # pick a session from this directory
flsh resume --all                                    # pick from all directories
flsh completions install                             # install bash, zsh, or fish completions
```

Inside an interactive session:

- Reference files directly with `@path/to/file` tab completion and paste images from the clipboard.
- Press `Enter` during a running turn to queue a follow-up, `Up` (with empty input) to edit queued messages, `Ctrl+O` to expand tool output, `Esc` to cancel the turn, and `F1` for shortcuts.

| Slash command | Action |
|---|---|
| `/model` | Switch provider or model mid-session |
| `/compact`, `/autocompact` | Summarize history now or configure token thresholds |
| `/undo`, `/retry` | Remove the last exchange, or re-send it (files on disk stay unchanged) |
| `/agents`, `/<persona>` | List personas or switch to a custom persona |
| `/skills` | List discovered `SKILL.md` skills |
| `/system` | Inspect or replace system instructions |
| `/status` | Show model, context usage, token counts, and session cost |
| `/new`, `/resume`, `/export` | Start fresh, switch sessions, or export to Markdown |

### Project context, personas, skills, and LSP

- **Instruction files:** `flsh` loads `AGENTS.md` and `CLAUDE.md` from your global config and from every ancestor directory down to the working directory, and passes them to subagents.
- **Personas and subagents:** place Markdown files with YAML frontmatter (`name`, `description`, `model`) in `.agents/` or `.claude/agents/` (project or home directory). Run `/<name>` to switch the main session, or ask the agent to delegate parallel tasks to background subagents using that persona.
- **Skills:** directories containing a `SKILL.md` file are indexed automatically and loaded on demand through `SkillLoadTool`.
- **Language servers (`lsp`):** `flsh` attaches diagnostics to file edits and exposes symbol and diagnostic queries when `rust-analyzer`, `typescript-language-server`, `pyright-langserver`, `gopls`, or `clangd` is installed.

### MCP and editor integration

Connect local stdio MCP servers or remote Streamable HTTP servers (with OAuth 2.0 login):

```sh
flsh mcp add filesystem -- npx -y @modelcontextprotocol/server-filesystem .
flsh mcp add remote --url https://mcp.example.com/mcp
flsh mcp login remote
flsh mcp list
```

Discovered tools appear in the session as `mcp__<server>__<tool>`.

To drive `flsh` from an editor or parent agent over the [Agent Client Protocol](https://agentclientprotocol.com):

```sh
flsh acp
flsh acp --system "Keep replies concise"
```

`flsh acp` streams text, reasoning, and tool updates over stdio, persists sessions in the same JSONL store as interactive `flsh`, accepts per-session stdio `mcpServers`, and supports live turn steering (`_session/steering`).

### Models, media, 3D, and decisions

Browse provider catalogs and run standalone generation tasks from the CLI:

```sh
# Discover models and voices
flsh models openrouter
flsh models -p openrouter -f image-to-video
flsh models --providers openrouter:anthropic/claude-sonnet-4.6
flsh voices elevenlabs

# Text and typed JSON decisions
flsh text -m openrouter:<model> --attach notes.md "Summarize action items"
flsh decide -m subq:subq-snap-1.2 request.json

# Images (generate and edit)
flsh image gen -m openrouter:<model> --aspect-ratio 16:9 -o lake.png "Alpine lake at dawn"
flsh image edit -m google:gemini-nano-banana-3 --image lake.png -o dusk.png "Change dawn to dusk"

# Video
flsh video -m openrouter:<model> --first-frame lake.png --duration 5 -o lake.mp4 "Ripples across the water"

# Speech, transcription, and OCR
flsh speech -m mistral:voxtral-mini-tts-3-0 --voice voice_478 -o greeting.mp3 "Build passed."
flsh transcribe -m openrouter:<model> --timestamps segment,word meeting.mp3
flsh ocr invoice.pdf

# 3D generation, texturing, remeshing, and humanoid rigging (GLB)
flsh 3d -m meshy:latest --texture -o chair.glb "A low-poly wooden chair"
flsh 3d -m meshy:latest --rig --rig-model character.glb --remesh --height 1.8 -o rigged.glb
```

Pass `-e 'key=JSON_VALUE'` on any command to forward provider-specific request fields.

### Supported providers

Select any model as `-m <prefix>:<model>`, or pass `--base-url` and `--api-key` for custom OpenAI-compatible servers.

| Provider | Prefix | Environment variable | Capabilities |
|---|---|---|---|
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | Chat, tools, vision, image, video, speech, transcribe, embeddings, decisions |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | Chat, tools, vision, extended thinking, 1M context, prompt caching |
| OpenAI | `openai` | `OPENAI_API_KEY` or `flsh login openai` | Responses & Chat APIs, tools, vision, image, speech, transcribe, realtime voice, embeddings |
| Ollama | `ollama` | none (local) | Chat, tools, vision, embeddings |
| Mistral | `mistral` | `MISTRAL_API_KEY` | Chat, tools, vision, speech, OCR, realtime transcription |
| Google Gemini | `google` | `GEMINI_API_KEY` | Image gen/edit, video, realtime voice, decisions |
| DeepSeek, Groq, Together, Fireworks | `deepseek`, `groq`, `together`, `fireworks` | `<UPPER>_API_KEY` | Chat, tools, reasoning |
| Moonshot, Kimi Code, Z.ai, Venice, Boundless | `moonshot`, `kimi-code`, `zai`, `venice`, `boundless` | `<UPPER>_API_KEY` (`KIMI_CODE_API_KEY`) | Chat, tools, provider media extensions |
| SubQ | `subq` | `SUBQ_API_KEY` | Chat (`subq-savant-*`), typed decisions (`subq-snap-*`) |
| fal | `fal` | `FAL_KEY` | Image gen/edit, text-to-video, image-to-video |
| ElevenLabs | `elevenlabs` | `ELEVENLABS_API_KEY` | Speech synthesis, conversational voice agents |
| Meshy, Tripo | `meshy`, `tripo` | `MESHY_API_KEY`, `TRIPO_API_KEY` | Text/image-to-3D GLB, texturing, remeshing, rigging (Meshy) |

See the [flsh guide](flashmind-cli/GUIDE.md) and [`flashmind-cli/README.md`](flashmind-cli/README.md) for every command, flag, and `config.toml` option.

---

## Rust library quickstart

Flashmind requires **Rust 1.91 or later** (Edition 2024).

### Design model

- **Caller-owned state:** `Agent` holds the provider, `ToolRegistry`, and `AgentLlmConfig`. Your code owns `Conversation` and passes `&mut Conversation` into each turn.
- **Cancel-on-drop streams:** `Agent::start` returns a stream of `AgentEvent` values. Dropping the stream or cancelling its `CancellationToken` aborts in-flight HTTP requests and tool calls.
- **Pause-and-resume interrupts:** a tool can return `ToolResult::Interrupt` with a typed payload (such as `CommandApproval`). The stream emits `AgentEvent::Interrupted` and stops so your application can ask a user or policy engine, record the decision, and continue with `AgentInput::Resume`.
- **Explicit credentials and boundaries:** provider constructors take API keys as arguments instead of reading environment variables implicitly, and file/shell tools share `ProtectedPaths`.

### Minimal streaming agent

This example runs against a local [Ollama](https://ollama.com) server and needs no API key.

1. Pull a model:

   ```sh
   ollama pull llama3.2
   ```

2. Add dependencies to `Cargo.toml`:

   ```toml
   [dependencies]
   anyhow = "1"
   flashmind = "0.7"
   futures = "0.3"
   tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
   ```

3. Stream a turn in `src/main.rs`:

   ```rust
   use flashmind::core::{Agent, CancellationToken, Conversation};
   use flashmind::llm::create_provider;
   use flashmind::types::{AgentEvent, AgentInput, AgentLlmConfig, Provider};
   use futures::StreamExt;

   #[tokio::main]
   async fn main() -> anyhow::Result<()> {
       let provider = create_provider(Provider::Ollama, None)?;
       let mut agent = Agent::builder(provider)
           .llm(AgentLlmConfig::new("ollama:llama3.2".parse()?))
           .build()
           .await;

       let mut conversation = Conversation::new();
       conversation.set_system("Answer briefly.");

       let cancel = CancellationToken::new();
       let stream = agent.start(&mut conversation, cancel, AgentInput::user("Hello!"), None);
       tokio::pin!(stream);

       while let Some(event) = stream.next().await {
           match event {
               AgentEvent::TextDelta(text) => print!("{text}"),
               AgentEvent::ToolStart { name, humanized, .. } => eprintln!("\n[{name}] {humanized}"),
               AgentEvent::Done(_) => println!(),
               AgentEvent::Error(error) => eprintln!("error: {error}"),
               _ => {}
           }
       }
       Ok(())
   }
   ```

Pass `&mut conversation` to `agent.start(...)` again for subsequent turns. Always consume the stream to completion unless you intend to cancel the turn.

---

## Library guide

### Providers, reasoning, and cache routing

Pass credentials explicitly, or connect to any OpenAI-compatible server (vLLM, LiteLLM, SGLang, llama.cpp):

```rust
use flashmind::llm::{OpenAiProvider, create_provider};
use flashmind::types::{AgentLlmConfig, Provider, ReasoningLevel, SessionId};

let key = std::env::var("ANTHROPIC_API_KEY")?;
let anthropic = create_provider(Provider::Anthropic, Some(&key))?;

let local = OpenAiProvider::builder("http://localhost:8000/v1/")
    .name("vllm")
    .build()?;

// Configure reasoning effort and sticky session routing for prompt caches
let llm = AgentLlmConfig::new("anthropic:claude-sonnet-4-6".parse()?)
    .with_reasoning(ReasoningLevel::Medium)
    .with_session_id(SessionId::new());
```

To add a custom model backend, implement [`LlmProvider`](https://docs.rs/flashmind/latest/flashmind/types/trait.LlmProvider.html) (only `complete`, `name`, and `provider` are required).

### Write a custom tool

Implement `Tool` and register it in a `ToolRegistry`:

```rust
use std::sync::Arc;

use async_trait::async_trait;
use flashmind::types::ToolRegistry;
use flashmind::types::tool::{Tool, ToolContext, ToolResult};
use serde_json::json;

struct WeatherTool;

#[async_trait]
impl Tool for WeatherTool {
    fn name(&self) -> &str {
        "get_weather"
    }

    fn description(&self) -> &str {
        "Get current weather for a city."
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let city = ctx.args["city"].as_str().unwrap_or("unknown");
        Ok(ToolResult::success(ctx.tool_call_id, format!("{city}: 20 C, clear")))
    }
}

let mut tools = ToolRegistry::new();
tools.register(Arc::new(WeatherTool));
let mut agent = Agent::builder(provider).tools(tools).build().await;
```

### Built-in tools, protected paths, and command approval

Enable `features = ["tools"]` and compose tools with `ToolBuilder`. File tools enforce `ProtectedPaths`, and shell execution requires a `CommandAllowList`:

```rust
use std::{path::Path, sync::Arc};

use flashmind::tools::{ToolBuilder, protected::ProtectedPaths};

let protected = Arc::new(ProtectedPaths::new(Path::new(".")));
let tools = ToolBuilder::new()
    .file_ops(None, &protected)
    .bash(Vec::new(), &protected, Vec::new(), Some(allowlist.clone()))
    .http()
    .json()
    .time()
    .build();
```

When the model runs a command outside `allowlist`, `BashTool` interrupts the turn with a `CommandApproval` payload instead of blocking on stdin. Approve it and resume with `AgentInput::Resume`:

```rust
use flashmind::core::ConversationEntry;
use flashmind::tools::bash::CommandApproval;
use flashmind::types::{AgentEvent, AgentInput};

// Inside your event loop:
if let AgentEvent::Interrupted { tool_call_id, payload, .. } = event
    && let Some(req) = payload.as_ref().and_then(|p| p.as_any().downcast_ref::<CommandApproval>())
{
    allowlist.add_session_pattern(&req.command);
    conversation.add(ConversationEntry::tool(&tool_call_id, "Approved. Run the command again."));
    // Next call: agent.start(&mut conversation, cancel, AgentInput::Resume, None)
}
```

See [`flashmind/examples/command_approval.rs`](flashmind/examples/command_approval.rs) for a self-contained runnable example.

### Subagents

Enable `subagent` (on by default) with `tools` to let an agent delegate parallel work to child agents and receive completion notifications:

```rust
use std::sync::Arc;

use flashmind::core::subagent::Notifications;
use flashmind::core::AgentManager;
use flashmind::tools::ToolBuilder;

// Allow up to 4 concurrent child agents and a nesting depth of 2
let manager = Arc::new(AgentManager::new(4, 2));
let tools = ToolBuilder::new()
    .subagents(manager.clone(), provider.clone(), Some(llm.clone()))
    .build();

let mut notifications = Notifications::new(manager);
// Between turns, await finished children and inject their replies:
// notifications.finished().await;
// notifications.deliver(&mut conversation);
```

See [`flashmind/examples/subagents.rs`](flashmind/examples/subagents.rs).

### MCP servers in Rust

Enable `features = ["mcp"]` to connect stdio or Streamable HTTP MCP servers and sync newly discovered tools into the agent:

```rust
use std::path::PathBuf;

use flashmind::tools::{ToolBuilder, mcp::McpDiskConfig};

let mcp_config = McpDiskConfig::new(PathBuf::from(".mcp"));
let (tools, sync) = ToolBuilder::new()
    .mcp(mcp_config, None)
    .build_with_sync()
    .await;

// After a turn where mcp_add / mcp_remove may have run:
sync.sync(agent.tools_mut()).await;
```

### Context compaction

`Agent` tracks prompt tokens against the model's context window and automatically summarizes older entries while keeping recent context intact:

```rust
let mut agent = Agent::builder(provider)
    .llm(llm)
    .compact_at_tokens(Some(120_000)) // optional early trigger
    .build()
    .await;
```

Pass `.auto_compact(false)` if your application prefers to handle `AgentEvent::CompactionNeeded` and schedule compaction itself.

### Vector memory and session persistence

Enable `features = ["memory"]` for hybrid vector + full-text search (SQLite with `sqlite-vec` and FTS5 by default, or PostgreSQL with `pgvector` via `memory-postgres`):

```rust
use std::{path::Path, sync::Arc};

use flashmind::memory::{MemoryStore, OllamaEmbedding};

let embedder = Arc::new(OllamaEmbedding::new(None, "nomic-embed-text".into()));
let store = MemoryStore::connect(Path::new("memory.db"), embedder).await?;

store.store("Use 4-space indentation in Rust").meta("scope", "style").await?;

let hits = store
    .search("code formatting")
    .filter("scope", "style")
    .limit(5)
    .await?;
```

For conversation persistence without vector embeddings, enable `session` (`SessionStore::open(dir)` for JSONL files) or `session-sqlite` (`SqliteSessionStore::open(path)` for SQLite).

### Terminal UI (`flashmind-tui`)

Enable `features = ["tui"]` for an append-mode terminal REPL that preserves native terminal scrollback while streaming Markdown, reasoning blocks, and tool progress:

```rust
use flashmind::tui::{Repl, ReplConfig, ReplEvent};

let mut repl = Repl::new(ReplConfig {
    prompt: "agent".into(),
    ..Default::default()
});

while let ReplEvent::UserInput(text, _images) = repl.read_input()? {
    let cancel = CancellationToken::new();
    let stream = agent.start(&mut conversation, cancel.clone(), AgentInput::user(text), None);
    repl.stream_events(&cancel, Box::pin(stream)).await?;
}
```

---

## Feature flags

Default `flashmind` features enable `core`, `llm`, `sqlite`, `subagent`, HTTP/2, compression, and TUI Markdown/clipboard helpers when their modules are active. Add only the modules your application needs:

```toml
flashmind = { version = "0.7", features = ["tools", "memory", "mcp"] }
```

| Feature | Enables |
|---|---|
| `core` *(default)* | `flashmind::core`: `Agent`, `Conversation`, streaming, compaction |
| `llm` *(default)* | `flashmind::llm`: providers, streaming codecs, media, voice |
| `tools` | `flashmind::tools`: file, shell, web, JSON, SQLite, and subagent tools |
| `mcp` | Model Context Protocol client and dynamic tool sync (implies `tools`) |
| `lsp`, `js` | Language server diagnostics/navigation and sandboxed JS tool (imply `tools`) |
| `memory` | `flashmind::memory`: SQLite `sqlite-vec` + FTS5 store and HTTP embedders |
| `memory-postgres` | PostgreSQL `pgvector` backend for `MemoryStore` |
| `session`, `session-sqlite` | JSONL or SQLite conversation history without vector storage |
| `gmail`, `google-calendar`, `google-contacts` | Google Workspace OAuth and tools |
| `outlook`, `caldav` | Microsoft Graph mail/calendar and CalDAV calendar tools |
| `github`, `slack`, `composio` | GitHub, Slack, and Composio integrations |
| `prompts`, `skills`, `cron`, `tui` | Re-exports `flashmind::prompts`, `skills`, `cron`, or `tui` |
| `full` | Every module and tool integration above except `memory-postgres` |

Additional tool integrations (`postgres`, `mysql`, `clickhouse`, `redis`, `docker`, `kubernetes`, `ssh`, `cloudflare`, `messaging`, `plot`) are included in `full`, or selectable individually by depending on [`flashmind-tools`](flashmind-tools/README.md). For minimal builds, set `default-features = false` and pick individual features (see [`flashmind/README.md`](flashmind/README.md)).

---

## Architecture

Dependencies point strictly downward toward `flashmind-types`. `Agent` depends on the `LlmProvider` and `Tool` traits rather than concrete providers or transports.

```mermaid
flowchart TD
    cli["flashmind-cli (flsh binary)"] --> core
    cli --> llm
    cli --> tools
    cli --> memory
    cli --> tui
    cli --> skills
    cli --> prompts
    facade["flashmind (public facade)"] --> core
    facade --> llm
    facade --> tools
    facade --> memory
    facade --> tui
    facade --> skills
    facade --> cron
    facade --> prompts
    core["flashmind-core (agent loop, compaction, subagents)"] --> types
    llm["flashmind-llm (model, media, and voice providers)"] --> types
    tools["flashmind-tools (built-in tools, OAuth, MCP, LSP)"] --> types
    memory["flashmind-memory (vector memory and session stores)"] --> types
    tui["flashmind-tui (append-mode REPL and widgets)"] --> types
    skills["flashmind-skills (SKILL.md discovery and loader)"] --> types
    cron["flashmind-cron (POSIX, one-shot, and on-wake scheduler)"] --> types
    prompts["flashmind-prompts (workspace instruction discovery)"]
    types["flashmind-types (shared traits, messages, events)"]
```

| Crate | Role |
|---|---|
| [`flashmind`](flashmind) | Public facade re-exporting workspace libraries under feature flags |
| [`flashmind-types`](flashmind-types) | Shared traits (`LlmProvider`, `Tool`, `CommandAllowList`), messages, usage, and events |
| [`flashmind-core`](flashmind-core) | `Agent` turn loop, `Conversation` IR, automatic compaction, and `AgentManager` subagents |
| [`flashmind-llm`](flashmind-llm) | Streaming LLM providers, image/video/3D/OCR/speech clients, and realtime voice sessions |
| [`flashmind-tools`](flashmind-tools) | 70+ built-in tools, `ProtectedPaths`, OAuth token refresh, MCP client, and LSP client |
| [`flashmind-memory`](flashmind-memory) | Hybrid vector + keyword memory (SQLite, PostgreSQL) and JSONL/SQLite session stores |
| [`flashmind-tui`](flashmind-tui) | Append-mode terminal REPL, Markdown stream renderer, and interactive pickers |
| [`flashmind-skills`](flashmind-skills) | `SKILL.md` directory discovery and `SkillLoadTool` |
| [`flashmind-cron`](flashmind-cron) | Recurring cron, one-shot, and on-wake job scheduler with pluggable TOML storage |
| [`flashmind-prompts`](flashmind-prompts) | Zero-dependency `AGENTS.md` and `CLAUDE.md` workspace discovery helper |
| [`flashmind-cli`](flashmind-cli) | The `flsh` terminal agent, ACP server, and multimodal CLI |

---

## Examples

Runnable examples live in [`flashmind/examples`](flashmind/examples).

No model or API key required:

```sh
cargo run -p flashmind --example custom_tool
cargo run -p flashmind --example streaming
cargo run -p flashmind --example command_approval --features tools
cargo run -p flashmind --example widgets --features tui
```

Local Ollama (`MODEL=qwen3:8b` overrides the default model):

```sh
cargo run -p flashmind --example ollama
cargo run -p flashmind --example subagents --features tools
cargo run -p flashmind --example mcp --features mcp,tui
cargo run -p flashmind --example tui_repl --features tui
cargo run -p flashmind --example embedding_calculator --features memory
```

Provider API examples (`openai_compat`, `list_models`, `image_gen`, `image_edit`, `video_gen`, `jev`, `composio`) are in [`flashmind/examples`](flashmind/examples).

---

## Development

Root Cargo commands default to `flashmind-cli`. Pass `-p <crate>` or `--workspace` to target libraries.

```sh
cargo run                                          # run flsh from source
cargo fmt --all                                    # format workspace
python3 scripts/check-dependency-features.py       # verify workspace feature wiring
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

On Linux, building `flashmind-tools` with the `plot` feature (or `--all-features` / `full`) requires Fontconfig and FreeType headers (`libfontconfig1-dev` and `libfreetype-dev` on Debian/Ubuntu).

[`benchmarks/`](benchmarks/README.md) runs `flsh` against Terminal-Bench evaluation tasks.

Keep API keys in environment variables or a secret manager, never in committed files.

## License

[MPL-2.0](LICENSE)
