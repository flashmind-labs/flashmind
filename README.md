# Flashmind

[![Crates.io](https://img.shields.io/crates/v/flashmind.svg)](https://crates.io/crates/flashmind)
[![Documentation](https://docs.rs/flashmind/badge.svg)](https://docs.rs/flashmind)
[![CI](https://github.com/flashmind-labs/flashmind/actions/workflows/ci.yml/badge.svg)](https://github.com/flashmind-labs/flashmind/actions/workflows/ci.yml)
[![License: MPL-2.0](https://img.shields.io/crates/l/flashmind.svg)](LICENSE)

Flashmind is a Rust framework for AI agents, and `flsh`, a terminal coding agent built on it.

| I want to... | Start here |
|---|---|
| Use an agent in my terminal | [Install flsh](#flsh-the-terminal-agent) |
| Build an agent in Rust | [Library quickstart](#library-quickstart) |

## flsh, the terminal agent

Install on macOS or Linux:

```sh
curl -fsSL https://releases.flashmind.com/flashmind/cli/install.sh | sh
```

Install on Windows, in PowerShell:

```powershell
irm https://releases.flashmind.com/flashmind/cli/install.ps1 | iex
```

Choose a provider and model, then start in your project directory:

```sh
flsh setup
flsh
```

> [!WARNING]
> `flsh` runs shell commands and edits files without asking first. Use `--tools` to
> restrict it, or [run it in Docker](flashmind-cli/GUIDE.md#docker).

What you can do with it:

```sh
flsh -p "Explain this project"                       # one prompt, then exit
flsh resume                                          # continue an earlier session
flsh mcp add example -- /path/to/mcp-server --stdio  # add an MCP server
flsh acp                                             # serve an editor over ACP
flsh image -m 'openrouter:<model>' -o fox.png "A red fox in the snow"
```

There are also commands for video, speech, transcription, OCR and 3D models.
The [flsh guide](flashmind-cli/GUIDE.md) covers them all, with the
[API key for each provider](flashmind-cli/GUIDE.md#providers-and-keys).

## Library quickstart

You need Rust 1.91 or later. This example uses [Ollama](https://ollama.com), so it needs no API key.

1. Get a model: `ollama pull llama3.2`
2. Add the dependencies:

   ```toml
   [dependencies]
   anyhow = "1"
   flashmind = "0.7"
   futures = "0.3"
   tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
   ```

3. Put this in `src/main.rs`, then run `cargo run`:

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
               AgentEvent::Error(error) => eprintln!("{error}"),
               _ => {}
           }
       }
       Ok(())
   }
   ```

Your code owns the `Conversation`. Pass the same one to `start` again for the next turn.
Read the stream to its end: dropping it cancels the turn.

## What the library includes

- **Providers:** OpenRouter, Anthropic, OpenAI, Mistral, Ollama, and any OpenAI-compatible server.
- **Tools:** files, shell, web, databases, Docker, Kubernetes, SSH, Gmail, GitHub, Slack and more.
- **MCP:** connect to Model Context Protocol servers and use their tools.
- **Subagents:** start child agents, give them tasks and exchange messages.
- **Memory:** vector and keyword search in SQLite or PostgreSQL.
- **Compaction:** summarize a long conversation before it fills the context window.

## Library guide

### Choose a provider

Constructors take the key as an argument. They do not read environment variables.

```rust
use flashmind::llm::{OpenAiProvider, create_provider};
use flashmind::types::Provider;

let key = std::env::var("ANTHROPIC_API_KEY")?;
let provider = create_provider(Provider::Anthropic, Some(&key))?;

// vLLM, LiteLLM or another OpenAI-compatible server
let provider = OpenAiProvider::builder("http://localhost:8000/v1/")
    .name("vllm")
    .build()?;
```

Set a model from the same provider with `.llm(AgentLlmConfig::new("provider:model".parse()?))`.
To add a backend, implement [`LlmProvider`](https://docs.rs/flashmind/latest/flashmind/types/trait.LlmProvider.html).

### Add a tool

Implement `Tool` and register it. The model decides when to call it.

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
        Ok(ToolResult::success(ctx.tool_call_id, format!("{city}: sunny, 22°C")))
    }
}

let mut tools = ToolRegistry::new();
tools.register(Arc::new(WeatherTool));
let mut agent = Agent::builder(provider).tools(tools).build().await;
```

### Use the built-in tools

Enable the `tools` feature and select what the agent can use:

```rust
use std::{path::Path, sync::Arc};

use flashmind::tools::{ToolBuilder, protected::ProtectedPaths};

let protected = Arc::new(ProtectedPaths::new(Path::new(".")));
let tools = ToolBuilder::new()
    .file_ops(None, &protected)
    .http()
    .time()
    .build();
```

Shell access needs an explicit allowlist. A command outside it pauses the turn and asks your code
for approval. See the [`command_approval`](flashmind/examples/command_approval.rs) example.

### Follow what the agent does

```rust
match event {
    AgentEvent::TextDelta(text) => print!("{text}"),
    AgentEvent::ToolStart { name, .. } => println!("\n> {name}"),
    AgentEvent::ToolResult { output, .. } => println!("{output}"),
    AgentEvent::Done(_) => println!(),
    AgentEvent::Error(error) => eprintln!("{error}"),
    _ => {}
}
```

### Remember things between conversations

Enable the `memory` feature and run `ollama pull nomic-embed-text`:

```rust
use std::{path::Path, sync::Arc};

use flashmind::memory::{MemoryStore, OllamaEmbedding};

let embedder = Arc::new(OllamaEmbedding::new(None, "nomic-embed-text".into()));
let store = MemoryStore::connect(Path::new("memory.db"), embedder).await?;

store.store("The user prefers dark mode").meta("scope", "preferences").await?;

let results = store
    .search("editor theme")
    .filter("scope", "preferences")
    .limit(5)
    .await?;
```

### Keep a session on one upstream provider

Give each conversation a `SessionId` and reuse it when you resume. OpenRouter uses it for
[sticky routing](https://openrouter.ai/docs/guides/best-practices/prompt-caching#provider-sticky-routing),
which helps prompt caching. An explicit provider `order` overrides it.

```rust
use flashmind::types::{AgentLlmConfig, SessionId};

let llm = AgentLlmConfig::new("openrouter:example/model".parse()?)
    .with_session_id(SessionId::new());
```

## Features

The default features include the agent runtime and the providers. Add what you need:

```toml
flashmind = { version = "0.7", features = ["tools", "memory", "mcp"] }
```

| Feature | Adds |
|---|---|
| `tools` | Built-in file, shell and web tools |
| `mcp` | MCP client and server management |
| `memory`, `memory-postgres` | Vector memory in SQLite or PostgreSQL |
| `session`, `session-sqlite` | Saved conversations in JSONL or SQLite |
| `gmail`, `google-calendar`, `google-contacts`, `outlook`, `caldav` | Mail, calendars and contacts |
| `github`, `slack`, `composio` | Other services |
| `lsp`, `js` | Language servers and a JavaScript tool |
| `prompts`, `skills`, `cron`, `tui`, `tailscale` | The crate of the same name |
| `full` | All of the above except `memory-postgres` |

Database, Docker, Kubernetes, SSH, Cloudflare and messaging tools come with `full`. To select them
one at a time, depend on [`flashmind-tools`](flashmind-tools/README.md) directly.
The [API docs](https://docs.rs/flashmind) describe every feature.

## Examples

These two need no model or API key:

```sh
cargo run -p flashmind --example custom_tool
cargo run -p flashmind --example command_approval --features tools
```

These use a local Ollama model. Set `MODEL` to choose another one:

```sh
cargo run -p flashmind --example ollama
cargo run -p flashmind --example subagents --features tools
cargo run -p flashmind --example mcp --features mcp,tui
cargo run -p flashmind --example tui_repl --features tui
```

See [`flashmind/examples`](flashmind/examples) for images, video, embeddings and more.

## Architecture

```mermaid
flowchart TD
    cli[flashmind-cli: the flsh binary] --> core
    facade[flashmind: public facade] --> core
    core[flashmind-core: agent runtime] --> types
    llm[flashmind-llm: providers] --> types
    tools[flashmind-tools: built-in tools] --> types
    memory[flashmind-memory: memory and sessions] --> types
    types[flashmind-types: shared traits]
    facade --> llm
    facade --> tools
    facade --> memory
```

The runtime depends on traits, not on a provider. Smaller crates cover
[prompts](flashmind-prompts), [skills](flashmind-skills), [scheduling](flashmind-cron),
[terminal UI](flashmind-tui) and [Tailscale](flashmind-tailscale).
Use the `flashmind` facade, or depend on one crate directly.

## Development

Cargo commands at the root build only the CLI. Add `--workspace` or `-p <crate>` for the rest.

```sh
cargo run                              # run flsh from source
cargo fmt --all
cargo clippy -p <crate> -- -D warnings
cargo test -p <crate>
```

The [benchmarks](benchmarks/README.md) run `flsh` on Terminal-Bench tasks.

Keep API keys in environment variables or a secret manager, never in the repository.
If you publish a key, revoke it at the provider.

## License

[MPL-2.0](LICENSE)
