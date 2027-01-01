# flsh

Terminal chat and coding agent built with Flashmind.

```sh
curl -fsSL https://releases.flashmind.com/flashmind/cli/install.sh | sh
flsh
```

A smaller build can omit ACP, ChatGPT plan login, native clipboard access,
Mistral realtime transcription, Markdown rendering, HTTP compression, HTTP/2,
and self-update:

```sh
cargo install --path flashmind-cli --no-default-features
```

Enable individual features with `--features acp,openai-login,clipboard,mistral-realtime,markdown,http-compression,http2,request-compression,self-update`.
`--features full` enables every optional component.

Session storage uses JSONL. The CLI has no SQLite backend or importer.

Use `flsh --help` for commands and options. Load provider credentials through
the setup flow or environment variables, and keep them out of source control.

All available tools are enabled by default. Pass `--tools` with a
comma-separated list to choose a subset, or `--tools all` for the full set.
`flsh tools` lists the names. `flsh resume --tools read,exec` limits a resumed
session.

See the [flsh guide](GUIDE.md) for setup, commands, and examples.

`/undo` removes the last user message and its replies from the conversation.
`/retry` removes that exchange and sends the user message again, with optional
extra instructions. Both leave project files untouched.

Streamed text and reasoning target 400 characters per second. Set
`stream_chars_per_second` in `config.toml` to change the rate, or `0` for unlimited.
Completed commands keep their command and output tail visible until the next
tool, thinking block, or reply. `tool_display_interval_ms` sets the target minimum
display time (default 500 ms, `0` disables the delay).
Pacing is skipped when the display falls behind or a stream ends, so tools and
model requests never wait for display timers.

The `lsp` tool supports Rust, TypeScript/JavaScript, Python, Go, and C/C++ using
installed `rust-analyzer`, `typescript-language-server`, `pyright-langserver`,
`gopls`, and `clangd`. Writes and edits include diagnostics when a server is
available. After the first report for a file, only new diagnostics are listed and
unchanged ones are counted. Use `lsp` with `operation = "diagnostics"` for the
full list. The `rename` tool previews a symbol rename across the workspace and
writes it only when called again with the preview's plan ID.
Override a server in `config.toml`, or disable it:

```toml
[lsp.typescript]
command = ["typescript-language-server", "--stdio"]

[lsp.cpp]
disabled = true
```

Custom personas can be imported from Markdown files directly inside
`.claude/agents/` or `.agents/`, in your home directory or any project ancestor.
`CLAUDE_CONFIG_DIR` overrides the user Claude directory. For example,
`.agents/reviewer.md`:

```markdown
---
name: reviewer
description: Reviews code and explains concrete problems.
model: inherit
---
You are a careful code reviewer. Keep feedback brief and actionable.
```

Invoke `/reviewer` to switch the current session's persona, or `/reviewer review
this change` to switch and send a message. This imports the personality, not
Claude's subagent execution behavior. Project files override user files;
`.agents` wins within a scope; saved Flashmind JSON personas override imports.
Imported files are never changed by `/agents delete`.

`model` accepts `inherit`, a full Claude model ID, or `provider:model`.
Claude aliases such as `sonnet` keep the current model and display a notice.
Ask the agent to "spawn a reviewer to review this change" to use a persona in
an independent background worker. The `delegate` tool lists available personas
and accepts `persona: "reviewer"`; `name` remains the worker's optional label.
Workers use the persona's prompt and default model/reasoning. An explicit
`model` overrides the persona model; subagent models must use the current
provider. `persona` and `system_prompt` cannot be combined.
With `read_only: true`, a worker gets only `read`, `find`, and `lsp`.

Other frontmatter settings, including tools, permissions, and hooks, are not
applied and are reported when switching personas or spawning workers.

Run a typed decision with `flsh decide [-m MODEL] [FILE]`. The request is JSON
read from the file or stdin, and the response is JSON on stdout. Pass an
OpenRouter model (default `jev-latest`) or a prefixed native model such as
`subq:subq-snap-1.2`, `openai:gpt-6-luna`, or `gemini:gemini-decision-1`. See
the [request example](skills/jev/SKILL.md).

## MCP servers

`flsh` uses the workspace's `rmcp` client to connect to local stdio MCP servers
and remote Streamable HTTP servers. Manage them with `flsh mcp`:

```bash
flsh mcp add example --env EXAMPLE_SETTING=value -- /path/to/mcp-server --stdio
flsh mcp list
flsh mcp remove example
```

Everything after the server name and `--env` flags is the command and its
arguments. `flsh mcp list` shows environment variable names, not values.

The commands edit the `config.toml` in the flsh configuration directory, which
you can also change by hand:

```toml
[[mcp_servers]]
name = "example"
command = "/path/to/mcp-server"
args = ["--stdio"]
env = { EXAMPLE_SETTING = "value" }
```

### Remote servers

```bash
flsh mcp add fastmail --url https://api.fastmail.com/mcp
flsh mcp login fastmail
```

`flsh mcp login` signs in with OAuth: it prints a URL to open in a browser and
waits for the browser to return to a local address. When the browser runs on
another machine, that last page fails to load; paste its address into the
terminal instead. The sign-in is saved under `mcp/` in the flsh data directory
and refreshed as needed. `flsh mcp logout <name>` forgets it.

A remote server's entry takes `url` instead of `command`, plus optional
`client_id` for servers without dynamic client registration and `scopes` to
request specific OAuth scopes. Without a working sign-in, sessions fail to
open and name the `flsh mcp login` command to run.

### Sessions

Each session starts its own processes in its working directory, inherits the
process environment, and applies the supplied environment overrides. Commands
and arguments are passed literally, without a shell. Keep credentials out of
checked-in configuration. Only configure servers you trust to execute locally.

ACP clients can supply stdio `mcpServers` in `session/new`, `session/resume`,
and `session/load`. These are added to the configured servers for that session
only and are never saved. Resuming or loading after disconnect requires sending
them again. An already active session accepts the same server list; changing it
requires a new connection. ACP clients cannot supply HTTP, SSE or ACP MCP
servers; remote servers come from the configuration.

Tools are discovered before opening succeeds, including all discovery pages,
and exposed directly as `mcp__<server>__<tool>`. Server and tool names accept
ASCII letters, digits, underscores and hyphens; full names must fit 64 bytes.
Duplicate names, startup failures and discovery failures fail session opening.
Server errors become tool failures. Initialization and discovery each allow
30 seconds per server; calls allow five minutes and are never automatically
retried. A timed-out call may already have completed its side effects.
Session shutdown closes connections and reaps the child processes.
