# Changelog

## Unreleased

### Added

- `flsh tools` lists the tools a session gets, MCP tools included.
- `--tools` also works after a command, such as `flsh resume --tools read,exec`.
- `flsh image edit --edit-box` locks untouched pixels outside `0..1000`
  `ymin,xmin,ymax,xmax` regions on the first input image, and `image_edit` and
  `generate_image` accept the full image options and local file paths.

### Changed

- `/model` suggestions with the same date are in the order of their names.

### Fixed

- fal model lists keep their prices when fal limits the request rate or has no
  price for one of the models.
- `/autocompact` no longer breaks a `config.toml` that spells its setting the
  other way (`enable` or `enabled`).

## 0.8.1 - 2026-12-29

### Changed

- `--prompt` with a command, such as `flsh -p "..." resume`, is an error. The
  command ignored the prompt before.
- `grep` and `find` skip protected files.
- Files in an ignored folder named `secret`, `secrets`, `credential` or
  `credentials`, with or without a leading dot, are protected.
- Restricted MCP tools always ask first.

### Fixed

- `flsh setup` changes only its own settings and keeps the comments and other
  settings in `config.toml`.
- `flsh setup` no longer saves `OPENAI_BASE_URL` and `OLLAMA_URL` from the
  environment, and `--api-key` is saved for the provider you select.
- ChatGPT sign-in keeps a `config.toml` that is a link.
- Images pasted for a model without vision go to a private temporary folder,
  and flsh says when it cannot save them.
- `vision_model` describes images for a model without vision.
- `flsh -p` shows no cost when a subagent used a model whose price it does not
  know. It used the price of the main model before.
- `/compact` counts in the session cost.
- A failed `flsh -p` run stops its MCP servers and prints how to resume it.
- `flsh -p` and editor sessions follow the project instructions of a worktree
  after they switch to it.
- In editor sessions, `@` mentions, `/export` and `/status` use the current
  worktree.
- In editor sessions, `/autocompact` stays in force after a model or config
  change.
- An editor session opens within about 30 seconds when the model server does
  not answer. It could take four minutes before.
- Headings, `#42` and script comments in a prompt no longer start a content
  search.
- Lines and wide tables in a resumed session fit the window.
- Strikethrough text no longer blinks.
- Claude models have their own prices and context windows. Claude 4.6 and later
  use 1M tokens, so automatic compaction starts later.
- The cost of a Claude model counts one-hour cache writes at their own price,
  and Claude Haiku 5.5 prompts over 100,000 tokens at the higher prices.
- `firecrawl_parse` does not upload protected files, and `lsp` does not quote
  them.
- After a switch to a model whose context window is unknown, flsh no longer
  keeps the window of the model before.
- A summary made because the context was full counts in the session cost.
- A byte order mark at the start of a model's reply no longer crashes flsh.
- After a broken stream, OpenAI-compatible and Ollama models retry on a new
  connection.
- Images and PDFs from an MCP tool reach the model.
- An MCP server that never answers stops after 30 seconds.
- The input bar stays on the screen while flsh switches models or agents and
  while it enriches an agent's prompt, which Esc now stops.
- `flsh decide`, `flsh transcribe`, `flsh setup` and `flsh models --providers`
  use the `url` of `[providers.openrouter]`. They sent the key to
  openrouter.ai before.

## 0.8.0 - 2026-12-28

### Added

- `[[command_rules]]` in `config.toml` allow, ask about or deny shell commands
  by their first words.
- `required` for an MCP server, to stop when it does not start.
- A notification when a turn ends, or a command waits for your answer, while
  the terminal is not focused. `notifications = false` turns it off.
- `--json` output starts with a line that names the session.
- Unknown settings in `config.toml` are named at startup.
- Subagents follow the project's `AGENTS.md` and `CLAUDE.md` files.

### Changed

- Shell commands that the model runs do not get your provider keys. Set
  `shell_api_keys = true` to pass them on. Configured keys are redacted from
  command output, and the file tools cannot open `config.toml` or saved
  sign-ins.
- MCP servers start in parallel, and one that fails no longer ends the session.
- Compaction keeps your recent messages word for word, and summarizes a very
  long history in parts instead of dropping its oldest entries.
- flsh compacts before a request that would not fit. After a switch to a
  smaller model, the previous model writes the summary.
- Interactive sessions wait for the network to come back. Editor sessions stop
  waiting after about 30 minutes.
- A message sent during a retry wait is delivered at once.
- A tool result is limited to 64 KiB. Its start and end are kept, and the full
  output is saved to a file.
- A command that moves to the background shows its output so far.
- `/undo` gives your message back for editing.
- An `AGENTS.md` or `CLAUDE.md` file over 32 KiB is cut, with a note to read
  the rest.

### Fixed

- Losing the network no longer removes attachments from the conversation.
- Compaction no longer drops the previous summary.
- flsh saves `config.toml` readable only by you, and a failed save no longer
  empties it.
- `flsh setup` no longer saves keys that come from the environment.
- Dangerous commands are found inside control flow and substitutions, and no
  longer in quoted text.
- Interactive chat no longer sends project instructions twice.
- An MCP server that is down is no longer reported as needing a sign-in.
- A file that is not an image no longer enters the conversation as one.

## 0.4.17 - 2026-12-19

### Added

- Coding agents can use `js` to chain tool calls and filter large results in
  one turn. Each call uses the existing tool permissions. Scripts run in Boa
  without Node.js.

## 0.4.16 - 2026-12-18

### Added

- Large MCP tool sets load on demand. When a session's MCP servers bring
  more than 15 tools or about 10k tokens of schemas, the model sees their
  names grouped by server and loads the ones it needs with the new
  `tool_search` tool. On Claude 4.5 and later the unused schemas stay out
  of context. MCP server instructions are now included in the system prompt.
- Firecrawl tools follow the v2 API and add the v2 tools that were missing.

### Fixed

- A running command shows its latest output lines in the chat view instead
  of only its header until it finishes.

## 0.4.15 - 2026-12-15

### Added

- `flsh acp` sessions pick up changes to `config.toml` while they run, so a
  new model, key or MCP server applies without restarting the client.

### Fixed

- MCP servers that answer with protocol version 2026-01-26, such as
  Fastmail's, connect again instead of failing with "no compatible protocol
  version".

## 0.4.14 - 2026-12-14

### Added

- `flsh models --output text` filters the model listing to text-only models,
  excluding image, video, audio and 3D generation models.

### Fixed

- OpenRouter model listings now read tool-calling support from each catalog
  entry's `supported_parameters` instead of assuming every model supports tools.
- Processes a command leaves running, such as `./job.sh > out 2>&1 &`, now
  show up as background tasks that can be checked and stopped, on Linux and
  macOS. Before, they kept running untracked.

## 0.4.13 - 2026-12-09

### Fixed

- ACP clients now receive a tool call's arguments as `rawInput` while it runs,
  not only when a session is replayed, so they can show what a call does (for
  example an MCP tool's command) as soon as it starts.

## 0.4.12 - 2026-12-06

### Fixed

- ACP subagent cards now emit an `in_progress` status update and reset streamed
  output when a completed subagent resumes on a follow-up `communicate` turn.

## 0.4.11 - 2026-12-05

### Added

- OpenRouter routing (`[openrouter.routing]` and `[settings."<model>".routing]`)
  now supports `only` to whitelist upstream providers, including vendor
  wildcards such as `openrouter:anthropic/*`.
- `flsh models --providers <MODEL>` (with optional `--json`) lists the upstream
  OpenRouter endpoints serving a model along with their tags, quantizations and
  prices.

### Fixed

- Anthropic prompt caching now places an explicit rolling breakpoint on the last
  cacheable message instead of relying on top-level `cache_control` alongside
  explicit breakpoints, fixing cache misses on OpenRouter's Amazon Bedrock
  upstream across both Chat Completions and native Messages requests.

## 0.4.10 - 2026-12-05

### Added

- `read` takes a `ranges` list to read several ranges or files in one call,
  and accepts `file_path`, `offset` and `limit`.
- `edit` takes an `edits` list applied all or nothing, and `replace_all`.
- `find` has a `dir` mode, honors `max_results` in files mode, and its
  content search takes context lines, `include` globs, `output` = `files` or
  `count`, and `include_ignored`.
- `worktree` has a `remove` action, and `create` checks out an existing
  branch.
- `exec` asks for `confirmed: true` before force pushes, `pkill`/`killall`,
  repository and cloud deletes, `terraform destroy` and recursive deletes
  outside the working directory.
- `agent_status` shows tool calls, the last tool and idle time.
- Each session `usage_log` entry lists its requests with the upstream
  provider, billed model, prompt tokens and cached tokens.

### Changed

- Prompt caching is chosen per model family on OpenRouter: Anthropic also
  caches the start of the latest turn, Gemini 2.5 and 3 get a system prompt
  breakpoint, OpenAI and the Responses API get `prompt_cache_key`. Later
  system notes go to Gemini as user text so they do not break its cache.
- A timed out command returns what it printed before it was killed.
- When `exec` leaves lines out, it says how many and saves the full output to
  a file. `process` status and wait return only new output.
- MCP tool results are capped at 32 KiB; the rest is saved to a file.
- `delegate` warns when the subagent model costs over 3x the parent's.
- One language server runs at a time and stops after two idle minutes.
- `skill_load` also finds Beep's skills and lists names when one is missing.
- `bash` and `command` are accepted as names for `exec`.

### Fixed

- `read` with a line range and `show_lines` no longer fails.
- `exec` and `worktree` recover when the working directory was removed.
- ACP resume restores the session's working directory and reports subagents
  that were lost.
- `lsp` finds a symbol by name when the given line is off.

## 0.4.9 - 2026-12-05

### Added

- `[openrouter.model_quantizations]` in `config.toml` now accepts OpenRouter
  vendor wildcards such as `"openai/*" = ["unknown"]` (matching `~vendor/...`
  aliases too). Exact model entries still take precedence over wildcards.
- Each delegated subagent writes its own session file next to its parent so
  running and completed subagent conversations can be opened directly.

## 0.4.8 - 2026-12-05

### Changed

- The skill list in the system prompt is about half the size. Each skill
  gets a short description and no file path, skills past a size budget are
  listed by name only, and always-on skills are no longer listed twice.
  `skill_load` now says the skill's folder.

### Added

- `hidden_skills` in `config.toml` leaves skills out of that list, by name or
  by folder. They can still be loaded by name.

## 0.4.7 - 2026-12-05

### Changed

- Subagents no longer hold up a turn. The `agent_wait` tool is gone: the
  main agent ends its turn and is woken with each subagent's result, so your
  messages and steers go through while subagents run.

### Fixed

- `flsh -p` waits for the subagents it started and answers with their
  results, instead of exiting while they still run.

## 0.4.6 - 2026-12-04

### Fixed

- In `flsh acp`, a subagent that finishes, fails or is cancelled while the
  main agent is idle now wakes it, so the result is handled right away instead
  of waiting for your next message. Stopping a turn does not start a new one.
- When a provider keeps cutting off a long response after minutes of thinking
  with no output, the retry no longer resends the same request. After two
  such drops it lowers the thinking level one step for the rest of the turn
  and asks the model to work in smaller steps.

## 0.4.5 - 2026-12-04

### Performance

- Long sessions use far less memory. `flsh acp` and the terminal keep only
  the current context in memory and read older history from the session file
  when needed. Resuming a session with a long history peaked at about 2.4 GB
  before and now stays under 30 MB.
- Saving a session appends the new lines instead of rereading and rewriting
  every session in the folder, so turns with many tool calls run about three
  times faster.

### Changed

- Scrolling up in the terminal loads older messages from the session file.
  The separate display log is no longer written; `flsh prune` removes old ones.

## 0.4.4 - 2026-12-04

### Fixed

- A subagent's progress now shows while the parent is idle. Before, its card
  only appeared and updated while the parent was replying, so a running
  subagent looked stuck until the next message.

## 0.4.3 - 2026-12-04

### Fixed

- A model picked while a call is running now takes over when that call
  breaks and is retried, instead of only from the next turn. The retry says
  which model it uses.

## 0.4.2 - 2026-12-04

### Fixed

- Retries after a broken model stream now reach ACP clients such as Beep as
  status lines that name the provider's error, for example "LLM provider
  stream error (502): Network connection lost. Retrying in 2s (1/10)."
  Before, the client only showed thinking until the retries ran out.
- A retry after a broken stream opens a new connection instead of reusing a
  pooled one.

## 0.4.1 - 2026-12-04

### Fixed

- OpenRouter requests with reasoning off (including context compaction) now
  send `reasoning.enabled = false` so default-on reasoning models do not spend
  the output token budget on thinking and return an empty summary. Endpoints
  where reasoning is mandatory fall back automatically and are remembered for
  the session.
- Empty compaction responses now log the finish reason, reasoning length, and
  token usage.

## 0.4.0 - 2026-12-03

### Changed

- Sessions and subagents in the same directory now share the provider's
  prompt cache. Requests carry a key derived from the working directory, so
  OpenRouter and OpenAI-style providers route them to the same backend.
  OpenRouter's Sessions view now groups requests by directory, not by session.
- The date and git branch moved to the end of the system prompt, so a new
  session reuses the cached tools and instructions of the last one.
- On Anthropic models, direct or through OpenRouter, tools and the system
  prompt are cached for one hour instead of five minutes.
- Periodic reminders stay in the conversation instead of being moved or
  removed, so each request extends the previous one and reads it from cache.

## 0.3.23 - 2026-12-03

### Added

- `--prompt -` reads the one-shot prompt from stdin, so it stays out of the
  process list.
- `process` gains `action=wait` to block until a background job finishes, up
  to `timeout_secs`.
- `final_check = true` in config adds a self-check turn to one-shot runs.

### Changed

- One-shot runs keep background processes running after `flsh` exits, so a
  service started for the task stays up. Their output goes to a log file.
- In one-shot runs, a foreground command still running after 90 s moves to
  the background unless it sets `timeout_secs`.
- One-shot runs tell the model when a background job ends, with its status
  and last output lines, and ask once about jobs still running when it
  answers. The system prompt gains rules for working without a user.

## 0.3.22 - 2026-12-03

### Added

- SubQ provider support: set `SUBQ_API_KEY` (or `providers.subq.api_key` /
  `subq_api_key`) and select `subq:subq-savant-1.4` or `subq:subq-savant-latest`
  for chat, and `subq:subq-snap-1.2` in `flsh decide` and the `decision` tool.
- `flsh decide` also accepts `openai:` and `gemini:` model prefixes for native
  decision endpoints.

### Fixed

- Bound `exec` command output in memory while preserving secret redaction across
  cut lines, and coalesce live ACP tool output updates to at most once per
  100 ms, flushing held output before job events and on turn errors.

## 0.3.21 - 2026-12-01

### Changed

- LLM summary compaction records a checkpoint in the session history instead of
  dropping earlier turns, so `flsh acp` (`session/load`), `/export`, and
  transcript readers keep the full conversation across compactions.

### Fixed

- Cancelling a subagent drops queued follow-up messages so terminated subagents
  do not restart on pending messages.
- Collapsed tool output stays visible in the terminal transcript.

## 0.3.20 - 2026-11-24

### Added

- `flsh acp` offers installed skills as slash commands: `/name [request]`
  loads the skill and runs it, as in the terminal.
- `flsh acp` answers `/status` (also `/session`), `/context`, `/export [path]`,
  `/rename` (also `/name`), `/autocompact [on|off|<tokens>]`, `/skills`,
  `/tools` and `/help` without calling the model.

## 0.3.19 - 2026-11-24

### Changed

- Raise default stream timeouts to 600s before output starts and 180s once
  output starts, and to 1200s and 600s for Gemini models. Reasoning chunks keep
  resetting the startup window until answer or tool output begins.

### Fixed

- Compaction resets its 600s (1200s for Gemini) timeout whenever reasoning or
  summary chunks arrive instead of failing after a fixed wall-clock limit, and
  no longer suppresses reasoning deltas on OpenRouter when reasoning is off.
- Apply stream liveness timeouts without a 120s total request cap across
  Anthropic, OpenAI, OpenAI Responses, Mistral, Ollama, and OpenRouter native
  endpoints.

## 0.3.18 - 2026-11-23

### Fixed

- ACP and CLI sessions save accepted input, completed model responses and tool
  results as they arrive. Restarting during a later request preserves that work.
- Session save errors are reported, and a second writer cannot overwrite an
  active session.
- Session usage records attribute billed costs to the model that handled each
  request.

## 0.3.17 - 2026-11-22

### Added

- ACP clients can start, load or resume a session with
  `_meta.flsh.subagents: false` to leave out flsh's subagent tools.

## 0.3.16 - 2026-11-22

### Added

- Override OpenRouter routing per model in
  `[settings."openrouter:example/model".routing]`. Omitted fields inherit the
  global settings; empty lists clear inherited filters.

### Changed

- Highlighted user input no longer includes a `You` label.

## 0.3.15 - 2026-11-21

### Changed

- The terminal keeps commands on one row and opens failed calls automatically.
  Edits show line counts. Press Ctrl+O for tool output.
- The header shows the session title and workspace. Queued follow-ups stay
  beside the input. Press Up to edit the newest one, or F1 for shortcuts.
- The animated pet is now opt-in.

### Fixed

- Starting or finishing a command no longer moves the transcript to make room
  for an activity indicator. Streaming updates share a redraw.

## 0.3.14 - 2026-11-21

### Added

- Each session file records what every turn spent, with its time and model,
  in its header's `usage_log`, so tools can tell when a resumed session's cost
  was spent.

## 0.3.13 - 2026-11-21

### Changed

- `flsh models` lists models newest first, as the interactive model picker
  does, instead of by id.

## 0.3.12 - 2026-11-20

### Added

- Sessions get a short title written by a model from the first prompt, in
  interactive, one-shot and ACP sessions. ACP clients receive it as a
  `session_info_update`.
- `--title-model <MODEL>` and `title_model` in the config choose the model that
  writes titles, or `off`. Without either, the session's model writes them.

### Fixed

- Resuming a session no longer clears its saved title on the first turn.

## 0.3.11 - 2026-11-20

### Added

- `--log-all-tools <FILE>` appends every tool call to a file as a JSON line
  before it runs.
- Musl builds for Alpine and other musl Linux systems. The install script and
  `flsh update` pick them automatically.

## 0.3.10 - 2026-11-19

### Added

- `VENICE_API_KEY`, `GROQ_API_KEY`, `TOGETHER_API_KEY`, `FIREWORKS_API_KEY` and
  `DEEPSEEK_API_KEY` select those providers without a config entry.
- A Docker image at `ghcr.io/flashmind-labs/flsh`.

## 0.3.9 - 2026-11-18

### Changed

- Updated dependencies, including the Agent Client Protocol SDK 5.4, rmcp 3.11
  and jsonwebtoken 12.

## 0.3.8 - 2026-11-18

### Changed

- Provider API key environment variables, such as `OPENROUTER_API_KEY`, now
  take precedence over keys in `config.toml`. They are never written to it.

## 0.3.7 - 2026-11-18

### Added

- `flsh mcp add`, `flsh mcp list` and `flsh mcp remove` manage MCP servers
  in `config.toml`.
- flsh connects to remote MCP servers over Streamable HTTP. `flsh mcp add
  <name> --url <url>` adds one and `flsh mcp login <name>` signs in with OAuth.

## 0.3.6 - 2026-11-17

### Added

- flsh can discover and call tools from stdio MCP servers. ACP clients can
  supply servers per session, and standalone sessions can use servers from
  the CLI configuration.

## 0.3.5 - 2026-11-17

### Fixed

- ACP clients receive delegated agent progress, tool calls, results and completion status.
- Delegated agent replies stay separate from the parent reply.
