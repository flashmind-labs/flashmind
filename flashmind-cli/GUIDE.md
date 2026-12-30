# flsh guide

`flsh` is a terminal AI assistant and a command-line interface for generating
text and media. Provider availability and supported options depend on the
model you choose.

## Install and set up

On macOS or Linux:

```sh
curl -fsSL https://releases.flashmind.com/flashmind/cli/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://releases.flashmind.com/flashmind/cli/install.ps1 | iex
```

Then run `flsh setup`.

Setup lets you choose a provider and model. You can also supply credentials
through environment variables, such as `OPENROUTER_API_KEY`, `MESHY_API_KEY`,
or `MISTRAL_API_KEY`. A key in the environment outranks `config.toml`, so
`OPENROUTER_API_KEY=... flsh` overrides a configured key for one run. Keep keys
out of source control.

Shell commands that the model runs do not get these provider variables, and
configured keys are replaced with `[REDACTED]` in their output. The file tools
cannot open `config.toml` or saved sign-ins. Set `shell_api_keys = true` in
`config.toml` if your own scripts need the variables. A command can still read
your other files. See [Limit shell commands](#limit-shell-commands).

Run `flsh models` to browse models, or `flsh models openrouter` to filter by
provider. Select a model for a command with `-m provider:model`.

### Docker

In a container, shell commands only see the mounted project:

```sh
docker run -it --rm -v "$PWD:/work" -v flsh:/data -e ANTHROPIC_API_KEY ghcr.io/flashmind-labs/flsh
```

Config, sessions and logs live in the `flsh` volume. The container runs as
UID 1000. Add `--user "$(id -u):$(id -g)"` if yours differs, and use the same
UID every time with a given volume. Use `docker pull` instead of `flsh update`.

## Providers and keys

Set the key, then select a model with `-m prefix:model`.

| Provider | Prefix | Environment variable |
|---|---|---|
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Ollama | `ollama` | none |
| Mistral | `mistral` | `MISTRAL_API_KEY` |
| Moonshot | `moonshot` | `MOONSHOT_API_KEY` |
| Kimi Code | `kimi-code` | `KIMI_CODE_API_KEY` |
| Z.ai | `zai` | `ZAI_API_KEY` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` |
| Groq | `groq` | `GROQ_API_KEY` |
| Together | `together` | `TOGETHER_API_KEY` |
| Fireworks | `fireworks` | `FIREWORKS_API_KEY` |
| Venice | `venice` | `VENICE_API_KEY` |
| Boundless | `boundless` | `BOUNDLESS_API_KEY` |
| SubQ | `subq` | `SUBQ_API_KEY` |
| Google Gemini (images, video, decisions) | `google` | `GEMINI_API_KEY` |
| fal (images, video) | `fal` | `FAL_KEY` |
| ElevenLabs (speech) | `elevenlabs` | `ELEVENLABS_API_KEY` |
| Meshy (3D) | `meshy` | `MESHY_API_KEY` |
| Tripo (3D) | `tripo` | `TRIPO_API_KEY` |

Kimi Code uses your subscription quota, separate from the Moonshot API: create
a Kimi Code API key and run `flsh -m kimi-code:k3`. For SubQ, use
`subq:subq-savant-1.4` or `subq:subq-savant-latest` to chat and
`flsh decide -m subq:subq-snap-1.2` for decisions.

When a provider does not report token prices, flsh can show matching OpenRouter
catalog prices as a labeled reference. They are not used to calculate charges.

### Use a ChatGPT plan

Run `flsh login openai` and open the sign-in link on the same machine. Then
select a model with `flsh -m openai:<model>`. Chat uses the plan while
`[providers.openai.chat_auth]` is present in `config.toml`; the OpenAI API key
remains available for embeddings.

Credentials are stored in `chatgpt.json` in the flsh config directory. To use
another file, change `file` under `[providers.openai.chat_auth]`. Relative paths
resolve from the config directory. Existing inline credentials move to the file
when they are next used.

OpenAI chat uses the Responses API over HTTP streaming when supported.
OpenAI-compatible endpoints and unsupported request options use Chat Completions.

## Chat and coding

Run `flsh` in a project directory for interactive chat, or send one prompt:

```sh
flsh
flsh -p "Explain this project"
flsh -m 'openrouter:<model>' -p "Find the tests for this module"
flsh resume
```

The agent can use tools, including file editing and shell commands. Shell
commands run without approval prompts unless you add
[command rules](#limit-shell-commands). Use `--tools` with a comma-separated list
to restrict the tools available, also with `flsh resume`; `flsh tools` lists
their names. In a session, `/undo` removes the last exchange
from the conversation and puts your message back into the input, and `/retry`
sends it again; neither undoes file changes.
Use `flsh --help` and the interactive `/help` for more options.

Press F1 for keyboard shortcuts. Completed commands and edits stay in the
transcript. Click a result or press Ctrl+O to inspect the output. Failures
open automatically. During a turn, Enter queues a follow-up. With the input
empty, press Up to edit the newest queued message. A follow-up also ends the
wait that a "Retrying in" or "trying again in" notice announces.

A request that gets no connection is first repeated for up to two minutes
without a notice, and a follow-up waits for that to end. Then the session says
that it waits for the network, and keeps trying until the network is back or you
press Esc. The notice names the address, so check it if the network is fine. An
ACP session stops after about 30 minutes. `flsh -p`, subagents, providers on
this machine, and failed TLS connections, such as a bad certificate, give up
after ten retries.

When a turn ends or a command needs your answer while another window has the
focus, flsh sends a desktop notification in Ghostty, iTerm2, Kitty, Warp and
WezTerm, and rings the bell in other terminals. In tmux this needs
`set -g focus-events on`. Set `notifications = false` in `config.toml` to turn it
off.

Add `--json` to `-p` to print each event as one JSON object per line. The first
line is `{"type":"session_started","data":{"session_id":"..."}}`.

Unknown settings in `config.toml` are ignored, and flsh names them at startup.

Use `/model` to switch models, `/status` to inspect the session, and
`/compact` to compress conversation context. `/new` starts a session,
`/resume` switches to an earlier one, and `/export` writes a conversation to
Markdown. Use `/skills` and `/agents` to list available skills and agents.

Auto-compaction also runs before a request when a long message or a switch to a
model with a smaller context window would not fit. Your message is sent as you
wrote it. After such a switch, the previous model writes the summary, and the
new one does it if that fails. A history too long for one summary request is
summarized in up to four parts, with long tool output shortened first; if that
is still not enough, the summary says that the oldest part is missing.

Set `FLASHMIND_AUTOCOMPACT` to fix auto-compaction for one process: `off`, a
percent of the context window such as `70%`, or a token count such as `300000`.
It overrides the config file and per-model rules, and subagents inherit it.

### What the model is told and shown

`AGENTS.md` and `CLAUDE.md` files are read from your global directories and
from every directory between the filesystem root and the working directory.
Subagents get them too, for the directory they start in. Each file is limited
to 32 KiB: the model sees the start and is told to read the rest. It is also
told to look for these files in deeper directories before it changes them. They
are sent again only when the working directory changes, or when `/system` or a
persona replaces the prompt in interactive chat.

A tool result is limited to 64 KiB. A longer one keeps its start and its end,
and names a file with the full output. `read` stops at a line instead and says
where to continue. A `js` script still gets whole results from the tools it
calls.

A command that moves to the background shows what it printed until then. A file
named as a PNG, JPEG, GIF or WebP that is none of them is an error when the
model opens it, and a wrong extension among these four is corrected. After you
stop a turn, the model is told that commands may have partly run.

### Limit shell commands

Command rules in `config.toml` say which commands run, ask you first, or never
run:

```toml
[[command_rules]]
prefix = ["git", "push"]
action = "ask"                 # allow, ask or deny
reason = "shared repository"   # optional

[[command_rules]]
prefix = ["git", "push", "origin"]
action = "allow"
```

A rule matches commands that start with its words. The longest prefix decides,
and `ask` wins over `allow` for the same prefix. A `deny` always wins. In a
command with several parts, such as `a && b`, the strictest part decides. An
empty prefix, `[]`, matches every command, so `ask` with `[]` asks about
everything you did not allow. `allow` covers plain commands only: one with a
redirection, a variable, a wildcard or `$(...)` still asks.

You can allow a command once, for the session, or always for its prefix. The
last one adds a rule to `config.toml`. The question starts on "No". An editor
connected through ACP shows the question itself. PageUp and PageDown scroll a
command that does not fit on the screen. `flsh -p` has nobody to ask, so
it refuses the command and tells the model why. The rules also hold for
subagents. They do not hold for `!` commands, which you type yourself.

Rules read the text of a command. They catch mistakes and are not a security
boundary: a script, or a command written to get around them, can still run
something else. Use a container or a separate user account for a real limit.

### MCP servers

```sh
flsh mcp add notes -- npx example-notes-server
flsh mcp add remote --url https://mcp.example.com/mcp
flsh mcp login remote
flsh mcp list
```

The servers start together with each session. When one fails, flsh says why,
with the last lines of its error output, and goes on without it. Values from the
server's `env`, keys in its `args` and the details of its URL are left out of
the message. To stop
instead, mark the server in `config.toml`:

```toml
[[mcp_servers]]
name = "notes"
command = "npx"
args = ["example-notes-server"]
required = true
```

### Use flsh from an editor or another agent (ACP)

`flsh acp` runs flsh as an [Agent Client Protocol](https://agentclientprotocol.com)
agent on stdin and stdout, for clients that start agents such as `gemini --acp`.
Each session works in the directory the client gives it, with your default
model (or `-m`) and the same tools as interactive chat. Replies, reasoning and
tool calls stream as session updates, and `session/cancel` stops the running
turn. Tools run without asking, so the client gets no permission requests.
Sessions are saved like any other: `session/resume` or `flsh resume` continues
one. Logs go to the log file, never to stdout.

Add custom system instructions with `flsh acp --system "Keep replies concise"`,
or set `system_prompt` in `config.toml`. In ACP, config and launch instructions
are added to the built-in prompt, alongside the usual `AGENTS.md`, `CLAUDE.md`
and skill instructions.
During a session, `/system <text>` appends more instructions to the current
prompt, and `/system` shows it. Each addition is kept when the ACP session resumes.

`initialize` advertises `_meta.steering.supported = true`.
[`_session/steering`](https://github.com/agentclientprotocol/codex-acp/blob/main/docs/steering.md)
accepts `sessionId` and `prompt` content blocks. Active input joins the owning
prompt before a model request, after pending tools and compaction finish;
`injected` acknowledges delivery. Text and images retain their order.
Add `_meta: {"steering":{"idleBehavior":"promptRequired"}}` to return idle
input unconsumed as `promptRequired` with `reason: "noRunningTurn"`.
Without this opt-in, idle steering starts a session-owned turn and returns
`startedNewTurn`; output, usage and failures arrive as session updates.
Unsupported idle behavior or content is rejected. Pending steers are limited
to eight requests and 16 MiB per session.

## Text and media

Replace `<model>` and `<voice>` in the examples with values supported by your
provider. Use `flsh <command> --help` for the available options. Model support
for formats, sizes, references and other options varies by provider.

### Generate text

```sh
flsh text -m 'openrouter:<model>' "Write a short poem"
flsh text -m 'openrouter:<model>' --attach notes.txt "Summarize this file"
cat notes.txt | flsh text -m 'openrouter:<model>'
```

Omit the prompt to read it from standard input. Use `--attach` repeatedly to
attach files, `--system` to set a system prompt, and `--reasoning` to choose an
effort level. For example, `cat notes.txt | flsh text -m 'openrouter:<model>'`
uses the file contents as the prompt.

### Generate an image

```sh
flsh image gen -m 'openrouter:<model>' -o fox.png "A red fox in a snowy forest"
flsh image gen -m 'openrouter:<model>' --aspect-ratio 16:9 --size 1K -o landscape.png "A mountain lake at sunrise"
```

`-o` sets the output path. Use `--aspect-ratio`, `--size`, `--quality` and
`--format` when the model supports them. Use `-n` for multiple images and
repeat `--reference` to supply reference images as paths or URLs. Extra output
files receive numbered names, such as `fox-2.png`. `flsh image` also accepts
the generation options directly, without `gen`.

### Edit an image

Choose an edit-capable model and provide the image and instructions:

```sh
flsh image edit -m 'openrouter:<model>' --image fox.png -o fox-hat.png "Add a blue hat to the fox"
flsh image edit -m 'openrouter:<model>' --image fox.png --image hat.png -o fox-hat.png "Put the hat from the second image on the fox"
```

Repeat `--image` for multiple inputs, with the base image first. Inputs can be
local paths or URLs. `--resolution`, `--aspect-ratio`, `--quality` and
`--format` depend on the model. OpenAI image editing also supports `--mask`
with a PNG: transparent areas mark the parts to edit. The mask must match the
source dimensions.

Editing works with OpenRouter, OpenAI, Google Gemini, fal and Venice:

```sh
flsh image edit -m openrouter:openai/gpt-image-2.6-flare --image reference.webp -o edited.png "Replace the sky with a sunset"
flsh image edit -m openai:gpt-image-2.6-flare --image reference.webp -o edited.png "Replace the sky with a sunset"
flsh image edit -m google:gemini-nano-banana-3 --image reference.webp -o edited.png "Replace the sky with a sunset"
flsh image edit -m fal:fal-ai/flux-2/edit --image reference.webp -o edited.png "Replace the sky with a sunset"
flsh image edit -m venice:qwen-image-2-pro-edit --image reference.webp -o edited.png "Replace the sky with a sunset"
```

### Generate a video

```sh
flsh video -m 'openrouter:<model>' -o waves.mp4 "Waves rolling onto a beach at dusk"
flsh video -m 'openrouter:<model>' --first-frame fox.png --duration 5 --resolution 720p -o fox.mp4 "The fox walks through the snow"
```

Use `--duration` for seconds, `--resolution` and `--aspect-ratio` for output
settings, and `--audio` to request generated audio. `--first-frame` and
`--last-frame` accept an image path or URL. Repeat `--reference` for image
references. Availability depends on the selected model and provider.

Some video models accept a source clip as a generation reference:

```sh
flsh video -m 'openrouter:<model>' --video-reference source.mp4 -o result.mp4 "Create a watercolor version of this scene"
```

Repeat `--video-reference` for additional paths or URLs when supported. This
sends the clip as a reference to a video generation model; results depend on
the model. `flsh` does not have a separate video editor for operations such as
trimming clips or changing a timeline.

### Image and video models by provider

```sh
flsh image gen -m zai:glm-image "A lighthouse at dusk"
flsh image -m google:gemini-nano-banana-3 --aspect-ratio 16:9 "A lighthouse at dusk"
flsh image -m fal:fal-ai/flux-2 --aspect-ratio 16:9 "A lighthouse at dusk"
flsh video -m google:gemini-omni-1.2-flash --duration 5 "Waves at a lighthouse"
flsh video -m fal:fal-ai/veo3.1/lite --duration 6 "Waves at a lighthouse"
flsh video -m openrouter:bytedance/seedance-2.5 --duration 5 --resolution 720p "Waves at dusk"
```

fal has a separate model for each kind of input, such as `.../text-to-video` and
`.../image-to-video`. An option that the model does not have is an error before
the job starts. For fal FLUX.2, use `-e 'image_size="landscape_4_3"'` to select
an output size.

### Speech, transcription and OCR

```sh
flsh voices openrouter
flsh speech -m 'openrouter:<model>' --voice '<voice>' -o speech.mp3 "Hello"
flsh transcribe -m 'openrouter:<model>' --language en audio.mp3
flsh ocr document.pdf
```

```sh
flsh speech -m mistral:voxtral-mini-tts-3-0 --voice voice_478 -o speech.mp3 "Hello"
flsh speech -m 'elevenlabs:<model>' --voice '<voice-id>' -o speech.mp3 "Hello"
flsh speech -m xai:grok-tts --voice eve -o grok.mp3 "Hello"
flsh speech -m alibaba:qwen3-tts-flash --voice Cherry -o qwen.wav "Hello"
flsh speech -m kling:kling-tts --voice oversea_male1 -o kling.mp3 "Hello"
flsh speech -m runway:eleven_v4 --voice Maya -o runway.mp3 "Hello"
flsh speech -m nvidia:nvidia/magpie-tts-multilingual --voice Magpie-Multilingual.EN-US.Aria -o magpie.wav "Hello"
```

Use the first column of `flsh voices <provider>` as the voice ID.
Alibaba and NVIDIA default to WAV. Other providers default to MP3.
Use `--format` to request a supported format. Grok speech requires an xAI
API key. Alibaba speech requires a DashScope API key.

`transcribe --json` prints the provider's full response;
`--timestamps segment,word` requests timings when supported. OCR uses Mistral
and accepts a PDF, image or public URL. Add `--json` for the full OCR response,
or `--image` if a URL points to an image without a recognizable extension.

Image, video and speech commands choose a new output file when `-o` is omitted.
Use `--overwrite` to replace an existing file or `-o -` to write to standard
output. When a text, image, video or speech prompt is omitted, it is read from
standard input. Use `-e 'key=JSON_VALUE'` for a provider-specific request
field; repeat the option for multiple fields:

```sh
flsh image -m 'venice:<model>' -e 'lora_strength=50' -e 'negative_prompt="clouds,rain"' "A landscape"
flsh ocr -e 'table_format="html"' document.pdf
```

### Find a model

`flsh models` prints model IDs, one per line. Filter by provider and feature:

```sh
flsh models openrouter
flsh models -p openrouter -f image-to-video
```

Other features include `chat`, `tools`, `vision`, `image`, `video`, `speech` and
`transcribe`. Results depend on the provider's catalog metadata.

## Generate 3D models

Set `MESHY_API_KEY` or `TRIPO_API_KEY`, then generate a GLB file from a prompt
or reference image:

```sh
flsh 3d -m meshy:latest -o chair.glb "A wooden chair"
flsh 3d -m meshy:latest --image front.png --texture -o character.glb
flsh 3d -m meshy:latest --image front.png --image side.png --image back.png --texture -o character-views.glb
```

Use a clear image of one subject on a plain background. For multiple views,
use matching images of the same subject and pose. Up to four images are
accepted, as local paths or HTTP(S) URLs. Tripo expects front, left, back, then
right. `--texture` adds textures; without it the result is untextured. For
Meshy text-to-3D, texturing creates a separate refine task. Generation consumes
provider credits, and a submitted task can continue after you interrupt flsh.

### Rig a character with Meshy

Generate a textured humanoid and add a skeleton in the same command:

```sh
flsh 3d -m meshy:latest --texture --rig -o rigged.glb "A humanoid in a T-pose, with arms and legs separated"
```

`--texture` generates the textures required by Meshy's rigging API. `--rig`
then submits a separate rigging task and saves the rigged model to the path
given by `-o`. With text input, Meshy first generates a preview and then runs a
refine task for the texture.

To add a skeleton to an existing textured GLB instead, use `--rig-model`:

```sh
flsh 3d -m meshy:latest --rig --rig-model character.glb -o rigged.glb
```

The input can be a local GLB up to 100 MiB or a publicly accessible HTTP(S)
URL. It must be a humanoid with clearly separated limbs, facing the +Z axis.
An A-pose or T-pose works best. The output is a new GLB with the skeleton and
skinning; `flsh` will not overwrite an existing output file.

Meshy's rigging API accepts models with at most 380,000 triangles. Add
`--remesh` for a larger model, and use `--height` to set the character's
approximate height in meters:

```sh
flsh 3d -m meshy:latest --rig --rig-model character.glb --remesh --height 1.8 -o rigged.glb
```

`--remesh` submits a separate task targeting 300,000 triangles; the actual
count can differ. Without `--height`, Meshy uses 1.7 meters. Generation,
texturing, remeshing and rigging are separate tasks that can consume provider
credits. `flsh` prints each task ID as it is submitted; an interrupted task
may continue running on Meshy.

## Shell completion

Run `flsh completions install` to configure your login shell. Add
`--shell zsh`, `bash` or `fish` to configure another shell. Start a new shell
or source its startup file to activate completion. To generate a script
instead, use `flsh completions bash`, `zsh`, or `fish`.

## Sessions and maintenance

```sh
flsh resume --all
flsh resume '<session-id>'
flsh logs yesterday -n 100
flsh logs --follow
flsh clean --days 30 --dry-run
flsh update
```

`resume --all` includes sessions from other directories; pass a session ID to
open one directly. `logs` shows agent logs, with `--follow` for new output.
`clean` removes expired logs and sessions; use `--dry-run` to preview removal. `update`
installs the latest published binary.

`flsh --ephemeral` keeps the conversation and prompt history in memory. The
session cannot be resumed. Model providers and tools may still store data.

### Session files

Sessions are JSONL files with conversation metadata and usage. Message records
use `type`, `uuid`, `parentUuid`, `sessionId`, `timestamp` and `message`,
following Claude Code's envelope structure. A separate `session_metadata` record
stores settings and usage. The message payload is provider independent, so these
files are not interchangeable with Claude Code transcripts. Earlier JSONL files
remain readable and upgrade when changed.
