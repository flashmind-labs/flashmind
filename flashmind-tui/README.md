# flashmind-tui

Terminal UI primitives for building interactive agent CLIs with [Flashmind](https://github.com/flashmind-labs/flashmind).

Append-mode rendering (preserves scrollback) using ratatui for styling and crossterm for I/O.

## Key Components

- **`Repl`**  -  state-machine REPL: read input, stream agent response
- **`EventRenderer`**  -  renders `AgentEvent` stream into styled terminal lines
- **`TextArea`**  -  multi-line input with Emacs keybindings and word navigation
- **Widgets**  -  `ChoicePicker`, `Dropdown`, `Spinner`

## Usage

```rust
use flashmind_tui::{Repl, ReplConfig, ReplEvent};

let mut repl = Repl::new(ReplConfig::default());

while let ReplEvent::UserInput(text, _images) = repl.read_input()? {
    // ... start agent stream ...
    repl.stream_events(&cancel, Box::pin(stream)).await?;
}
```

## Features

- `markdown`  -  rich markdown rendering (headings, code blocks, tables, lists)

## License

MPL-2.0
