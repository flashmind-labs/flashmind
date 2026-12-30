# flashmind-prompts

Prompt helpers for [Flashmind](https://github.com/flashmind-labs/flashmind) agents.

`build_project_instructions()` tells an agent which `CLAUDE.md` and `AGENTS.md`
files its workspace has, so it can read them.

## Usage

```rust
use std::path::Path;

use flashmind_prompts::build_project_instructions;

let system = format!("Answer briefly.\n\n{}", build_project_instructions(Path::new(".")));
```

Zero dependencies.

## License

MPL-2.0
