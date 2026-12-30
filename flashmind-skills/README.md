# flashmind-skills

Skill discovery and loading for [Flashmind](https://github.com/flashmind-labs/flashmind).

Skills are self-contained directories with a `SKILL.md` definition file that extend agent capabilities.

## Usage

```rust
use flashmind_skills::{DiskSkillProvider, SkillProvider};

let provider = DiskSkillProvider::discover(vec![skills_dir]).await?;

for skill in provider.list() {
    println!("{}: {}", skill.meta.name, skill.meta.description.as_deref().unwrap_or_default());
}
```

## SKILL.md Format

```markdown
---
name: deploy
description: Deploy the application
---

Instructions for the agent...
```

## Features

- Auto-discovery from directories
- `SkillLoadTool`, which gives an agent a skill's instructions

## License

MPL-2.0
