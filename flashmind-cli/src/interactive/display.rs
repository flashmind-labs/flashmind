use std::io;
use std::sync::Arc;

use flashmind_core::{Agent, Conversation, EntryKind};
use flashmind_skills::{DiskSkillProvider, SkillProvider};
use flashmind_tui::Repl;
use flashmind_tui::styles::{S_AGENT, S_DIM};
use ratatui::text::{Line, Span};
use tokio::sync::RwLock;

use super::{context_pct, slash_commands};

pub(super) fn tools(repl: &mut Repl<'_>, agent: &Agent, args: &str) -> io::Result<()> {
    let input = args.trim();
    match input {
        "" => {
            let names = agent.tools().list();
            repl.println(Line::from(Span::styled(
                format!("  {} tools registered:", names.len()),
                S_AGENT,
            )))?;
            for name in &names {
                repl.println(Line::from(format!("    {name}")))?;
            }
        }
        "expand" | "show" | "on" => {
            repl.set_expand_tools(true)?;
            repl.println(Line::from(Span::styled("  Tool output: expanded", S_AGENT)))?;
        }
        "collapse" | "hide" | "off" => {
            repl.set_expand_tools(false)?;
            repl.println(Line::from(Span::styled(
                "  Tool output: collapsed",
                S_AGENT,
            )))?;
        }
        _ => {
            repl.println(Line::from("  Usage: /tools [expand|collapse]"))?;
        }
    }
    Ok(())
}

pub(super) fn reasoning(repl: &mut Repl<'_>, args: &str) -> io::Result<()> {
    let expanded = match args.trim() {
        "" | "toggle" => !repl.expand_reasoning(),
        "show" | "expand" | "on" => true,
        "hide" | "collapse" | "off" => false,
        _ => return repl.println(Line::from("  Usage: /reasoning [show|hide|toggle]")),
    };
    repl.set_expand_reasoning(expanded)?;
    let display = if expanded { "expanded" } else { "collapsed" };
    repl.println(Line::from(Span::styled(
        format!("  Reasoning display: {display}"),
        S_AGENT,
    )))
}

pub(super) fn context(
    repl: &mut Repl<'_>,
    conversation: &Conversation,
    context_window: Option<u32>,
) -> io::Result<()> {
    repl.println(Line::default())?;
    let entries = conversation.entries();
    let total = entries.len();
    let mut system = 0usize;
    let mut user = 0usize;
    let mut assistant = 0usize;
    let mut tool = 0usize;
    let mut developer = 0usize;
    for e in entries {
        match &e.kind {
            EntryKind::SystemPrompt(_) => system += 1,
            EntryKind::User { .. } => user += 1,
            EntryKind::Assistant { .. } => assistant += 1,
            EntryKind::Tool { .. } => tool += 1,
            EntryKind::Developer { .. } => developer += 1,
        }
    }
    for (label, count) in [
        ("entries", total),
        ("  system", system),
        ("  user", user),
        ("  assistant", assistant),
        ("  tool", tool),
        ("  developer", developer),
    ] {
        repl.println(Line::from(vec![
            Span::styled(format!("  {label:<12}"), S_DIM),
            Span::raw(count.to_string()),
        ]))?;
    }
    if let Some(u) = repl.last_usage() {
        repl.println(Line::from(vec![
            Span::styled(format!("  {:<12}", "last tokens"), S_DIM),
            Span::raw(format!(
                "{}↑ {}↓ {}",
                u.prompt_tokens, u.completion_tokens, u.total_tokens
            )),
        ]))?;
    }
    if let Some(cw) = context_window {
        let used = repl.last_usage().map(|u| u.prompt_tokens).unwrap_or(0);
        let pct = context_pct(used, cw);
        repl.println(Line::from(vec![
            Span::styled(format!("  {:<12}", "window"), S_DIM),
            Span::raw(format!("{cw} ({pct}% used)")),
        ]))?;
    }
    repl.println(Line::default())
}

pub(super) async fn skills(
    repl: &mut Repl<'_>,
    provider: Option<&Arc<RwLock<DiskSkillProvider>>>,
) -> io::Result<()> {
    use ratatui::style::{Color, Style};
    repl.println(Line::default())?;
    match provider {
        None => {
            repl.println(Line::from(Span::styled(
                "  Skills not available in this session.",
                Style::default().fg(Color::Yellow),
            )))?;
        }
        Some(provider) => {
            let guard = provider.read().await;
            let skills = guard.list();
            if skills.is_empty() {
                let dir = crate::paths::config_dir()
                    .map(|d| d.join("skills").display().to_string())
                    .unwrap_or_else(|_| "the skills directory".into());
                repl.println(Line::from(format!(
                    "  No skills installed. Add a SKILL.md in {dir}/.",
                )))?;
            } else {
                repl.println(Line::from(Span::styled(
                    format!("  {} skill(s):", skills.len()),
                    Style::default().fg(Color::Cyan),
                )))?;
                for s in &skills {
                    let name = &s.meta.name;
                    let desc = s.meta.description.as_deref().unwrap_or("(no description)");
                    repl.println(Line::from(vec![
                        Span::styled(format!("  /{name:<23} "), Style::default().fg(Color::Green)),
                        Span::raw(desc.to_string()),
                    ]))?;
                }
            }
        }
    }
    repl.println(Line::default())
}

pub(super) fn help(repl: &mut Repl<'_>) -> io::Result<()> {
    let mut lines = vec![Line::default()];
    for command in slash_commands() {
        let mut usage = command.name;
        if !command.args_hint.is_empty() {
            usage.push(' ');
            usage.push_str(&command.args_hint);
        }
        lines.push(Line::from(format!("  {usage:<30} {}", command.description)));
    }
    for (usage, description) in [
        ("/<skill> [args]", "Invoke an installed skill"),
        ("/<agent> [message]", "Switch to a custom agent"),
        ("", ""),
        ("@path", "Mention a file; contents attached as context"),
        ("!cmd", "Run a shell command; output to transcript"),
        ("F1", "Show keyboard shortcuts and session details"),
        ("Up (empty input)", "Edit the newest queued follow-up"),
        ("Ctrl+O / Ctrl+T", "Toggle tool output / thinking"),
        ("Shift+Tab", "Switch between Read and Act modes"),
        ("Ctrl+B", "Background the running command"),
        ("Ctrl+G", "Open subagents"),
        ("Ctrl+V", "Paste image from clipboard"),
        ("Ctrl+L", "Redraw screen"),
        ("PgUp / PgDn", "Scroll transcript"),
        ("Ctrl+Home / Ctrl+End", "Jump to first/latest message"),
        ("Alt+Up / Alt+Down", "Jump to previous/next prompt"),
        ("Ctrl+F", "Search; Enter/Shift+Enter next/previous"),
        ("Mouse wheel / drag", "Scroll / select and copy text"),
    ] {
        lines.push(Line::from(format!("  {usage:<30} {description}")));
    }
    lines.push(Line::default());
    repl.print_lines(&lines)
}
