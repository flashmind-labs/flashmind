//! Interactive demo of all flashmind-tui widgets.
//!
//! Simulates an agent session: input, streaming response, choice selection,
//! file dropdown.
//!
//! ```sh
//! cargo run -p flashmind --features tui --example widgets
//! ```

use std::io;
use std::time::Duration;

use async_stream::stream;
use ratatui::crossterm::event::Event;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use flashmind_tui::widgets::*;
use flashmind_tui::{Tui, styles};
use flashmind_types::AgentEvent;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut tui = Tui::new();

    // Greeting
    tui.println(&Line::from(Span::styled(
        "flashmind widget demo — type anything to begin",
        styles::S_AGENT,
    )))?;

    // Phase 1: Read input via Repl
    let config = ReplConfig {
        prompt: "▸".into(),
        ..Default::default()
    };
    let mut repl = Repl::new(config).with_tui(&tui);
    let ReplEvent::UserInput(_text, _images) = repl.read_input()? else {
        return Ok(());
    };

    // Phase 2: Thinking spinner → streaming text response
    phase_header(&mut tui, "Streaming Response")?;

    let stream = fake_agent_stream();
    let cancel = tokio_util::sync::CancellationToken::new();
    repl.stream_events(&cancel, Box::pin(stream)).await?;

    // Phase 3: Interactive choice picker
    phase_header(&mut tui, "Choice Selection")?;
    match run_choice_picker(&mut tui)? {
        Some(resp) => {
            tui.println(&Line::from(Span::styled(
                format!("  → Selected: {}", resp.label),
                styles::S_AGENT,
            )))?;
        }
        None => {
            tui.println(&Line::from(Span::styled("  → Cancelled", styles::S_DIM)))?;
        }
    }

    // Phase 4: Interactive dropdown
    phase_header(&mut tui, "File Dropdown")?;
    match run_dropdown(&mut tui)? {
        Some(file) => {
            tui.println(&Line::from(Span::styled(
                format!("  → Selected: {file}"),
                styles::S_AGENT,
            )))?;
        }
        None => {
            tui.println(&Line::from(Span::styled("  → Cancelled", styles::S_DIM)))?;
        }
    }

    tui.println(&Line::default())?;
    tui.println(&Line::from(Span::styled("Demo complete.", styles::S_AGENT)))?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers

fn phase_header(tui: &mut Tui, title: &str) -> io::Result<()> {
    tui.println(&Line::default())?;
    tui.println(&Line::from(Span::styled(
        format!("── {title} ──"),
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )))
}

// ---------------------------------------------------------------------------
// Phase 2: Fake agent stream

fn fake_agent_stream() -> impl futures::Stream<Item = AgentEvent> {
    stream! {
        tokio::time::sleep(Duration::from_secs(1)).await;

        let words = [
            "I'll ", "analyze ", "your ", "request ", "and ", "break ", "it ",
            "down ", "into ", "steps.\n\n",
            "First, ", "let ", "me ", "check ", "the ", "existing ",
            "implementation. ", "Then ", "I'll ", "propose ", "a ", "plan.\n\n",
        ];
        for word in &words {
            yield AgentEvent::TextDelta(word.to_string());
            tokio::time::sleep(Duration::from_millis(60)).await;
        }

        yield AgentEvent::ToolStart {
            name: "read_file".into(),
            id: "t1".into(),
            humanized: "src/auth/mod.rs".into(),
            arguments: serde_json::Value::Null,
        };
        tokio::time::sleep(Duration::from_millis(800)).await;
        yield AgentEvent::ToolResult {
            name: "read_file".into(),
            id: "t1".into(),
            output: "142 lines".into(),
            success: true,
            elapsed_ms: 800,
            sources: vec![],
        };

        let words2 = [
            "I've ", "reviewed ", "the ", "auth ", "module. ",
            "Here's ", "my ", "plan:\n\n",
        ];
        for word in &words2 {
            yield AgentEvent::TextDelta(word.to_string());
            tokio::time::sleep(Duration::from_millis(60)).await;
        }

        yield AgentEvent::Done("I've reviewed the auth module. Here's my plan:".into());
    }
}

// ---------------------------------------------------------------------------
// Phase 3: Interactive choice picker

fn run_choice_picker(tui: &mut Tui) -> io::Result<Option<ChoiceResponse>> {
    let mut picker = ChoicePicker::new(
        "How should we handle the migration?".into(),
        vec![
            ChoiceOption {
                label: "Run migration now".into(),
                accepts_input: false,
            },
            ChoiceOption {
                label: "Schedule for off-peak hours".into(),
                accepts_input: false,
            },
            ChoiceOption {
                label: "Custom time".into(),
                accepts_input: true,
            },
        ],
    );

    let mut screen = tui.fullscreen()?;
    screen.draw(|frame| picker.render(frame))?;

    loop {
        let Event::Key(key) = screen.read_event()? else {
            continue;
        };

        if let Some(action) = picker.handle_key(key) {
            match action {
                ChoicePickerAction::Select(r) => {
                    drop(screen);
                    return Ok(Some(r));
                }
                ChoicePickerAction::Cancel | ChoicePickerAction::Quit => {
                    drop(screen);
                    return Ok(None);
                }
                ChoicePickerAction::Delete(_) => {}
            }
        }

        screen.draw(|frame| picker.render(frame))?;
    }
}

// ---------------------------------------------------------------------------
// Phase 4: Interactive dropdown

fn run_dropdown(tui: &mut Tui) -> io::Result<Option<String>> {
    let width = tui.width()?;

    let mut dropdown = Dropdown::new(
        "files",
        vec![
            "src/main.rs".into(),
            "src/lib.rs".into(),
            "src/widgets/mod.rs".into(),
            "src/widgets/dropdown.rs".into(),
            "src/widgets/choice_picker.rs".into(),
            "Cargo.toml".into(),
            "README.md".into(),
        ],
    );

    let max_w = width.min(45);
    let mut screen = tui.fullscreen()?;
    screen.draw_lines(dropdown.lines(max_w))?;

    loop {
        let Event::Key(key) = screen.read_event()? else {
            continue;
        };

        if let Some(action) = dropdown.handle_key(key) {
            drop(screen);
            return Ok(match action {
                DropdownAction::Select(s) => Some(s),
                DropdownAction::Cancel => None,
            });
        }

        screen.draw_lines(dropdown.lines(max_w))?;
    }
}
