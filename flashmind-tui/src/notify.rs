//! Desktop notifications, sent as terminal escape sequences, and the focus
//! of the terminal, which decides if one is needed.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

use ratatui::crossterm::event::{self, Event};

/// The window of the terminal lost the focus. There is one terminal, and the
/// input and the menus take turns to read its events.
static UNFOCUSED: AtomicBool = AtomicBool::new(false);

/// The next event of the terminal. All events must be read here.
pub(crate) fn read_event() -> io::Result<Event> {
    let event = event::read()?;
    track_focus(&event);
    Ok(event)
}

fn track_focus(event: &Event) {
    match event {
        Event::FocusLost => UNFOCUSED.store(true, Ordering::Relaxed),
        // Only the focused window gets keys.
        Event::FocusGained | Event::Key(_) => UNFOCUSED.store(false, Ordering::Relaxed),
        _ => {}
    }
}

/// Whether the user looks at another window. A terminal that does not report
/// its focus always counts as focused.
pub(crate) fn is_unfocused() -> bool {
    UNFOCUSED.load(Ordering::Relaxed)
}

/// Ghostty refuses a text over 255 bytes.
const MAX_BYTES: usize = 200;

/// What to write so the terminal shows `text`. Terminals without
/// notifications, and tmux and screen, which do not pass them on, get a bell.
pub(crate) fn sequence(text: &str, env: impl Fn(&str) -> Option<String>) -> String {
    let named = |name: &str, values: &[&str]| {
        env(name).is_some_and(|value| values.contains(&value.as_str()))
    };
    let shows_text = env("TMUX").is_none()
        && env("STY").is_none()
        && (named(
            "TERM_PROGRAM",
            &["ghostty", "iTerm.app", "WezTerm", "WarpTerminal"],
        ) || named("TERM", &["xterm-kitty", "xterm-ghostty"]));
    if !shows_text {
        return "\x07".into();
    }
    // A control character could end the sequence early.
    let clean: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let clean = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let end = clean.floor_char_boundary(MAX_BYTES);
    let more = if end < clean.len() { "..." } else { "" };
    format!("\x1b]9;{}{more}\x07", &clean[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_focus_follows_the_events() {
        use ratatui::crossterm::event::{KeyCode, KeyEvent};
        assert!(!is_unfocused());
        for back in [Event::FocusGained, Event::Key(KeyEvent::from(KeyCode::Up))] {
            track_focus(&Event::FocusLost);
            track_focus(&Event::Resize(80, 24));
            assert!(is_unfocused());
            track_focus(&back);
            assert!(!is_unfocused());
        }
    }

    #[test]
    fn known_terminals_get_the_text_and_others_a_bell() {
        let ghostty = |name: &str| (name == "TERM_PROGRAM").then(|| "ghostty".to_owned());
        assert_eq!(
            sequence("Done:\n\x1b]0;x\x07 all  good", ghostty),
            "\x1b]9;Done: ]0;x all good\x07"
        );
        // The cut falls inside the two bytes of a character.
        let long = format!("a{}", "\u{e9}".repeat(200));
        let expected = format!("\x1b]9;a{}...\x07", "\u{e9}".repeat(99));
        assert_eq!(sequence(&long, ghostty), expected);

        assert_eq!(sequence("Done", |_| None), "\x07");
        let tmux = |name: &str| ghostty(name).or((name == "TMUX").then(String::new));
        assert_eq!(sequence("Done", tmux), "\x07");
    }
}
