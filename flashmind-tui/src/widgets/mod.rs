//! Reusable interactive widgets for agent CLIs.
//!
//! These widgets are standalone state machines — each owns its state, handles
//! key events, and renders styled [`ratatui::text::Line`] output.  Consumers
//! decide where and how to display them.

pub mod choice_picker;
pub mod dropdown;
pub mod exit_confirm;
pub mod pet;
mod pet_art;
pub mod repl;
pub mod spinner;
pub mod subagent_progress;
pub mod textarea;

pub use choice_picker::{ChoiceOption, ChoicePicker, ChoicePickerAction, ChoiceResponse};
pub use dropdown::{Dropdown, DropdownAction};
pub use exit_confirm::{EXIT_HINT, ExitConfirm};
pub use pet::{Pet, PetState, PetWidget, random_pet};
pub use repl::{
    ArgumentProvider, CommandInfo, MentionProvider, PastedImage, RawModeGuard, Repl, ReplConfig,
    ReplEvent, StatusInfo,
};
pub use spinner::Spinner;
pub use subagent_progress::SubagentProgress;
pub use textarea::TextArea;
