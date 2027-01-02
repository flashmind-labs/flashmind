use flashmind_tools::list_models::list_models;
use std::io;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ratatui::widgets::Paragraph;
use toml_edit::{DocumentMut, Item, Table, Value};

use flashmind_llm::{AnthropicProvider, MistralProvider, OllamaProvider, OpenAiProvider};
use flashmind_tui::widgets::{
    ChoiceOption, ChoicePicker, ChoicePickerAction, ChoiceResponse, EXIT_HINT, ExitConfirm,
};
use flashmind_types::humanize::format_tokens;
use flashmind_types::{
    LlmProvider, ModelCategory, Provider, ProviderPreferences, ProviderSort, Quantization,
    ReasoningLevel,
};

use crate::config::{Config, expand_inline_table};
use crate::paths::config_dir;

// ---------------------------------------------------------------------------
// Choice picker helper
// ---------------------------------------------------------------------------

/// Run a picker. Esc and Ctrl-C twice both close it with `None`.
pub fn run_choice(
    tui: &mut flashmind_tui::Tui,
    picker: &mut ChoicePicker,
) -> io::Result<Option<ChoiceResponse>> {
    Ok(pick_choice(tui, picker)?.chosen())
}

/// Outcome of one picker in a multi-step flow.
#[derive(Debug)]
enum Pick<T> {
    Chosen(T),
    /// Esc: go back one step.
    Back,
    /// Ctrl-C twice: leave the whole flow.
    Quit,
}

impl<T> Pick<T> {
    fn chosen(self) -> Option<T> {
        match self {
            Pick::Chosen(value) => Some(value),
            Pick::Back | Pick::Quit => None,
        }
    }
}

/// Unwrap `Pick::Chosen`, or return `Back`/`Quit` from the enclosing function.
macro_rules! chosen {
    ($pick:expr) => {
        match $pick {
            Pick::Chosen(value) => value,
            Pick::Back => return Ok(Pick::Back),
            Pick::Quit => return Ok(Pick::Quit),
        }
    };
}

fn pick_choice(
    tui: &mut flashmind_tui::Tui,
    picker: &mut ChoicePicker,
) -> io::Result<Pick<ChoiceResponse>> {
    loop {
        match run_choice_action(tui, picker)? {
            ChoicePickerAction::Select(r) => return Ok(Pick::Chosen(r)),
            ChoicePickerAction::Cancel => return Ok(Pick::Back),
            ChoicePickerAction::Quit => return Ok(Pick::Quit),
            ChoicePickerAction::Delete(_) => {}
        }
    }
}

pub fn run_choice_action(
    tui: &mut flashmind_tui::Tui,
    picker: &mut ChoicePicker,
) -> io::Result<ChoicePickerAction> {
    use ratatui::crossterm::event;

    let mut screen = tui.fullscreen()?;
    loop {
        screen.draw(|frame| picker.render(frame))?;
        if !event::poll(std::time::Duration::from_millis(100))? {
            continue;
        }
        if let Some(action) = picker.handle_event(screen.read_event()?) {
            return Ok(action);
        }
    }
}

// ---------------------------------------------------------------------------
// Model picker
// ---------------------------------------------------------------------------

fn format_catalog_price(
    actual: Option<rust_decimal::Decimal>,
    reference: Option<rust_decimal::Decimal>,
) -> String {
    if actual.is_none() && reference.is_some() {
        format!("~{}", format_price(reference))
    } else {
        format_price(actual)
    }
}

fn format_price(price: Option<rust_decimal::Decimal>) -> String {
    match price {
        None => "—".into(),
        Some(p) if p.is_zero() => "free".into(),
        Some(p) => {
            let mtok = p * rust_decimal::Decimal::from(1_000_000);
            if mtok < rust_decimal::Decimal::ONE {
                format!("${}/M", mtok.round_dp(4).normalize())
            } else {
                format!("${}/M", mtok.round_dp(2).normalize())
            }
        }
    }
}

struct ModelPicker<'a> {
    models: &'a [flashmind_types::ModelInfo],
    filtered: Vec<usize>,
    selected: usize,
    scroll: usize,
    query: String,
    visible: usize,
    esc_hint: &'static str,
    exit: ExitConfirm,
}

impl<'a> ModelPicker<'a> {
    const VISIBLE: usize = 10;

    fn new(models: &'a [flashmind_types::ModelInfo]) -> Self {
        let mut picker = Self {
            models,
            filtered: Vec::new(),
            selected: 0,
            scroll: 0,
            query: String::new(),
            visible: Self::VISIBLE,
            esc_hint: "cancel",
            exit: ExitConfirm::default(),
        };
        picker.refilter();
        picker
    }

    fn refilter(&mut self) {
        let q = self.query.to_lowercase();
        self.filtered = (0..self.models.len())
            .filter(|&i| {
                let m = &self.models[i];
                m.categories.contains(&ModelCategory::Chat)
                    && (m.name.as_deref().unwrap_or("").to_lowercase().contains(&q)
                        || m.id.to_lowercase().contains(&q))
            })
            .collect();
        self.filtered.sort_by(|&a, &b| {
            let (a, b) = (&self.models[a], &self.models[b]);
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        self.selected = 0;
        self.scroll = 0;
    }

    fn adjust_scroll(&mut self) {
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + self.visible {
            self.scroll = self.selected + 1 - self.visible;
        }
    }

    fn handle_key(&mut self, key: ratatui::crossterm::event::KeyEvent) -> Option<Pick<usize>> {
        use ratatui::crossterm::event::{KeyCode, KeyModifiers};
        if ExitConfirm::is_ctrl_c(&key) {
            return self.exit.press().then_some(Pick::Quit);
        }
        match key.code {
            KeyCode::Up => {
                self.selected = self.selected.saturating_sub(1);
                self.adjust_scroll();
            }
            KeyCode::Down => {
                let max = self.filtered.len().saturating_sub(1);
                self.selected = (self.selected + 1).min(max);
                self.adjust_scroll();
            }
            KeyCode::Enter => return self.filtered.get(self.selected).copied().map(Pick::Chosen),
            KeyCode::Esc => return Some(Pick::Back),
            KeyCode::Backspace => {
                self.query.pop();
                self.refilter();
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.query.push(c);
                self.refilter();
            }
            _ => {}
        }
        None
    }

    fn lines(&self, max_width: u16) -> Vec<ratatui::text::Line<'static>> {
        use ratatui::style::{Color, Modifier, Style};
        use ratatui::text::{Line, Span};

        let dim = flashmind_tui::styles::S_DIM;
        let mut lines = Vec::new();

        lines.push(Line::from(vec![
            Span::styled("  Search: ", Style::default().fg(Color::Cyan)),
            Span::styled(
                format!("{}_", self.query),
                Style::default().fg(Color::Yellow),
            ),
            Span::styled(format!("  ({} models)", self.filtered.len()), dim),
        ]));
        lines.push(Line::default());

        let vis_end = (self.scroll + self.visible).min(self.filtered.len());
        let visible = &self.filtered[self.scroll..vis_end];

        let w = max_width as usize;
        let hdr_style = Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD);
        let name_w = (w / 4).max(12);
        lines.push(Line::from(Span::styled(
            format!(
                "  {:<name_w$}{:>7}{:>11}{:>10}{:>10}  Features",
                "Model", "Ctx", "Released", "In $/M", "Out $/M"
            ),
            hdr_style,
        )));
        lines.push(Line::from(Span::styled(
            format!("  {}", "─".repeat(w.saturating_sub(2).min(100))),
            dim,
        )));

        if self.filtered.is_empty() {
            lines.push(Line::from(Span::styled("  No matching models.", dim)));
        }

        for (i, &model_idx) in visible.iter().enumerate() {
            let abs_i = self.scroll + i;
            let is_sel = abs_i == self.selected;
            let m = &self.models[model_idx];

            let name = m.name.as_deref().unwrap_or(&m.id);
            let name_display: String = if name.len() > name_w - 1 {
                let truncated: String = name.chars().take(name_w - 2).collect();
                format!("{truncated}…")
            } else {
                name.to_string()
            };

            let ctx = m
                .context_length
                .map(format_tokens)
                .unwrap_or_else(|| "—".into());
            let in_price = format_catalog_price(
                m.pricing.prompt,
                m.pricing.reference.as_ref().and_then(|price| price.prompt),
            );
            let out_price = format_catalog_price(
                m.pricing.completion,
                m.pricing
                    .reference
                    .as_ref()
                    .and_then(|price| price.completion),
            );

            let feats_str = m
                .features()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");

            let (indicator, row_style) = if is_sel {
                (
                    "▸ ",
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                ("  ", Style::default().fg(Color::White))
            };

            lines.push(Line::from(vec![
                Span::styled(indicator.to_string(), if is_sel { row_style } else { dim }),
                Span::styled(format!("{name_display:<name_w$}"), row_style),
                Span::styled(format!("{ctx:>7}"), dim),
                Span::styled(
                    format!(
                        "{:>11}",
                        m.created_at
                            .map(|date| date.format("%Y-%m-%d").to_string())
                            .unwrap_or_else(|| "-".into())
                    ),
                    dim,
                ),
                Span::styled(format!("{in_price:>10}"), row_style),
                Span::styled(format!("{out_price:>10}"), row_style),
                Span::styled(format!("  {feats_str}"), dim),
            ]));
        }

        let total = self.filtered.len();
        if total > self.visible {
            let has_above = self.scroll > 0;
            let has_below = self.scroll + self.visible < total;
            let arrows = match (has_above, has_below) {
                (true, true) => "↑↓",
                (true, false) => "↑",
                (false, true) => "↓",
                _ => "",
            };
            lines.push(Line::from(Span::styled(
                format!("  {arrows} {}/{total}", self.selected + 1),
                dim,
            )));
        }

        lines.push(Line::default());
        if self.has_reference_prices() {
            lines.push(Line::from("  ~ reference prices (see details for source)"));
        }
        lines.push(self.hint());

        lines
    }

    fn has_reference_prices(&self) -> bool {
        self.models
            .iter()
            .any(|model| model.pricing.reference.is_some())
    }

    /// The key hint, or the exit prompt after a first Ctrl-C.
    fn hint(&self) -> ratatui::text::Line<'static> {
        use ratatui::style::{Color, Style};
        use ratatui::text::{Line, Span};

        if self.exit.pending() {
            Line::from(Span::styled(
                format!("  {EXIT_HINT}"),
                Style::default().fg(Color::Yellow),
            ))
        } else {
            let keys = format!(
                "  Type to search  ↑/↓: navigate  Enter: select  Esc: {}",
                self.esc_hint
            );
            Line::from(Span::styled(keys, flashmind_tui::styles::S_DIM))
        }
    }
}

pub fn run_model_picker(
    tui: &mut flashmind_tui::Tui,
    models: &[flashmind_types::ModelInfo],
) -> io::Result<Option<usize>> {
    Ok(pick_model(tui, models, None, "cancel")?.chosen())
}

fn pick_model(
    tui: &mut flashmind_tui::Tui,
    models: &[flashmind_types::ModelInfo],
    initial: Option<usize>,
    esc_hint: &'static str,
) -> io::Result<Pick<usize>> {
    use ratatui::crossterm::event::{self, Event};

    let mut picker = ModelPicker::new(models);
    picker.esc_hint = esc_hint;
    if let Some(i) = initial.and_then(|idx| picker.filtered.iter().position(|&m| m == idx)) {
        picker.selected = i;
    }
    let mut screen = tui.fullscreen()?;
    loop {
        screen.draw(|frame| {
            picker.visible = (frame.area().height as usize)
                .saturating_sub(7 + usize::from(picker.has_reference_prices()))
                .max(1);
            picker.adjust_scroll();
            let lines = picker.lines(frame.area().width);
            frame.render_widget(Paragraph::new(lines), frame.area());
        })?;
        if !event::poll(std::time::Duration::from_millis(100))? {
            continue;
        }
        let Event::Key(key) = screen.read_event()? else {
            continue;
        };
        if let Some(result) = picker.handle_key(key) {
            return Ok(result);
        }
    }
}

// ---------------------------------------------------------------------------
// Setup wizard
// ---------------------------------------------------------------------------

/// Set `key`, keeping the comments around a value it already has.
fn set(table: &mut Table, key: &str, value: impl Into<Value>) {
    let mut value = value.into();
    if let Some(old) = table.get(key).and_then(Item::as_value) {
        *value.decor_mut() = old.decor().clone();
    }
    table[key] = Item::Value(value);
}

/// The table `[parent.name]`. A new one goes to the end of the file, after the
/// comments there, so an example for another table stays out of it.
fn section<'a>(doc: &'a mut DocumentMut, parent: &str, name: &str) -> Result<&'a mut Table> {
    let added = doc.get(parent).and_then(|item| item.get(name)).is_none();
    let trailing = doc.trailing().as_str().unwrap_or_default().to_owned();
    if added {
        doc.set_trailing("");
    }
    let mut implicit = Table::new();
    implicit.set_implicit(true);
    doc.entry(parent).or_insert(Item::Table(implicit));
    let (mut key, item) = doc.get_key_value_mut(parent).context("missing table")?;
    expand_inline_table(&mut key, item);
    let tables = item
        .as_table_mut()
        .with_context(|| format!("{parent} must be a table"))?;
    if added {
        let mut table = Table::new();
        table.set_position(Some(isize::MAX));
        table.decor_mut().set_prefix(format!("{trailing}\n"));
        tables.insert(name, Item::Table(table));
    }
    let (mut key, item) = tables.get_key_value_mut(name).context("missing table")?;
    expand_inline_table(&mut key, item);
    item.as_table_mut()
        .with_context(|| format!("{parent}.{name} must be a table"))
}

const PROVIDERS: &[(&str, Provider)] = &[
    ("Ollama (local, no API key)", Provider::Ollama),
    ("OpenRouter (many models, one key)", Provider::OpenRouter),
    ("Anthropic (Claude models)", Provider::Anthropic),
    ("OpenAI (GPT models)", Provider::OpenAi),
    ("Mistral (Mistral models)", Provider::Mistral),
];

/// Picker options that take no typed input.
pub(crate) fn options(labels: &[&str]) -> Vec<ChoiceOption> {
    labels
        .iter()
        .map(|label| ChoiceOption {
            label: (*label).into(),
            accepts_input: false,
        })
        .collect()
}

/// Ask for ZDR, sorting, and quantization, allowing backtracking between them.
fn prompt_openrouter_routing(
    existing: Option<&ProviderPreferences>,
    mut choose: impl FnMut(&mut ChoicePicker) -> io::Result<Pick<ChoiceResponse>>,
) -> io::Result<Pick<ProviderPreferences>> {
    let mut routing = existing.cloned().unwrap_or_default();
    let sorts = [
        ("OpenRouter default", None),
        (
            "Throughput (fastest token generation)",
            Some(ProviderSort::Throughput),
        ),
        ("Latency (fastest first token)", Some(ProviderSort::Latency)),
        ("Price (lowest cost)", Some(ProviderSort::Price)),
    ];
    let mut step = 0;
    loop {
        if step == 0 {
            let mut zdr_picker = ChoicePicker::new(
                "OpenRouter zero data retention (ZDR)".into(),
                options(&["Require ZDR endpoints", "Use account settings"]),
            )
            .esc_hint("back");
            zdr_picker.selected = if routing.zdr == Some(true) { 0 } else { 1 };
            let zdr = chosen!(choose(&mut zdr_picker)?);
            routing.zdr = Some(zdr.selected == 0);
            step = 1;
        }

        if step == 1 {
            let labels: Vec<&str> = sorts.iter().map(|(label, _)| *label).collect();
            let mut sort_picker =
                ChoicePicker::new("OpenRouter provider sorting".into(), options(&labels))
                    .esc_hint("back");
            sort_picker.selected = sorts
                .iter()
                .position(|(_, sort)| *sort == routing.sort)
                .unwrap_or(0);
            match choose(&mut sort_picker)? {
                Pick::Chosen(sort) => {
                    routing.sort = sorts[sort.selected].1.clone();
                }
                Pick::Back => {
                    step = 0;
                    continue;
                }
                Pick::Quit => return Ok(Pick::Quit),
            }
        }
        let high = vec![
            Quantization::Fp32,
            Quantization::Fp16,
            Quantization::Bf16,
            Quantization::Unknown,
        ];
        let custom = !routing.quantizations.is_empty() && routing.quantizations != high;
        let mut labels = vec![
            "Any precision",
            "High or unknown precision (FP32, FP16, BF16, unknown)",
        ];
        if custom {
            labels.push("Keep existing quantization filter");
        }
        let mut picker =
            ChoicePicker::new("OpenRouter quantization filter".into(), options(&labels))
                .esc_hint("back");
        picker.selected = if routing.quantizations == high {
            1
        } else if custom {
            2
        } else {
            0
        };
        match choose(&mut picker)? {
            Pick::Chosen(choice) => {
                match choice.selected {
                    0 => routing.quantizations.clear(),
                    1 => routing.quantizations = high,
                    _ => {}
                }
                return Ok(Pick::Chosen(routing));
            }
            Pick::Back => step = 1,
            Pick::Quit => return Ok(Pick::Quit),
        }
    }
}

/// Prompt for an API key until a non-empty one is entered.
fn prompt_key(
    tui: &mut flashmind_tui::Tui,
    title: String,
    previous: Option<&str>,
    esc_hint: &'static str,
) -> io::Result<Pick<String>> {
    let mut picker = ChoicePicker::new(
        title,
        vec![ChoiceOption {
            label: "API key".into(),
            accepts_input: true,
        }],
    )
    .esc_hint(esc_hint)
    .cancel_on_input_esc()
    .secret();
    picker.input_buffer = previous.unwrap_or_default().to_string();
    loop {
        let resp = chosen!(pick_choice(tui, &mut picker)?);
        if !resp.input.trim().is_empty() {
            return Ok(Pick::Chosen(resp.input.trim().to_string()));
        }
    }
}

/// Setup steps in order. Steps that don't apply to the current choices are
/// skipped, both going forward and going back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Provider,
    ApiKey,
    Model,
    Reasoning,
    Routing,
}

const STEPS: &[Step] = &[
    Step::Provider,
    Step::ApiKey,
    Step::Model,
    Step::Reasoning,
    Step::Routing,
];

/// Choices made so far. Kept across back/forward so revisited steps start
/// on the previous answer.
struct Wizard<'a> {
    config: &'a Config,
    provider_idx: usize,
    entered_key: Option<String>,
    models: Vec<flashmind_types::ModelInfo>,
    models_for: Option<(usize, Option<String>)>,
    model_idx: Option<usize>,
    reasoning_idx: usize,
    routing: Option<ProviderPreferences>,
    /// Error from the last step, shown in the next picker's title.
    notice: Option<String>,
}

impl<'a> Wizard<'a> {
    fn new(config: &'a Config) -> Self {
        Self {
            config,
            provider_idx: 0,
            entered_key: None,
            models: Vec::new(),
            models_for: None,
            model_idx: None,
            reasoning_idx: 0,
            routing: config.openrouter.routing.clone(),
            notice: None,
        }
    }

    fn provider(&self) -> Provider {
        PROVIDERS[self.provider_idx].1.clone()
    }

    fn provider_label(&self) -> &'static str {
        match self.provider() {
            Provider::OpenRouter => "OpenRouter",
            Provider::Anthropic => "Anthropic",
            Provider::OpenAi => "OpenAI",
            Provider::Mistral => "Mistral",
            _ => "API",
        }
    }

    /// The key given with `--api-key`, for whichever provider is selected.
    fn flag_key(&self) -> Option<&str> {
        let key = self.config.endpoint_override.api_key.as_ref()?;
        (self.provider() != Provider::Ollama).then_some(&key.0)
    }

    fn existing_key(&self) -> Option<String> {
        self.flag_key()
            .or_else(|| self.config.api_key_for(&self.provider()))
            .map(str::to_owned)
    }

    /// The key to save: one the user gave to this setup.
    fn new_key(&self) -> Option<&str> {
        self.flag_key().or(self.entered_key.as_deref())
    }

    fn api_key(&self) -> Option<String> {
        match self.provider() {
            Provider::Ollama => None,
            _ => self.existing_key().or_else(|| self.entered_key.clone()),
        }
    }

    fn model(&self) -> Option<&flashmind_types::ModelInfo> {
        self.model_idx.and_then(|i| self.models.get(i))
    }

    fn applies(&self, step: Step) -> bool {
        match step {
            Step::Provider | Step::Model => true,
            Step::ApiKey => self.provider() != Provider::Ollama && self.existing_key().is_none(),
            Step::Reasoning => self.model().is_some_and(|m| m.capabilities.reasoning),
            Step::Routing => self.provider() == Provider::OpenRouter,
        }
    }

    fn next_after(&self, step: Step) -> Option<Step> {
        let pos = STEPS.iter().position(|&s| s == step)?;
        STEPS[pos + 1..].iter().copied().find(|&s| self.applies(s))
    }

    fn title(&mut self, base: &str) -> String {
        match self.notice.take() {
            Some(notice) => format!("{base}  ({notice})"),
            None => base.to_string(),
        }
    }

    /// Pick from `labels`, starting on `selected`.
    fn choose(
        &mut self,
        tui: &mut flashmind_tui::Tui,
        title: &str,
        labels: &[&str],
        selected: usize,
        esc_hint: &'static str,
    ) -> io::Result<Pick<usize>> {
        let mut picker = ChoicePicker::new(self.title(title), options(labels)).esc_hint(esc_hint);
        picker.selected = selected.min(labels.len().saturating_sub(1));
        Ok(Pick::Chosen(
            chosen!(pick_choice(tui, &mut picker)?).selected,
        ))
    }

    /// Run one step. `Chosen` means move on to the next step.
    async fn run_step(
        &mut self,
        tui: &mut flashmind_tui::Tui,
        step: Step,
        esc_hint: &'static str,
    ) -> Result<Pick<()>> {
        match step {
            Step::Provider => {
                let labels: Vec<&str> = PROVIDERS.iter().map(|(label, _)| *label).collect();
                let idx = chosen!(self.choose(
                    tui,
                    "Choose a provider",
                    &labels,
                    self.provider_idx,
                    esc_hint,
                )?);
                if idx != self.provider_idx {
                    self.provider_idx = idx;
                    self.entered_key = None;
                    self.model_idx = None;
                }
                Ok(Pick::Chosen(()))
            }
            Step::ApiKey => {
                let label = self.provider_label();
                let key = chosen!(prompt_key(
                    tui,
                    self.title(&format!("Enter {label} API key")),
                    self.entered_key.as_deref(),
                    esc_hint,
                )?);
                if self.entered_key.as_ref() != Some(&key) {
                    self.model_idx = None;
                }
                self.entered_key = Some(key);
                Ok(Pick::Chosen(()))
            }
            Step::Model => {
                let source = (self.provider_idx, self.api_key());
                if self.models_for.as_ref() != Some(&source) {
                    match self.fetch_models(tui).await {
                        Ok(models) if !models.is_empty() => {
                            self.models = models;
                            self.models_for = Some(source);
                        }
                        Ok(_) => {
                            self.notice = Some(
                                "no models found — check your API key or that the provider is running"
                                    .into(),
                            );
                            return Ok(Pick::Back);
                        }
                        Err(err) => {
                            self.notice = Some(format!("failed to list models: {err:#}"));
                            return Ok(Pick::Back);
                        }
                    }
                }
                let idx = chosen!(pick_model(tui, &self.models, self.model_idx, esc_hint)?);
                self.model_idx = Some(idx);
                Ok(Pick::Chosen(()))
            }
            Step::Reasoning => {
                let labels: Vec<_> = <ReasoningLevel as strum::VariantArray>::VARIANTS
                    .iter()
                    .map(|level| level.label())
                    .collect();
                let idx = chosen!(self.choose(
                    tui,
                    "Thinking / reasoning level",
                    &labels,
                    self.reasoning_idx,
                    esc_hint,
                )?);
                self.reasoning_idx = idx;
                Ok(Pick::Chosen(()))
            }
            Step::Routing => {
                let routing = chosen!(prompt_openrouter_routing(
                    self.routing.as_ref(),
                    |picker| { pick_choice(tui, picker) }
                )?);
                self.routing = Some(routing);
                Ok(Pick::Chosen(()))
            }
        }
    }

    async fn fetch_models(
        &self,
        tui: &mut flashmind_tui::Tui,
    ) -> Result<Vec<flashmind_types::ModelInfo>> {
        let config = self.config;
        let api_key = self.api_key();
        let require_key = || api_key.clone().context("API key is required");
        let llm_provider: Arc<dyn LlmProvider> = match self.provider() {
            Provider::Ollama => Arc::new(OllamaProvider::new(config.ollama_url.clone(), None)?),
            Provider::OpenRouter => Arc::new(crate::provider::openrouter_provider(
                &require_key()?,
                config,
            )),
            Provider::Anthropic => Arc::new(AnthropicProvider::new(require_key()?)),
            Provider::OpenAi => {
                let base = config
                    .openai_base_url
                    .as_deref()
                    .unwrap_or("https://api.openai.com/v1");
                Arc::new(
                    OpenAiProvider::builder(base)
                        .api_key(require_key()?)
                        .build()?,
                )
            }
            Provider::Mistral => Arc::new(MistralProvider::new(require_key()?)),
            other => bail!("unsupported provider: {other:?}"),
        };

        tui.println(&ratatui::text::Line::from(format!(
            "\n  Fetching models from {}...",
            llm_provider.name()
        )))?;
        let providers = Arc::new([(self.provider(), llm_provider)].into());
        let mut models = list_models(&providers, None, None, None)
            .await
            .context("check your API key and network")?;
        crate::reference_prices::enrich(&self.provider(), &mut models).await;
        Ok(models)
    }

    fn model_string(&self) -> Result<String> {
        let provider = self.provider();
        let id = &self.model().context("no model selected")?.id;
        Ok(if id.starts_with(&format!("{provider}:")) {
            id.clone()
        } else {
            format!("{provider}:{id}")
        })
    }

    /// Put the choices into `doc` and leave its other settings alone.
    fn edit_config(&self, doc: &mut DocumentMut) -> Result<()> {
        let provider = self.provider();
        set(doc, "model", self.model_string()?);
        let reasoning = <ReasoningLevel as strum::VariantArray>::VARIANTS
            .get(self.reasoning_idx)
            .filter(|level| self.applies(Step::Reasoning) && level.is_on());
        match reasoning {
            Some(level) => set(doc, "reasoning", level.to_string()),
            None => {
                doc.remove("reasoning");
            }
        }
        // A key from the environment stays there, and one from the file needs
        // no change.
        if let Some(key) = self.new_key() {
            set(
                section(doc, "providers", &provider.to_string())?,
                "api_key",
                key,
            );
            doc.remove(&format!("{provider}_api_key"));
        }
        if provider == Provider::OpenAi
            && let Some(url) = &self.config.endpoint_override.url
        {
            set(doc, "openai_base_url", url.as_str());
        }
        if provider == Provider::OpenRouter
            && let Some(routing) = &self.routing
        {
            let mut chosen: DocumentMut = toml::to_string(routing)?.parse()?;
            let routing = section(doc, "openrouter", "routing")?;
            for key in ["zdr", "sort", "quantizations"] {
                match chosen.remove(key).and_then(|item| item.into_value().ok()) {
                    Some(value) => set(routing, key, value),
                    None => {
                        routing.remove(key);
                    }
                }
            }
        }
        Ok(())
    }

    fn save(self, tui: &mut flashmind_tui::Tui) -> Result<()> {
        let model_str = self.model_string()?;
        let config_path = config_dir()?.join("config.toml");
        crate::config::update_config(|doc| self.edit_config(doc))?;

        tui.println(&ratatui::text::Line::default())?;
        tui.println(&ratatui::text::Line::from(ratatui::text::Span::styled(
            format!("  Saved to {}", config_path.display()),
            flashmind_tui::styles::S_AGENT,
        )))?;
        tui.println(&ratatui::text::Line::from(format!("  Model: {model_str}")))?;
        tui.println(&ratatui::text::Line::from(
            "  Run `flsh` to start chatting.",
        ))?;

        tui.suspend()?;
        println!("Configuration saved. Run `flsh` to start chatting.");

        Ok(())
    }
}

/// Guided setup. Esc goes back one step; Esc on the first step cancels.
/// Ctrl-C twice quits from any step without writing the config.
pub async fn run_setup(config: &Config) -> Result<()> {
    let mut tui = flashmind_tui::Tui::new();
    let mut wizard = Wizard::new(config);
    let mut history: Vec<Step> = Vec::new();
    let mut step = Step::Provider;

    loop {
        let esc_hint = if history.is_empty() { "cancel" } else { "back" };
        let prev = match wizard.run_step(&mut tui, step, esc_hint).await? {
            Pick::Chosen(()) => {
                history.push(step);
                match wizard.next_after(step) {
                    Some(next) => step = next,
                    None => break,
                }
                continue;
            }
            Pick::Back => history.pop(),
            Pick::Quit => None,
        };
        match prev {
            Some(prev) => step = prev,
            None => {
                tui.suspend()?;
                println!("Setup cancelled.");
                return Ok(());
            }
        }
    }

    wizard.save(&mut tui)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::{ModelCapabilities, ModelInfo};

    #[test]
    fn openrouter_setup_saves_selected_routing_and_keeps_other_options() {
        let existing = ProviderPreferences {
            order: vec!["example-provider".into()],
            data_collection: Some("deny".into()),
            allow_fallbacks: Some(false),
            ..Default::default()
        };
        let mut selections = [0, 1, 1].into_iter();
        let routing = prompt_openrouter_routing(Some(&existing), |picker| {
            picker.selected = selections.next().unwrap();
            Ok(Pick::Chosen(picker.respond()))
        })
        .unwrap()
        .chosen()
        .unwrap();
        let saved = format!(
            "[openrouter.routing]\n{}",
            toml::to_string(&routing).unwrap()
        );
        let config: Config = toml::from_str(&saved).unwrap();
        let routing = config.openrouter.routing.unwrap();
        assert_eq!(routing.zdr, Some(true));
        assert_eq!(routing.sort, Some(ProviderSort::Throughput));
        assert_eq!(
            serde_json::to_value(&routing.quantizations).unwrap(),
            serde_json::json!(["fp32", "fp16", "bf16", "unknown"])
        );
        assert_eq!(routing.order, existing.order);
        assert_eq!(routing.data_collection, existing.data_collection);
        assert_eq!(routing.allow_fallbacks, existing.allow_fallbacks);
    }

    #[test]
    fn openrouter_setup_preselects_existing_choices_and_allows_defaults() {
        let existing = ProviderPreferences {
            zdr: Some(true),
            sort: Some(ProviderSort::Latency),
            ..Default::default()
        };
        let routing =
            prompt_openrouter_routing(Some(&existing), |picker| Ok(Pick::Chosen(picker.respond())))
                .unwrap()
                .chosen()
                .unwrap();
        assert_eq!(routing.zdr, existing.zdr);
        assert_eq!(routing.sort, existing.sort);

        let routing = prompt_openrouter_routing(None, |picker| Ok(Pick::Chosen(picker.respond())))
            .unwrap()
            .chosen()
            .unwrap();
        assert_eq!(routing.zdr, Some(false));
        assert_eq!(routing.sort, None);
    }

    #[test]
    fn cancelling_routing_setup_does_not_change_existing_settings() {
        let existing = ProviderPreferences {
            zdr: Some(true),
            sort: Some(ProviderSort::Price),
            ..Default::default()
        };
        assert!(
            prompt_openrouter_routing(Some(&existing), |_| Ok(Pick::Back))
                .unwrap()
                .chosen()
                .is_none()
        );
        let mut calls = 0;
        let cancelled = prompt_openrouter_routing(Some(&existing), |picker| {
            calls += 1;
            if calls == 1 {
                picker.selected = 1;
                Ok(Pick::Chosen(picker.respond()))
            } else {
                Ok(Pick::Back)
            }
        })
        .unwrap();
        assert!(matches!(cancelled, Pick::Back));
        assert_eq!(existing.zdr, Some(true));
        assert_eq!(existing.sort, Some(ProviderSort::Price));
    }

    #[test]
    fn esc_on_routing_sort_returns_to_zdr() {
        let mut calls = 0;
        let routing = prompt_openrouter_routing(None, |picker| {
            calls += 1;
            match calls {
                1 => picker.selected = 0,
                2 => return Ok(Pick::Back),
                3 => {
                    assert_eq!(picker.selected, 0, "ZDR keeps the earlier answer");
                    picker.selected = 1;
                }
                4 => picker.selected = 3,
                _ => picker.selected = 0,
            }
            Ok(Pick::Chosen(picker.respond()))
        })
        .unwrap()
        .chosen()
        .unwrap();
        assert_eq!(calls, 5);
        assert_eq!(routing.zdr, Some(false));
        assert_eq!(routing.sort, Some(ProviderSort::Price));
    }

    #[test]
    fn quit_on_routing_sort_leaves_instead_of_going_back() {
        let mut calls = 0;
        let result = prompt_openrouter_routing(None, |picker| {
            calls += 1;
            if calls == 1 {
                Ok(Pick::Chosen(picker.respond()))
            } else {
                Ok(Pick::Quit)
            }
        })
        .unwrap();
        assert!(matches!(result, Pick::Quit));
        assert_eq!(calls, 2);
    }

    #[test]
    fn model_picker_quits_on_second_ctrl_c_without_searching() {
        use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let models = [];
        let mut picker = ModelPicker::new(&models);
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert!(picker.handle_key(ctrl_c).is_none());
        assert!(picker.query.is_empty());
        assert!(matches!(picker.handle_key(ctrl_c), Some(Pick::Quit)));
    }

    #[test]
    fn wizard_skips_steps_that_do_not_apply() {
        let config = Config::default();
        let mut wizard = Wizard::new(&config);

        // Ollama needs no key and finishes after selecting a model without reasoning.
        assert_eq!(wizard.next_after(Step::Provider), Some(Step::Model));
        assert_eq!(wizard.next_after(Step::Model), None);

        // OpenRouter asks for an API key and finishes with routing.
        wizard.provider_idx = 1;
        assert_eq!(wizard.next_after(Step::Provider), Some(Step::ApiKey));
        assert_eq!(wizard.next_after(Step::Model), Some(Step::Routing));
        assert_eq!(wizard.next_after(Step::Routing), None);

        let config = Config {
            legacy_keys: [(
                "openrouter_api_key".into(),
                crate::ApiKey("example-key".into()),
            )]
            .into(),
            ..Config::default()
        };
        let mut wizard = Wizard::new(&config);
        wizard.provider_idx = 1;
        assert_eq!(wizard.next_after(Step::Provider), Some(Step::Model));
    }

    fn setup_model(reasoning: bool) -> ModelInfo {
        ModelInfo {
            video: Default::default(),
            image: Default::default(),
            id: "example/model".into(),
            name: None,
            created_at: None,
            context_length: None,
            max_completion_tokens: None,
            capabilities: ModelCapabilities {
                reasoning,
                ..Default::default()
            },
            categories: vec![ModelCategory::Chat],
            pricing: Default::default(),
        }
    }

    #[test]
    fn model_picker_shows_reference_prices_and_features() {
        use flashmind_types::llm::{ReferencePricing, ReferencePricingSource};
        use rust_decimal::Decimal;
        let mut model = setup_model(true);
        model.capabilities.images = true;
        model.capabilities.tool_calling = true;
        model.categories.push(ModelCategory::Tts);
        model.pricing.reference = Some(ReferencePricing {
            source: ReferencePricingSource::OpenRouter,
            prompt: Some(Decimal::new(1, 6)),
            completion: Some(Decimal::new(5, 6)),
        });
        let models = [model];
        let text: Vec<String> = ModelPicker::new(&models)
            .lines(120)
            .iter()
            .map(ToString::to_string)
            .collect();
        let row = text.iter().find(|line| line.contains("example/model"));
        let row = row.unwrap();
        assert!(row.contains("~$1/M"));
        assert!(row.contains("~$5/M"));
        assert!(row.ends_with("chat, tools, reasoning, vision, tts"));
        assert!(text.iter().any(|line| line.contains("~ reference prices")));
    }

    #[test]
    fn model_picker_excludes_media_only_models_even_when_searching() {
        let models: Vec<ModelInfo> = [
            vec![ModelCategory::ImageGeneration],
            vec![ModelCategory::Chat],
            vec![ModelCategory::VideoGeneration],
            vec![
                ModelCategory::Chat,
                ModelCategory::Vision,
                ModelCategory::ImageGeneration,
            ],
            vec![ModelCategory::Tts],
            vec![ModelCategory::Stt],
        ]
        .into_iter()
        .map(|categories| ModelInfo {
            categories,
            ..setup_model(false)
        })
        .collect();
        let mut picker = ModelPicker::new(&models);
        assert_eq!(picker.filtered, [1, 3]);
        picker.query = "example".into();
        picker.refilter();
        assert_eq!(picker.filtered, [1, 3]);
    }

    #[test]
    fn model_picker_orders_newest_first_and_keeps_order_when_searching() {
        use chrono::DateTime;
        use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        let models: Vec<ModelInfo> = [
            ("unknown/z", None),
            ("dated/old", Some(100)),
            ("dated/z", Some(300)),
            ("dated/a", Some(300)),
            ("unknown/a", None),
        ]
        .into_iter()
        .map(|(id, created)| ModelInfo {
            id: id.into(),
            created_at: created.and_then(|timestamp| DateTime::from_timestamp(timestamp, 0)),
            ..setup_model(false)
        })
        .collect();
        let mut picker = ModelPicker::new(&models);
        assert_eq!(picker.filtered, [3, 2, 1, 4, 0]);

        for c in "dated".chars() {
            picker.handle_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
        assert_eq!(picker.filtered, [3, 2, 1]);
        picker.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert!(matches!(
            picker.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(Pick::Chosen(2))
        ));

        for _ in 0..5 {
            picker.handle_key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE));
        }
        assert_eq!(picker.filtered, [3, 2, 1, 4, 0]);
        assert!(matches!(
            picker.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(Pick::Chosen(3))
        ));
    }

    #[test]
    fn wizard_includes_reasoning_only_when_supported() {
        let config = Config::default();
        let mut wizard = Wizard::new(&config);
        wizard.models = vec![setup_model(true)];
        wizard.model_idx = Some(0);
        wizard.reasoning_idx = 6;
        assert_eq!(wizard.next_after(Step::Model), Some(Step::Reasoning));
        assert_eq!(wizard.next_after(Step::Reasoning), None);
        let reasoning = |wizard: &Wizard| {
            let mut doc = "reasoning = \"low\"".parse().unwrap();
            wizard.edit_config(&mut doc).unwrap();
            let config: Config = toml::from_str(&doc.to_string()).unwrap();
            config.reasoning
        };
        assert_eq!(reasoning(&wizard), Some(ReasoningLevel::Max));

        wizard.models[0].capabilities.reasoning = false;
        assert_eq!(wizard.next_after(Step::Model), None);
        assert_eq!(reasoning(&wizard), None);
    }

    /// `text` as setup saves it after the user picked the provider at
    /// `provider_idx` and `example/model`.
    fn saved(wizard: &mut Wizard, provider_idx: usize, text: &str) -> String {
        wizard.provider_idx = provider_idx;
        wizard.models = vec![setup_model(false)];
        wizard.model_idx = Some(0);
        let mut doc = text.parse().unwrap();
        wizard.edit_config(&mut doc).unwrap();
        doc.to_string()
    }

    #[test]
    fn setup_changes_only_its_own_settings() {
        let text = r#"# My settings.
model = "ollama:old"  # the daily one
reasoning = "high"
openai_api_key = "old-spelling"
openai_base_url = "https://example.com/v1"
pet = "off"
future_setting = 3

# Kept for later.
[providers.venice]
api_key = "example-venice-key"

[openrouter]
routing = { zdr = true, order = ["example"] }  # privacy
"#;
        let mut config: Config = crate::config::parse_config(text).unwrap();
        config.endpoint_override.api_key = Some(crate::ApiKey("example-openai-key".into()));
        let output = saved(&mut Wizard::new(&config), 3, text);
        assert_eq!(
            output,
            text.replace("ollama:old", "openai:example/model")
                .replace("reasoning = \"high\"\n", "")
                .replace("openai_api_key = \"old-spelling\"\n", "")
                + "\n[providers.openai]\napi_key = \"example-openai-key\"\n"
        );

        let config: Config = crate::config::parse_config(text).unwrap();
        let mut wizard = Wizard::new(&config);
        wizard.entered_key = Some("example-openrouter-key".into());
        wizard.routing = Some(ProviderPreferences {
            zdr: Some(false),
            sort: Some(ProviderSort::Price),
            ..Default::default()
        });
        let output = saved(&mut wizard, 1, text);
        for kept in [
            "# My settings.",
            "# the daily one",
            "future_setting = 3",
            "# Kept for later.",
            "# privacy",
            "old-spelling",
        ] {
            assert!(output.contains(kept), "{kept}: {output}");
        }
        let routing = toml::from_str::<Config>(&output)
            .unwrap()
            .openrouter
            .routing;
        let routing = routing.unwrap();
        assert_eq!(routing.zdr, Some(false));
        assert_eq!(routing.sort, Some(ProviderSort::Price));
        assert_eq!(routing.order, ["example"]);
    }

    #[test]
    fn setup_leaves_one_spelling_of_each_setting_in_an_old_file() {
        for (index, (_, provider)) in PROVIDERS.iter().enumerate().skip(1) {
            let text = format!(
                "# Mine.\n{provider}_api_key = \"old\"  # secret\nauto_compact_tokens = 80000\n\
                 fal_api_key = \"fal\"\n"
            );
            let config: Config = crate::config::parse_config(&text).unwrap();
            assert_eq!(config.api_key_for(provider), Some("old"));

            // No new key: the file keeps its spelling, and nothing is doubled.
            let output = saved(&mut Wizard::new(&config), index, &text);
            assert_eq!(output.matches("\"old\"").count(), 1, "{output}");
            assert!(output.starts_with("# Mine.\n"), "{output}");
            let reloaded: Config = crate::config::parse_config(&output).unwrap();
            assert_eq!(reloaded.api_key_for(provider), Some("old"));

            let mut wizard = Wizard::new(&config);
            wizard.entered_key = Some("new".into());
            let output = saved(&mut wizard, index, &text);
            assert!(!output.contains("\"old\""), "{output}");
            let reloaded: Config = crate::config::parse_config(&output).unwrap();
            assert_eq!(reloaded.api_key_for(provider), Some("new"));
            assert_eq!(reloaded.api_key_for(&"fal".parse().unwrap()), Some("fal"));
            assert_eq!(reloaded.global_auto_compact().tokens, Some(80000));
        }
    }

    #[test]
    fn a_first_setup_keeps_the_examples_in_their_sections() {
        let text = "# model = \"ollama:example\"\n\n# [autocompact]\n# enable = true\n";
        let config = Config::default();
        for (text, expected) in [
            (
                "",
                "model = \"anthropic:example/model\"\n\n[providers.anthropic]\napi_key = \"k\"\n"
                    .to_owned(),
            ),
            (
                text,
                format!(
                    "model = \"anthropic:example/model\"\n{text}\n[providers.anthropic]\napi_key = \"k\"\n"
                ),
            ),
        ] {
            let mut wizard = Wizard::new(&config);
            wizard.entered_key = Some("k".into());
            assert_eq!(saved(&mut wizard, 2, text), expected);
        }
    }

    #[test]
    fn values_from_the_environment_are_not_saved() {
        let text = "anthropic_api_key = \"in-the-file\"\n";
        let mut config: Config = crate::config::parse_config(text).unwrap();
        config.openai_base_url = Some("https://env.example/v1".into());
        config.ollama_url = Some("http://env.example".into());
        config
            .env_keys
            .insert("anthropic".into(), crate::ApiKey("env-key".into()));
        let output = saved(&mut Wizard::new(&config), 2, text);
        assert!(!output.contains("env"), "{output}");
        assert!(output.contains("in-the-file"), "{output}");
    }

    #[test]
    fn flags_are_saved_for_the_selected_provider() {
        use clap::Parser;
        let cli = crate::Cli::try_parse_from([
            "flsh",
            "setup",
            "--api-key",
            "flag-key",
            "--base-url",
            "https://proxy.example/v1",
        ])
        .unwrap();
        let config = cli.apply_provider_overrides(Config::default());
        for (index, (_, provider)) in PROVIDERS.iter().enumerate() {
            let mut wizard = Wizard::new(&config);
            wizard.provider_idx = index;
            assert!(!wizard.applies(Step::ApiKey), "{provider}");
            let saved: Config = toml::from_str(&saved(&mut wizard, index, "")).unwrap();
            assert_eq!(
                saved.api_key_for(provider),
                (*provider != Provider::Ollama).then_some("flag-key")
            );
            let openai = *provider == Provider::OpenAi;
            assert_eq!(saved.api_key_for(&Provider::OpenAi).is_some(), openai);
            assert_eq!(saved.openai_base_url.is_some(), openai);
        }
    }
}
