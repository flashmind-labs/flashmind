//! `[[command_rules]]`: which shell commands run, ask the user, or never run.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use flashmind_tools::shell_words::{literal_commands, plain_commands};
use flashmind_types::ToolCall;
use flashmind_types::tool::{GateAnswer, GateAsk, GateDecision, ToolGate};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::tool_log::ToolCallLog;

/// Other names of the `exec` tool, which other harnesses use. A gate sees the
/// name the model wrote, so the rules apply to these as well.
pub const EXEC_ALIASES: [&str; 3] = ["bash_exec", "bash", "command"];

/// A question waits this long for its answer.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);

/// Programs that run other programs or any code, or delete files. Allowing
/// one of them by prefix would allow far more than the command in question.
const TOO_BROAD: &[&str] = &[
    "bash",
    "sh",
    "zsh",
    "dash",
    "fish",
    "ksh",
    "eval",
    "exec",
    "command",
    "builtin",
    "source",
    ".",
    "env",
    "sudo",
    "doas",
    "su",
    "ssh",
    "xargs",
    "nohup",
    "setsid",
    "nice",
    "timeout",
    "stdbuf",
    "node",
    "nodejs",
    "bun",
    "deno",
    "npx",
    "bunx",
    "uvx",
    "ruby",
    "perl",
    "php",
    "lua",
    "Rscript",
    "julia",
    "osascript",
    "pwsh",
    "awk",
    "find",
    "rm",
];

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum RuleAction {
    Allow,
    Ask,
    Deny,
}

/// What to do with commands that start with the words of `prefix`. An empty
/// prefix matches every command.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CommandRule {
    pub prefix: Vec<String>,
    pub action: RuleAction,
    /// Shown to the user in the question, and to the model in a refusal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl CommandRule {
    /// Whether `words` start with the prefix, word for word.
    fn matches_exactly(&self, words: &[String]) -> bool {
        words.starts_with(&self.prefix)
    }

    /// Like [`Self::matches_exactly`], but the program may be written as a
    /// path, and options may come before each word, as in `git -C dir push`.
    fn matches(&self, words: &[String]) -> bool {
        let Some((program, rest)) = self.prefix.split_first() else {
            return true;
        };
        let Some((first, mut words)) = words.split_first() else {
            return false;
        };
        if first != program && first.rsplit('/').next() != Some(program.as_str()) {
            return false;
        }
        for wanted in rest {
            loop {
                words = match words {
                    [word, after @ ..] if word == wanted => {
                        words = after;
                        break;
                    }
                    // An option's value may follow it as its own word.
                    [option, value, after @ ..]
                        if option.starts_with('-')
                            && !option.contains('=')
                            && !value.starts_with('-')
                            && value != wanted =>
                    {
                        after
                    }
                    // `cargo +nightly` names a toolchain.
                    [option, after @ ..] if option.starts_with(['-', '+']) => after,
                    _ => return false,
                };
            }
        }
        true
    }

    fn describe(&self) -> String {
        let name = match self.prefix.as_slice() {
            [] => "the rule for every command".to_owned(),
            prefix => format!("the rule for `{}`", prefix.join(" ")),
        };
        match &self.reason {
            Some(reason) => format!("{name}: {reason}"),
            None => name,
        }
    }
}

/// The rule that decides about `command`, if any does.
///
/// Each part of the command goes by its longest matching prefix, and by the
/// stricter rule when two are as long. Any `deny` that matches wins over that.
/// The command then goes by its strictest part. `allow` only counts when the
/// whole command is plain words, so it never covers a redirection or `$(...)`.
fn decide<'a>(rules: &'a [CommandRule], command: &str) -> Option<&'a CommandRule> {
    let plain = plain_commands(command);
    let mut parts = literal_commands(command);
    // The two readings must not differ, but nothing is allowed unseen if they
    // do.
    for words in plain.iter().flatten() {
        if !parts.contains(words) {
            parts.push(words.clone());
        }
    }
    if parts.is_empty() {
        parts.push(Vec::new());
    }
    parts
        .iter()
        .filter_map(|words| {
            // A part behind a wrapper is not in the plain reading.
            let is_plain = plain.as_ref().is_some_and(|plain| plain.contains(words));
            rules
                .iter()
                .filter(|rule| match rule.action {
                    RuleAction::Allow => is_plain && rule.matches_exactly(words),
                    RuleAction::Ask | RuleAction::Deny => rule.matches(words),
                })
                .max_by_key(|rule| {
                    let denies = rule.action == RuleAction::Deny;
                    (denies, rule.prefix.len(), rule.action)
                })
        })
        .max_by_key(|rule| rule.action)
}

/// The prefix to offer as an `allow` rule for `command`, which `asked` holds
/// up. `None` when no short prefix would let the whole command run.
fn suggested_prefix(
    rules: &[CommandRule],
    asked: &CommandRule,
    command: &str,
) -> Option<Vec<String>> {
    let commands = plain_commands(command)?;
    let words = commands.iter().find(|words| asked.matches_exactly(words))?;
    let prefix: Vec<String> = words
        .iter()
        .take_while(|word| !word.starts_with('-'))
        .take(asked.prefix.len().max(1) + 1)
        .cloned()
        .collect();
    let program = prefix.first()?.rsplit('/').next()?;
    if TOO_BROAD.contains(&program)
        || program.starts_with("python")
        || (prefix.len() == 1 && words.len() > 1 && program == "git")
        || words.get(1).is_some_and(|word| word.starts_with('+'))
    {
        return None;
    }
    let mut rules = rules.to_vec();
    rules.push(allow(&prefix));
    decide(&rules, command)
        .is_some_and(|rule| rule.action == RuleAction::Allow)
        .then_some(prefix)
}

fn allow(prefix: &[String]) -> CommandRule {
    CommandRule {
        prefix: prefix.to_vec(),
        action: RuleAction::Allow,
        reason: None,
    }
}

/// What the user can answer to a [`Question`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    Once,
    /// Also the same command again in this session.
    Session,
    /// Also every command with the offered prefix, saved in `config.toml`.
    Always,
    No,
    /// Refuse, and end the turn.
    Stop,
}

/// A command that waits for the user.
#[derive(Debug)]
pub struct Question {
    #[cfg_attr(not(feature = "acp"), allow(dead_code))]
    pub call_id: String,
    pub command: String,
    pub reason: String,
    /// The prefix [`Answer::Always`] would allow, when it can be offered.
    pub prefix: Option<Vec<String>>,
    answer: oneshot::Sender<Answer>,
    save: fn(&CommandRule) -> Result<()>,
}

pub type Questions = mpsc::UnboundedReceiver<Question>;

impl Question {
    /// The answers to offer, in order, with their labels.
    pub fn choices(&self) -> Vec<(Answer, String)> {
        let mut choices = vec![
            (Answer::Once, "Yes, once".to_owned()),
            (
                Answer::Session,
                "Yes, and do not ask again for this exact command in this session".to_owned(),
            ),
        ];
        if let Some(prefix) = &self.prefix {
            choices.push((
                Answer::Always,
                format!(
                    "Yes, and always allow commands that start with `{}`",
                    prefix.join(" ")
                ),
            ));
        }
        choices.push((Answer::No, "No, continue without it".to_owned()));
        choices.push((Answer::Stop, "No, and stop".to_owned()));
        choices
    }

    /// The call was cancelled, so nobody waits for the answer.
    pub fn is_stale(&self) -> bool {
        self.answer.is_closed()
    }

    /// Gives `answer` to the call. Returns what the user must know when a rule
    /// could not be saved. It still holds for this session.
    pub fn answer(self, answer: Answer) -> Option<String> {
        let notice = match (&answer, &self.prefix) {
            (Answer::Always, Some(prefix)) => (self.save)(&allow(prefix)).err().map(|error| {
                format!(
                    "The rule for `{}` holds only for this session. It could not be saved: {error:#}",
                    prefix.join(" ")
                )
            }),
            _ => None,
        };
        let _ = self.answer.send(answer);
        notice
    }
}

/// The rules and what the user allowed so far.
struct Approvals {
    rules: Mutex<Vec<CommandRule>>,
    /// Commands allowed for the session.
    commands: Mutex<HashSet<String>>,
    save: fn(&CommandRule) -> Result<()>,
}

/// Checks shell commands against the command rules.
pub struct ExecGate {
    approvals: Arc<Approvals>,
    /// Who answers questions. Without anyone, a command that must ask is
    /// refused.
    questions: Option<mpsc::UnboundedSender<Question>>,
    log: Option<ToolCallLog>,
}

impl ExecGate {
    pub fn new(rules: Vec<CommandRule>, log: Option<ToolCallLog>) -> Self {
        Self {
            approvals: Arc::new(Approvals {
                rules: Mutex::new(rules),
                commands: Mutex::default(),
                save: save_rule,
            }),
            questions: None,
            log,
        }
    }

    /// Send questions to the returned receiver instead of refusing.
    pub fn ask(&mut self) -> Questions {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.questions = Some(sender);
        receiver
    }

    fn question(
        &self,
        call: &ToolCall,
        command: &str,
        reason: String,
        prefix: Option<Vec<String>>,
    ) -> GateDecision {
        let refused = format!(
            "Not run: this command needs the user's approval ({reason}), and nobody can give it in this run. \
             Do not work around it. Continue without it, or say what is needed."
        );
        let Some(questions) = &self.questions else {
            return GateDecision::Deny(refused);
        };
        let (sender, receiver) = oneshot::channel();
        let question = Question {
            call_id: call.id.clone(),
            command: command.to_owned(),
            reason,
            prefix: prefix.clone(),
            answer: sender,
            save: self.approvals.save,
        };
        if questions.send(question).is_err() {
            return GateDecision::Deny(refused);
        }
        let approvals = self.approvals.clone();
        let command = command.to_owned();
        let answer = async move {
            let Ok(answer) = receiver.await else {
                return GateAnswer::Deny(refused);
            };
            match answer {
                Answer::No | Answer::Stop => {
                    return GateAnswer::Deny(
                        "Not run: the user refused this command. Do not work around it.".to_owned(),
                    );
                }
                Answer::Once => {}
                Answer::Session => {
                    lock(&approvals.commands).insert(command);
                }
                Answer::Always => approvals.always(prefix.unwrap_or_default(), command),
            }
            GateAnswer::Allow
        };
        GateDecision::Ask(GateAsk {
            answer: Box::pin(answer),
            timeout: ANSWER_TIMEOUT,
        })
    }
}

impl Approvals {
    /// Allows `prefix` from now on. The question saved the rule.
    fn always(&self, prefix: Vec<String>, command: String) {
        lock(&self.commands).insert(command);
        if prefix.is_empty() {
            return;
        }
        lock(&self.rules).push(allow(&prefix));
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

fn save_rule(rule: &CommandRule) -> Result<()> {
    crate::config::update_config(|doc| add_rule(doc, rule))
}

/// Adds `rule` to the `[[command_rules]]` of `config.toml`.
fn add_rule(doc: &mut toml_edit::DocumentMut, rule: &CommandRule) -> Result<()> {
    let rules = doc
        .entry("command_rules")
        .or_insert(toml_edit::Item::ArrayOfTables(Default::default()))
        .as_array_of_tables_mut()
        .context("command_rules in config.toml is not a list of [[command_rules]] tables")?;
    let mut table = toml_edit::Table::new();
    table["prefix"] = toml_edit::value(rule.prefix.iter().collect::<toml_edit::Array>());
    table["action"] = toml_edit::value("allow");
    rules.push(table);
    Ok(())
}

#[async_trait]
impl ToolGate for ExecGate {
    async fn check(&self, call: &ToolCall) -> GateDecision {
        if let Some(log) = &self.log {
            log.check(call).await;
        }
        if call.name != "exec" && !EXEC_ALIASES.contains(&call.name.as_str()) {
            return GateDecision::Allow;
        }
        let Some(command) = call.arguments.get("command").and_then(|c| c.as_str()) else {
            return GateDecision::Allow;
        };
        let (reason, prefix) = {
            let rules = lock(&self.approvals.rules);
            let Some(rule) = decide(&rules, command) else {
                return GateDecision::Allow;
            };
            match rule.action {
                RuleAction::Allow => return GateDecision::Allow,
                RuleAction::Ask => (rule.describe(), suggested_prefix(&rules, rule, command)),
                RuleAction::Deny => {
                    return GateDecision::Deny(format!(
                        "Not run: forbidden by {}. Do not work around it.",
                        rule.describe()
                    ));
                }
            }
        };
        if lock(&self.approvals.commands).contains(command) {
            return GateDecision::Allow;
        }
        self.question(call, command, reason, prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rules(text: &str) -> Vec<CommandRule> {
        text.lines()
            .map(|line| {
                let mut words = line.split_whitespace().map(str::to_owned);
                let action = match words.next().unwrap().as_str() {
                    "allow" => RuleAction::Allow,
                    "ask" => RuleAction::Ask,
                    _ => RuleAction::Deny,
                };
                CommandRule {
                    prefix: words.collect(),
                    action,
                    reason: None,
                }
            })
            .collect()
    }

    fn action(rules: &[CommandRule], command: &str) -> Option<RuleAction> {
        decide(rules, command).map(|rule| rule.action)
    }

    #[test]
    fn the_longest_prefix_decides_and_a_deny_always_wins() {
        let rules = rules(
            "ask\nallow git status\nask git push\nallow git push origin\ndeny git push origin main\nallow ls\ndeny curl\nallow curl localhost",
        );
        use RuleAction::*;
        for (command, expected) in [
            ("git status -s", Allow),
            ("git push", Ask),
            ("git push origin topic", Allow),
            ("git push origin main", Deny),
            ("curl localhost", Deny),
            ("ls && git status", Allow),
            // Every part must be allowed.
            ("ls && make", Ask),
            ("ls | curl x", Deny),
            // An allow never covers what the plain reading cannot follow.
            ("ls > /etc/passwd", Ask),
            ("ls $(make)", Ask),
            ("X=1 git status", Ask),
            ("> file", Ask),
            // The program's path is free for the strict actions only.
            ("/usr/bin/curl x", Deny),
            ("./ls", Ask),
            // Strict actions see through wrappers and options.
            ("sudo curl x", Deny),
            ("sudo ls", Ask),
            ("bash -c 'curl x'", Deny),
            ("git -C dir push origin main", Deny),
            ("git --no-pager -c a=b push origin main", Deny),
        ] {
            assert_eq!(action(&rules, command), Some(expected), "{command}");
        }
    }

    #[test]
    fn options_do_not_hide_a_subcommand() {
        let rules = rules("deny git push\ndeny cargo publish\ndeny gh repo delete");
        for command in [
            "git --no-pager push origin main",
            "git -p push",
            "git -p -C dir push",
            "git -C push push",
            "cargo --locked publish",
            "cargo --config a=b publish",
            "gh repo --yes delete x",
            "gh -R a/b repo delete",
            "cargo +nightly publish",
            "sudo -Eu root git push",
            "sudo -uroot git push",
            "sudo --user root git push",
            "cat <<x\n$(git push)\nx",
        ] {
            assert_eq!(action(&rules, command), Some(RuleAction::Deny), "{command}");
        }
        for command in [
            "git log push",
            "git commit -m push",
            "gh repo view delete",
            "cat <<'x'\n$(git push)\nx",
        ] {
            assert_eq!(action(&rules, command), None, "{command}");
        }
    }

    #[test]
    fn an_allow_never_passes_a_part_that_was_not_checked() {
        let rules = rules("ask\nallow echo");
        for command in [
            "echo \"<<x\"\nrm -rf src",
            "echo '<<x'\nrm -rf src\nx",
            "echo a\nrm -rf src",
        ] {
            assert_eq!(action(&rules, command), Some(RuleAction::Ask), "{command}");
        }
    }

    #[test]
    fn commands_without_a_matching_rule_are_left_alone() {
        let rules = rules("ask git push\ndeny rm");
        for command in [
            "git commit -m push",
            "git log push",
            "echo rm",
            "cargo test",
        ] {
            assert_eq!(action(&rules, command), None, "{command}");
        }
        assert_eq!(action(&[], "rm -rf x"), None);
    }

    #[test]
    fn a_prefix_is_offered_only_when_it_is_narrow_and_enough() {
        let everything = rules("ask");
        let suggest = |rules: &[CommandRule], command: &str| {
            let asked = decide(rules, command).unwrap();
            suggested_prefix(rules, asked, command).map(|prefix| prefix.join(" "))
        };
        assert_eq!(
            suggest(&everything, "cargo test -p x"),
            Some("cargo test".into())
        );
        assert_eq!(suggest(&everything, "ls -la"), Some("ls".into()));
        for command in [
            "cargo +nightly test",
            "python3 x.py",
            "bash x.sh",
            "rm x",
            "sudo ls",
            "git -C x push",
            "ls > f",
            "ls && make",
        ] {
            assert_eq!(suggest(&everything, command), None, "{command}");
        }
        let push = rules("ask git push");
        assert_eq!(
            suggest(&push, "git push origin x"),
            Some("git push origin".into())
        );
        assert_eq!(suggest(&push, "git push"), None);
    }

    fn call(name: &str, command: &str) -> ToolCall {
        ToolCall {
            id: "1".into(),
            name: name.into(),
            arguments: json!({"command": command, "confirmed": true}),
        }
    }

    fn gate(text: &str) -> ExecGate {
        let mut gate = ExecGate::new(rules(text), None);
        Arc::get_mut(&mut gate.approvals).unwrap().save = |_| Ok(());
        gate
    }

    #[tokio::test]
    async fn a_run_without_a_user_refuses_and_says_why() {
        let mut rules = rules("ask git push");
        rules[0].reason = Some("shared branch".into());
        let gate = ExecGate::new(rules, None);
        for name in ["exec", "bash", "bash_exec", "command"] {
            let GateDecision::Deny(reason) = gate.check(&call(name, "git push")).await else {
                panic!("{name} was not refused");
            };
            assert!(reason.contains("`git push`: shared branch"), "{reason}");
        }
        let allowed = gate.check(&call("read", "git push")).await;
        assert!(matches!(allowed, GateDecision::Allow));
    }

    async fn asked(
        gate: &ExecGate,
        questions: &mut Questions,
        command: &str,
        answer: Answer,
    ) -> Option<GateAnswer> {
        match gate.check(&call("exec", command)).await {
            GateDecision::Allow => None,
            GateDecision::Deny(reason) => panic!("{reason}"),
            GateDecision::Ask(ask) => {
                let question = questions.try_recv().unwrap();
                assert_eq!(question.command, command);
                assert!(!question.is_stale());
                question.answer(answer);
                Some(ask.answer.await)
            }
        }
    }

    #[tokio::test]
    async fn answers_last_as_long_as_the_user_chose() {
        let mut gate = gate("ask");
        let mut questions = gate.ask();
        let yes = Some(GateAnswer::Allow);
        assert_eq!(
            asked(&gate, &mut questions, "make a", Answer::Once).await,
            yes
        );
        assert_eq!(
            asked(&gate, &mut questions, "make a", Answer::Session).await,
            yes
        );
        assert_eq!(
            asked(&gate, &mut questions, "make a", Answer::No).await,
            None
        );
        assert_eq!(
            asked(&gate, &mut questions, "cargo test x", Answer::Always).await,
            yes
        );
        assert_eq!(
            asked(&gate, &mut questions, "cargo test y", Answer::No).await,
            None
        );
        let refused = asked(&gate, &mut questions, "cargo run", Answer::No).await;
        assert!(matches!(refused, Some(GateAnswer::Deny(_))));
    }

    #[tokio::test]
    async fn a_rule_that_cannot_be_saved_is_reported_and_holds_for_the_session() {
        let mut gate = gate("ask");
        Arc::get_mut(&mut gate.approvals).unwrap().save = |_| anyhow::bail!("disk full");
        let mut questions = gate.ask();
        let GateDecision::Ask(ask) = gate.check(&call("exec", "cargo test x")).await else {
            panic!("no question");
        };
        let notice = questions.try_recv().unwrap().answer(Answer::Always);
        let notice = notice.unwrap();
        assert!(
            notice.contains("`cargo test`") && notice.contains("disk full"),
            "{notice}"
        );
        assert_eq!(ask.answer.await, GateAnswer::Allow);
        let next = gate.check(&call("exec", "cargo test y")).await;
        assert!(matches!(next, GateDecision::Allow));
    }

    #[tokio::test]
    async fn a_question_nobody_takes_is_refused() {
        let mut gate = gate("ask");
        let mut questions = gate.ask();
        let GateDecision::Ask(ask) = gate.check(&call("exec", "make")).await else {
            panic!("no question");
        };
        drop(questions.try_recv().unwrap());
        assert!(matches!(ask.answer.await, GateAnswer::Deny(_)));
        drop(questions);
        let refused = gate.check(&call("exec", "make")).await;
        assert!(matches!(refused, GateDecision::Deny(_)));
    }

    #[tokio::test]
    async fn calls_are_still_logged() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log");
        let log = ToolCallLog::open(&path).await.unwrap();
        let gate = ExecGate::new(rules("deny make"), Some(log));
        gate.check(&call("exec", "make")).await;
        gate.check(&call("read", "x")).await;
        assert_eq!(std::fs::read_to_string(path).unwrap().lines().count(), 2);
    }

    #[test]
    fn a_saved_rule_reads_back_next_to_the_others() {
        let text = "# kept\nmodel = \"a:b\"\n\n[[command_rules]]\nprefix = []\naction = \"ask\"\n";
        let mut doc = text.parse().unwrap();
        let rule = rules("allow cargo test").remove(0);
        add_rule(&mut doc, &rule).unwrap();
        let text = doc.to_string();
        assert!(text.starts_with("# kept\n"));
        let config: crate::config::Config = toml::from_str(&text).unwrap();
        assert_eq!(config.command_rules.len(), 2);
        assert_eq!(config.command_rules[1], rule);
    }
}
