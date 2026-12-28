//! Splits a shell command line into its simple commands.
//!
//! Two readings of the same text fail in opposite directions:
//! [`plain_commands`] gives up on anything it does not fully understand, so it
//! can support a decision to allow a command. [`literal_commands`] finds every
//! command it can see, so it can only support a decision to stop one.

use crate::protected::{command_words, is_shell, program_name};

/// Levels of substitutions, `bash -c`, `ssh host` and similar looked into.
const MAX_DEPTH: usize = 32;

/// Words that come before a command without being one.
const KEYWORDS: &[&str] = &[
    "if", "then", "elif", "else", "fi", "while", "until", "do", "done", "esac", "!", "{", "}",
    "function", "coproc",
];

/// The commands of `command` when it is only plain words and quoted text
/// joined by `&&`, `||`, `;`, `|` or newlines. Redirections, expansions, globs,
/// assignments, comments and shell keywords give `None`.
pub fn plain_commands(command: &str) -> Option<Vec<Vec<String>>> {
    let mut commands = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut word: Option<String> = None;
    // An operator such as `&&` still needs a command after it.
    let mut expects_command = true;
    let mut chars = command.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' => words.extend(word.take()),
            '\'' | '"' => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next()? {
                        end if end == c => break,
                        '$' | '`' | '\\' if c == '"' => return None,
                        other => word.push(other),
                    }
                }
            }
            '\n' | ';' | '&' | '|' => {
                words.extend(word.take());
                let doubled = c != '\n' && chars.next_if_eq(&c).is_some();
                if (c == '&' && !doubled) || (c == ';' && doubled) {
                    return None;
                }
                if words.is_empty() {
                    if c != '\n' {
                        return None;
                    }
                    continue;
                }
                commands.push(std::mem::take(&mut words));
                expects_command = matches!(c, '&' | '|');
            }
            '$' | '`' | '\\' | '(' | ')' | '{' | '}' | '<' | '>' | '*' | '?' | '[' | ']' => {
                return None;
            }
            '~' | '#' | '!' if word.is_none() => return None,
            '=' if words.is_empty() => return None,
            c if c.is_control() => return None,
            c => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    if !words.is_empty() {
        commands.push(words);
    } else if expects_command {
        return None;
    }
    let keyword = |words: &Vec<String>| {
        KEYWORDS.contains(&words[0].as_str())
            || matches!(words[0].as_str(), "for" | "case" | "select" | "time")
    };
    (!commands.iter().any(keyword)).then_some(commands)
}

/// Every command that `command` visibly runs, also inside control flow,
/// substitutions, `bash -c` and `ssh host`. A command behind a wrapper such as
/// `sudo` is given twice: as written, and without the wrapper. Expansions stay
/// as written, and redirections and here-documents are left out.
pub fn literal_commands(command: &str) -> Vec<Vec<String>> {
    let mut found = Vec::new();
    collect(command, 0, &mut found);
    found
}

fn collect(command: &str, depth: usize, found: &mut Vec<Vec<String>>) {
    let mut raw = Vec::new();
    read(command, depth, &mut raw);
    for words in raw {
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let inner = command_words(&refs);
        let wrapped = inner.len() < refs.len();
        let inner: Vec<String> = inner.iter().map(|word| word.to_string()).collect();
        // `env -S` can have its command in the same word.
        let mut scripts = Vec::new();
        if refs.iter().any(|word| program_name(word) == "env") {
            scripts.extend(refs.iter().filter_map(|word| {
                word.strip_prefix("-S")
                    .or_else(|| word.strip_prefix("--split-string="))
                    .map(str::to_owned)
            }));
        }
        found.push(words);
        for script in scripts.iter().filter(|_| depth < MAX_DEPTH) {
            collect(script, depth + 1, found);
        }
        let Some(first) = inner.first().filter(|_| wrapped) else {
            continue;
        };
        // The script of `bash -c` and `ssh host` is one quoted word.
        if first.contains(|c: char| c.is_whitespace() || ";&|$`(".contains(c)) {
            if depth < MAX_DEPTH {
                collect(first, depth + 1, found);
            }
        } else {
            found.push(inner);
        }
    }
}

fn read(command: &str, depth: usize, found: &mut Vec<Vec<String>>) {
    let mut reader = Reader {
        chars: command.chars().collect(),
        at: 0,
        depth,
        found,
    };
    while reader.at < reader.chars.len() {
        reader.commands();
    }
}

/// What the word after a redirection is.
enum Target {
    File,
    /// The last line of a here-document.
    Document {
        tabs: bool,
    },
    /// The text of `<<<`.
    Text,
}

struct Reader<'a> {
    chars: Vec<char>,
    at: usize,
    depth: usize,
    found: &'a mut Vec<Vec<String>>,
}

impl Reader<'_> {
    fn next(&mut self) -> Option<char> {
        let c = self.chars.get(self.at).copied();
        self.at += usize::from(c.is_some());
        c
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    /// Reads the commands between parentheses. Past the depth limit the text
    /// is read as if they were not there.
    fn nested(&mut self) {
        if self.depth < MAX_DEPTH {
            self.depth += 1;
            self.commands();
            self.depth -= 1;
        }
    }

    /// Reads the rest of `((...))` after its first parenthesis, where `<<` is
    /// a shift. False, with nothing read, when it is a subshell instead: its
    /// second parenthesis is then not closed right before another one.
    fn arithmetic(&mut self) -> bool {
        if self.peek() != Some('(') {
            return false;
        }
        let mut open = 0;
        for (offset, c) in self.chars[self.at..].iter().enumerate() {
            match c {
                '(' => open += 1,
                ')' => open -= 1,
                _ => {}
            }
            if open == 0 {
                let end = self.at + offset + 1;
                if self.chars.get(end) != Some(&')') {
                    return false;
                }
                while self.at < end {
                    if let Some(c) = self.next() {
                        self.expansion(c, &mut String::new());
                    }
                }
                self.at = self.at.max(end + 1);
                return true;
            }
        }
        false
    }

    /// Skips a here-document and gives its text. Without its last line it is
    /// not skipped: reading data as commands is the safe mistake.
    fn document(&mut self, end: &str, tabs: bool) -> Option<String> {
        let rest: String = self.chars[self.at..].iter().collect();
        let mut text = String::new();
        for line in rest.split_inclusive('\n') {
            self.at += line.chars().count();
            let bare = line.trim_end_matches(['\r', '\n']);
            let bare = if tabs {
                bare.trim_start_matches('\t')
            } else {
                bare
            };
            if bare == end {
                return Some(text);
            }
            text.push_str(line);
        }
        self.at -= rest.chars().count();
        None
    }

    /// Reads the commands that the shell runs to expand `text`, which it does
    /// not read as commands.
    fn expansions(&mut self, text: &str) {
        let mut reader = Reader {
            chars: text.chars().collect(),
            at: 0,
            depth: self.depth,
            found: self.found,
        };
        while let Some(c) = reader.next() {
            if c == '\\' {
                reader.next();
            } else {
                reader.expansion(c, &mut String::new());
            }
        }
    }

    /// Reads commands until the text ends or an unmatched `)` closes them.
    fn commands(&mut self) {
        let mut words: Vec<String> = Vec::new();
        let mut word: Option<String> = None;
        // The next word is the target of a redirection.
        let mut target = None;
        // The word has a quote or a backslash.
        let mut quoted = false;
        // The here-documents that start after this line, by their last line,
        // whether leading tabs count and whether that line is quoted, and the
        // text this line reads.
        let mut documents: Vec<(String, bool, bool)> = Vec::new();
        let mut input: Vec<String> = Vec::new();
        let mut line_start = self.found.len();
        loop {
            let c = self.next();
            let ends_word = c.is_none_or(|c| " \t\n;&|()<>".contains(c));
            if ends_word && let Some(done) = word.take() {
                let descriptor =
                    matches!(c, Some('<' | '>')) && done.chars().all(|c| c.is_ascii_digit());
                // The name in `function f {` and `coproc f {` is not a command
                // that takes the brace.
                if done == "{" && words.len() == 1 && target.is_none() {
                    self.found.push(std::mem::take(&mut words));
                }
                let keyword = words.is_empty() && KEYWORDS.contains(&done.as_str());
                match target.take() {
                    Some(Target::Document { tabs }) => documents.push((done, tabs, quoted)),
                    Some(Target::Text) => input.push(done),
                    Some(Target::File) => {}
                    None if !descriptor && !keyword => words.push(done),
                    None => {}
                }
            }
            quoted = !ends_word && (quoted || c.is_some_and(|c| "'\"\\".contains(c)));
            if c.is_none_or(|c| "\n;&|()".contains(c)) {
                // `&>` redirects both streams; it does not end the command.
                if c == Some('&') && self.peek() == Some('>') {
                    continue;
                }
                target = None;
                if !words.is_empty() {
                    self.found.push(std::mem::take(&mut words));
                }
            }
            if matches!(c, None | Some('\n')) {
                for (end, tabs, quoted) in documents.drain(..) {
                    let text = self.document(&end, tabs);
                    if let Some(text) = text.as_ref().filter(|_| !quoted) {
                        self.expansions(text);
                    }
                    input.extend(text);
                }
                // What a shell reads is a script.
                let line = &self.found[line_start..];
                let runs = line.iter().flatten().any(|w| is_shell(w) || w == "ssh");
                for script in input.drain(..).filter(|_| runs) {
                    if self.depth < MAX_DEPTH {
                        read(&script, self.depth + 1, self.found);
                    }
                }
                line_start = self.found.len();
            }
            match c {
                None | Some(')') => return,
                Some('(') => {
                    if !self.arithmetic() {
                        self.nested();
                    }
                }
                Some(c @ ('<' | '>')) => {
                    let start = self.at;
                    while self.peek().is_some_and(|c| "<>&|".contains(c)) {
                        self.at += 1;
                    }
                    target = Some(match (c, self.at - start, self.peek()) {
                        ('<', 1, next) if self.chars[start] == '<' => {
                            let tabs = next == Some('-');
                            self.at += usize::from(tabs);
                            Target::Document { tabs }
                        }
                        ('<', 2, _) => Target::Text,
                        _ => Target::File,
                    });
                }
                Some('#') if word.is_none() => {
                    while self.peek().is_some_and(|c| c != '\n') {
                        self.at += 1;
                    }
                }
                Some('\\') => match self.next() {
                    Some('\n') | None => {}
                    Some(c) => word.get_or_insert_default().push(c),
                },
                Some('\'') => {
                    let word = word.get_or_insert_default();
                    while let Some(c) = self.next().filter(|&c| c != '\'') {
                        word.push(c);
                    }
                }
                Some('"') => {
                    let word = word.get_or_insert_default();
                    while let Some(c) = self.next().filter(|&c| c != '"') {
                        match c {
                            '\\' if self.peek().is_some_and(|c| "\\\"$`".contains(c)) => {
                                word.extend(self.next());
                            }
                            c => self.expansion(c, word),
                        }
                    }
                }
                Some('$') if self.peek() == Some('\'') => {
                    self.at += 1;
                    self.escaped(word.get_or_insert_default());
                }
                // `$"..."` is translated text, read like other quoted text.
                Some('$') if self.peek() == Some('"') => {}
                Some(c) if !ends_word => self.expansion(c, word.get_or_insert_default()),
                Some(_) => {}
            }
        }
    }

    /// Adds the rest of `$'...'` to `word`, with its escapes replaced.
    fn escaped(&mut self, word: &mut String) {
        while let Some(c) = self.next().filter(|&c| c != '\'') {
            if c != '\\' {
                word.push(c);
                continue;
            }
            let Some(kind) = self.next() else { return };
            let (radix, most) = match kind {
                'x' => (16, 2),
                'u' => (16, 4),
                'U' => (16, 8),
                '0'..='7' => (8, 3),
                _ => {
                    word.push(match kind {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        other => other,
                    });
                    continue;
                }
            };
            // The first octal digit is part of the number.
            self.at -= usize::from(radix == 8);
            let digits: String = self.chars[self.at..]
                .iter()
                .take(most)
                .take_while(|c| c.is_digit(radix))
                .collect();
            self.at += digits.len();
            word.extend(
                u32::from_str_radix(&digits, radix)
                    .ok()
                    .and_then(char::from_u32),
            );
        }
    }

    /// Adds `c` to `word`. When it starts a substitution, the commands in it
    /// are read and its text is kept as written.
    fn expansion(&mut self, c: char, word: &mut String) {
        let start = self.at - 1;
        if c == '$' && self.peek() == Some('(') {
            self.at += 1;
            if !self.arithmetic() {
                self.nested();
            }
        } else if c == '$' && self.peek() == Some('{') {
            // A default value can hold a substitution. The text is copied below.
            while let Some(c) = self.next().filter(|&c| c != '}') {
                self.expansion(c, &mut String::new());
            }
        } else if c == '`' {
            let mut inner = String::new();
            while let Some(c) = self.next().filter(|&c| c != '`') {
                inner.push(c);
            }
            if self.depth < MAX_DEPTH {
                read(&inner, self.depth + 1, self.found);
            }
        }
        word.extend(&self.chars[start..self.at]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_commands_split_on_operators_and_join_quotes() {
        assert_eq!(
            plain_commands("cd /tmp && git commit -m \"fix; pkill x\" | tee 'a b'\"c\"; ls\n")
                .unwrap(),
            [
                vec!["cd", "/tmp"],
                vec!["git", "commit", "-m", "fix; pkill x"],
                vec!["tee", "a bc"],
                vec!["ls"],
            ]
        );
        assert_eq!(
            plain_commands("git show HEAD~1 --format=%H").unwrap(),
            [["git", "show", "HEAD~1", "--format=%H"]]
        );
    }

    #[test]
    fn plain_commands_refuse_everything_else() {
        for command in [
            "",
            "ls > f",
            "ls $X",
            "ls *",
            "ls `x`",
            "ls $(x)",
            "FOO=1 ls",
            "ls 'a",
            "ls \"$X\"",
            "ls &",
            "ls & rm x",
            "ls &&",
            "ls |",
            "| ls",
            "ls ;; ls",
            "(ls)",
            "{ ls; }",
            "ls a?",
            "ls ~/x",
            "ls # x",
            "! ls",
            "if x; then y; fi",
            "ls \\x",
            "for x in y; do z; done",
            "ls {a,b}",
            "ls \u{1b}x",
        ] {
            assert_eq!(plain_commands(command), None, "{command}");
        }
    }

    #[test]
    fn literal_commands_see_through_syntax_and_wrappers() {
        for (command, expected) in [
            ("a 2>&1 >out <in b & c", vec!["a b", "c"]),
            ("if a; then b; else c; fi", vec!["a", "b", "c"]),
            (
                "echo \"$(a \"$(b)\")\" c",
                vec!["b", "a $(b)", "echo $(a \"$(b)\") c"],
            ),
            ("sudo -u x a b", vec!["sudo -u x a b", "a b"]),
            ("bash -c 'a; b' c", vec!["bash -c a; b c", "a", "b"]),
            ("diff <(a) <(b)", vec!["diff", "a", "b"]),
            ("a \\\n b # c; d\ne", vec!["a b", "e"]),
            ("echo ${#x} '$(a)'", vec!["echo ${#x} $(a)"]),
            // Not here-documents: quoted, arithmetic, and one without an end.
            ("echo \"<<x\"\nb\nx", vec!["echo <<x", "b", "x"]),
            ("echo '<<x'\nb\nx", vec!["echo <<x", "b", "x"]),
            ("echo $((1<<2))\nb\n2", vec!["echo $((1<<2))", "b", "2"]),
            ("((a = 1 << b))\nb\nb", vec!["b", "b"]),
            ("echo a # <<x\nb\nx", vec!["echo a", "b", "x"]),
            ("cat <<x\nb", vec!["cat", "b"]),
            (
                "cat <<-'x y' <<z | c\nb\n\tx y\nb\nz\nd",
                vec!["cat", "c", "d"],
            ),
            (
                "echo $(cat <<x\nb\nx\n) c",
                vec!["cat", "echo $(cat <<x\nb\nx\n) c"],
            ),
            // The shell expands a here-document with a plain last line.
            (
                "cat <<x\n$(a) `b` ; c\n\\$(d) '$(e)'\nx",
                vec!["cat", "a", "b", "e"],
            ),
            ("cat <<'x'\n$(a)\nx", vec!["cat"]),
            ("cat <<\\x\n$(a)\nx", vec!["cat"]),
            ("cat <<\"x\"\n$(a)\nx", vec!["cat"]),
            ("cat 'q' <<x\n$(a)\nx", vec!["cat q", "a"]),
            ("sudo -Eu root a b", vec!["sudo -Eu root a b", "a b"]),
            ("sudo -uroot a b", vec!["sudo -uroot a b", "a b"]),
            ("env -iu X a b", vec!["env -iu X a b", "a b"]),
            // `$((` that is a subshell in a substitution.
            ("echo $((a); b)", vec!["a", "b", "echo $((a); b)"]),
            // Text that a shell reads is a script.
            ("bash <<x\na; b\nx\nc", vec!["bash", "a", "b", "c"]),
            ("cat <<x | sudo sh -s\na\nx", vec!["cat", "sudo sh -s", "a"]),
            ("bash <<< 'a b'", vec!["bash", "a b"]),
            (
                "bash -euo pipefail -c 'a b'",
                vec!["bash -euo pipefail -c a b", "a b"],
            ),
            (
                "bash +o history --rcfile f -c 'a b'",
                vec!["bash +o history --rcfile f -c a b", "a b"],
            ),
            ("env -i -S 'a b'", vec!["env -i -S a b", "a b"]),
            ("env '-Sa b'", vec!["env -Sa b", "a b"]),
            (
                "env '--split-string=a b'",
                vec!["env --split-string=a b", "a b"],
            ),
            ("$'\\x70\\153\\u0069ll' $'a\\'b' c", vec!["pkill a'b c"]),
            ("echo \"$'a\" b", vec!["echo $'a b"]),
            ("$\"a\" b", vec!["a b"]),
            ("function f { a b; }; f", vec!["f", "a b", "f"]),
            ("function f() { a; }", vec!["f", "a"]),
            ("coproc a b", vec!["a b"]),
            ("coproc X { a b; }", vec!["X", "a b"]),
            ("a\u{a0}b\u{b}c d", vec!["a\u{a0}b\u{b}c d"]),
            ("doas -u x a b", vec!["doas -u x a b", "a b"]),
            ("setsid -w a b", vec!["setsid -w a b", "a b"]),
        ] {
            let found: Vec<String> = literal_commands(command)
                .iter()
                .map(|words| words.join(" "))
                .collect();
            assert_eq!(found, expected, "{command}");
        }
    }

    #[test]
    fn deep_nesting_ends() {
        let mut command = "x".to_owned();
        for _ in 0..40 {
            command = format!("sudo bash -c {command:?}");
            if command.len() > 100_000 {
                break;
            }
        }
        literal_commands(&command);
        literal_commands(&"$(".repeat(2_000));
    }
}
