//! Keeps secrets out of the errors of an MCP server.

use super::session::SessionServerConfig;

const HIDDEN: &str = "[redacted]";
/// Shorter values, such as `1` or `on`, say nothing secret.
const MIN_SECRET: usize = 4;

/// `text` with every URL cut down to its scheme and host. User names, paths
/// and queries of a server's URL can all hold a secret.
pub fn without_url_details(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("://") {
        let (before, url) = rest.split_at(at + 3);
        let end = url
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '`' | '<' | '>'))
            .unwrap_or(url.len());
        let (url, after) = url.split_at(end);
        out.push_str(before);
        if url.contains('@') {
            // A password can hold any character, so the host is not certain.
            out.push_str(HIDDEN);
        } else if let Some(host) = url.find(['/', '?', '#', '\\']) {
            out.push_str(&url[..host]);
            out.push('/');
            if url.len() > host + 1 {
                out.push_str(HIDDEN);
            }
        } else {
            out.push_str(url);
        }
        rest = after;
    }
    out + rest
}

/// `text` without control characters, URL details, the values of `server`'s
/// environment, and the secrets in its arguments and in flsh's environment.
pub(super) fn without_secrets(text: &str, server: &SessionServerConfig) -> String {
    let own = std::env::vars_os()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
        .filter(|(name, _)| names_a_secret(name))
        .map(|(_, value)| value);
    let mut secrets: Vec<String> = server
        .env
        .values()
        .cloned()
        .chain(own)
        .chain(secrets_in_args(&server.args))
        // A key file spans lines, and the text can hold only some of them.
        .flat_map(|value| value.lines().map(printable).collect::<Vec<_>>())
        .filter(|value| value.len() >= MIN_SECRET)
        .collect();
    // Longest first, so a value inside another one does not split it.
    secrets.sort_by_key(|value| std::cmp::Reverse(value.len()));
    let mut text = printable(text);
    for secret in &secrets {
        text = text.replace(secret.as_str(), HIDDEN);
    }
    without_url_details(&text)
}

/// The values in `args` whose flag, variable or header says that they are
/// secret, as in `--token X`, `TOKEN=X` and `Authorization: Bearer X`.
pub fn secrets_in_args(args: &[String]) -> Vec<String> {
    let mut secrets = Vec::new();
    for (at, arg) in args.iter().enumerate() {
        let named = ['=', ':'].iter().find_map(|&separator| {
            let (name, value) = arg.split_once(separator)?;
            names_a_secret(name).then_some(value.trim())
        });
        let flag = at.checked_sub(1).and_then(|at| args.get(at));
        let flagged = flag.is_some_and(|flag| {
            flag.starts_with('-') && !flag.contains('=') && names_a_secret(flag)
        });
        for value in named.into_iter().chain(flagged.then_some(arg.as_str())) {
            // The scheme before a credential, as in `Bearer X`, is not secret.
            secrets.extend(
                value
                    .split_once(' ')
                    .map(|(_, rest)| rest.trim().to_owned()),
            );
            secrets.push(value.to_owned());
        }
    }
    secrets
}

fn names_a_secret(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    ["key", "token", "secret", "password", "auth", "credential"]
        .iter()
        .any(|word| name.contains(word))
}

fn printable(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control() || *c == '\n')
        .collect::<String>()
        .trim()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_keep_only_the_scheme_and_host() {
        for (text, expected) in [
            ("no address", "no address"),
            ("at http://127.0.0.1:9", "at http://127.0.0.1:9"),
            (
                "for url (https://example.com/s/abc123?key=xyz) failed",
                "for url (https://example.com/[redacted] failed",
            ),
            (
                "https://example.com?key=xyz",
                "https://example.com/[redacted]",
            ),
            (
                "postgres://user:p/w,d@db/x and https://example.com/",
                "postgres://[redacted] and https://example.com/",
            ),
        ] {
            assert_eq!(without_url_details(text), expected);
        }
    }

    #[test]
    fn values_of_the_environment_and_secret_flags_are_hidden() {
        let server = SessionServerConfig {
            env: [
                ("A", "hunter2"),
                ("B", "hunter2-longer"),
                ("C", "first line\nsecond line"),
                ("D", "1"),
            ]
            .map(|(name, value)| (name.into(), value.into()))
            .into(),
            args: [
                "--api-key",
                "flagged",
                "--token=inline",
                "server.py",
                "--header",
                "Authorization: Bearer in-a-header",
                "--header=X-Api-Key: joined",
            ]
            .map(String::from)
            .into(),
            ..Default::default()
        };
        assert_eq!(
            without_secrets(
                "1 hunter2-longer hunter2 hun\x1bter2\nsecond line\nflagged inline server.py in-a-header joined",
                &server
            ),
            "1 [redacted] [redacted] [redacted]\n[redacted]\n[redacted] [redacted] server.py [redacted] [redacted]"
        );
    }
}
