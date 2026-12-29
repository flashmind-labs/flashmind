//! The commands that `ssh_exec` may run in read-only mode.

use crate::shell_words::plain_commands;

/// Options that a command may get. Commands not named in [`options`] are
/// refused, also when they are harmless with most arguments.
enum Options {
    /// The command cannot write or run anything, whatever its options are.
    Any,
    /// Only these: single letters, alone or together as in `-nr`, and words
    /// such as `-name` or `--since`.
    Only {
        letters: &'static str,
        words: &'static [&'static str],
    },
}

fn options(program: &str) -> Option<Options> {
    Some(match program {
        "cat" | "cut" | "df" | "du" | "free" | "grep" | "head" | "id" | "ls" | "lsblk"
        | "lscpu" | "nproc" | "ps" | "pwd" | "readlink" | "realpath" | "stat" | "tail" | "tr"
        | "uptime" | "wc" | "who" | "whoami" => Options::Any,
        // Not `-S`, which sets the host name on some systems.
        "uname" => Options::Only {
            letters: "aimnoprsv",
            words: &[],
        },
        // Not `-o` (writes), `-T` or a long option.
        "sort" => Options::Only {
            letters: "bcdfghikMnrstuVz,.",
            words: &[],
        },
        // Not `-exec`, `-ok`, `-delete`, `-fprint` or `-fls`.
        "find" => Options::Only {
            // The units of a size such as `-10M`.
            letters: "cwbkMG",
            words: &[
                "-name",
                "-iname",
                "-path",
                "-ipath",
                "-type",
                "-size",
                "-empty",
                "-mtime",
                "-mmin",
                "-newer",
                "-user",
                "-group",
                "-perm",
                "-maxdepth",
                "-mindepth",
                "-prune",
                "-not",
                "-o",
                "-a",
                "-print",
                "-ls",
            ],
        },
        // Not `-K` (closes sockets) or `-D` (writes).
        "ss" => Options::Only {
            letters: "aeilmnoprstuwx",
            words: &[],
        },
        // Not `--vacuum-*`, `--rotate` or `--cursor-file`.
        "journalctl" => Options::Only {
            letters: "abeknopqrux",
            words: &["--since", "--until", "--no-pager", "--unit", "--lines"],
        },
        // Not `-H` (runs `ssh`). `check_command` limits the subcommand.
        "systemctl" => Options::Only {
            letters: "aln",
            words: &["--all", "--failed", "--lines", "--no-pager", "--type"],
        },
        _ => return None,
    })
}

const SYSTEMCTL_SUBCOMMANDS: &[&str] = &[
    "status",
    "show",
    "cat",
    "is-active",
    "is-enabled",
    "is-failed",
    "list-units",
    "list-timers",
];

/// Says why `command` may not run in read-only mode.
pub(super) fn check(command: &str) -> Result<(), String> {
    // A backslash is refused because not every login shell reads it the same
    // way inside single quotes, so a quote could end elsewhere than seen here.
    if command.contains([';', '&', '\n', '\\']) {
        return Err(
            "run one command per call, without `;`, `&`, backslashes or line breaks, \
             also inside quotes"
                .into(),
        );
    }
    let commands = plain_commands(command).ok_or(
        "use only plain words, quoted text and `|`. Redirections, substitutions, \
         variables, assignments and unquoted globs are refused",
    )?;
    commands.iter().try_for_each(|words| check_command(words))
}

fn check_command(words: &[String]) -> Result<(), String> {
    let program = words[0].as_str();
    let Some(options) = options(program) else {
        return Err(format!(
            "`{program}` is not on the list of inspection commands (cat, cut, df, du, find, \
             free, grep, head, id, journalctl, ls, lsblk, lscpu, nproc, ps, pwd, readlink, \
             realpath, sort, ss, stat, systemctl, tail, tr, uname, uptime, wc, who, whoami)"
        ));
    };
    if program == "systemctl"
        && !words
            .get(1)
            .is_some_and(|word| SYSTEMCTL_SUBCOMMANDS.contains(&word.as_str()))
    {
        return Err(format!(
            "`systemctl` needs one of these as its first word: {}",
            SYSTEMCTL_SUBCOMMANDS.join(", ")
        ));
    }
    let Options::Only {
        letters,
        words: allowed,
    } = options
    else {
        return Ok(());
    };
    for word in &words[1..] {
        let Some(cluster) = word.strip_prefix('-') else {
            continue;
        };
        let name = word.split('=').next().unwrap_or(word);
        let known = cluster
            .chars()
            .all(|c| c.is_ascii_digit() || letters.contains(c));
        if !known && !allowed.contains(&name) {
            return Err(format!("`{program}` may not get the option `{word}`"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspection_commands_are_allowed() {
        for command in [
            "ls -la /var/log",
            "cat /etc/hostname",
            "ps aux | grep 'my app' | sort -k3,3 -nr | head -n 5",
            "find /var/log -name '*.log' -mtime -7 -size -10M",
            "sort -t : -k 2 names",
            "du -sh /srv || df -h",
            "ss -tlnp",
            "journalctl -u nginx -n 50 --no-pager --since '1 hour ago'",
            "journalctl -xeu nginx --since=yesterday",
            "systemctl status nginx --no-pager",
        ] {
            assert_eq!(check(command), Ok(()), "{command}");
        }
    }

    #[test]
    fn commands_that_could_write_or_run_something_are_refused() {
        for command in [
            "",
            "rm x",
            "/tmp/ls",
            "ls; rm x",
            "ls & rm x",
            "ls && rm x",
            "ls\nrm x",
            "ls | sh",
            "ls | tee x",
            "ls || rm x",
            "ls > x",
            "ls >> x",
            "cat < x",
            "ls 2>x",
            "ls $(rm x)",
            "ls `rm x`",
            "ls \"$(rm x)\"",
            "cat <(rm x)",
            "X=1 ls",
            "(rm x)",
            // One word for a POSIX shell. For fish the quote goes on.
            "grep 'a\\' '| rm x #'",
            "sudo ls",
            "env ls",
            "xargs rm",
            "awk 'BEGIN{system(\"x\")}'",
            "sed -i s/a/b/ x",
            "sed -n '1w x' y",
            "uniq in out",
            "date -s 12:00",
            "find . -exec rm {} +",
            "find . -execdir rm x",
            "find . -ok rm x",
            "find . -okdir rm x",
            "find . -delete",
            "find . '-delete'",
            "find . -fprint x",
            "find . -fprintf x y",
            "find . -fls x",
            "sort -o x y",
            "sort y -ox",
            "sort -ro x y",
            "sort --output=x y",
            "sort --outp x y",
            "sort --compress-program=x y",
            "sort -T x y",
            "uname -S x",
            "ss -K",
            "ss -tD x",
            "journalctl --rotate",
            "journalctl --vacuum-time=1s",
            "journalctl --cursor-file=x",
            "systemctl",
            "systemctl stop x",
            "systemctl --no-pager stop status",
            "systemctl status x -H host",
        ] {
            assert!(check(command).is_err(), "{command}");
        }
    }
}
