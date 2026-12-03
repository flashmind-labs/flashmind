use std::io::Write;
use std::process::{Command, Stdio};

/// Runs `flsh --prompt -` with `input` on stdin and a config that fails to
/// load, so the run stops right after the prompt is read.
fn run_with_stdin(input: &str) -> String {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("config.toml"), "invalid = [").unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_flsh"))
        .args(["--prompt", "-"])
        .env("FLASHMIND_HOME", directory.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn a_dash_prompt_is_read_from_stdin() {
    assert!(run_with_stdin("").contains("prompt is empty"));
    let error = run_with_stdin("Start the example server.\n");
    assert!(!error.contains("prompt is empty"), "{error}");
}
