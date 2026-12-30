use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Output};

/// Answers every chat request with `Done.`, or an error when it `fails`, and
/// every other one with 404.
fn serve(stream: TcpStream, fails: bool) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream);
    let (mut line, mut length, mut post) = (String::new(), 0, false);
    while reader.read_line(&mut line)? > 2 {
        let lower = line.to_ascii_lowercase();
        post |= lower.starts_with("post ");
        if let Some(value) = lower.strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
        line.clear();
    }
    reader.read_exact(&mut vec![0; length])?;
    let (status, body) = if post && fails {
        ("400 Bad Request", "Example model failure.".to_owned())
    } else if post {
        let chunk = r#"{"id":"x","choices":[{"index":0,"delta":{"content":"Done."},"finish_reason":"stop"}]}"#;
        ("200 OK", format!("data: {chunk}\n\ndata: [DONE]\n\n"))
    } else {
        ("404 Not Found", String::new())
    };
    write!(
        reader.get_mut(),
        "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn run(config: &str, args: &[&str]) -> Output {
    let home = tempfile::tempdir().unwrap();
    std::fs::write(home.path().join("config.toml"), config).unwrap();
    let args: Vec<&str> = [&["--ephemeral"], args].concat();
    run_in(home.path(), &args, false)
}

fn run_in(home: &Path, args: &[&str], fails: bool) -> Output {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || serve(stream, fails));
        }
    });
    Command::new(env!("CARGO_BIN_EXE_flsh"))
        .args(["-m", "openai:example", "--base-url", &url, "--key", "k"])
        .args(["--prompt", "Hello"])
        .args(args)
        .current_dir(home)
        .env("FLASHMIND_HOME", home)
        .env("HOME", home)
        .output()
        .unwrap()
}

#[test]
fn json_output_starts_with_the_session() {
    let output = run("", &["--json"]);
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let id = lines[0]["data"]["session_id"].as_str();
    assert_eq!(lines[0]["type"], "session_started");
    assert!(id.is_some_and(|id| !id.is_empty()), "{stdout}");
    assert_eq!(lines.last().unwrap()["data"], "Done.");
}

#[test]
fn a_typo_and_a_broken_mcp_server_are_reported_and_the_run_goes_on() {
    let broken = r#"
max_agent = 3
[[mcp_servers]]
name = "broken"
command = "/nonexistent/mcp-server"
env = { API_KEY = "example-secret" }
"#;
    let output = run(broken, &[]);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "Done.\n");
    assert!(stderr.contains("max_agent"), "{stderr}");
    assert!(stderr.contains("MCP server 'broken'"), "{stderr}");
    assert!(!stderr.contains("example-secret"), "{stderr}");

    let required = format!("{broken}required = true\n");
    let output = run(&required, &[]);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success());
    assert!(stderr.contains("MCP server 'broken'"), "{stderr}");
}

#[test]
fn a_failed_run_stops_its_servers_and_can_be_resumed() {
    let home = tempfile::tempdir().unwrap();
    // Takes a moment to stop after its input ends, then says that it did.
    let server = format!(
        "import runpy, sys, time\nsys.argv = sys.argv[:1]\nrunpy.run_path({:?})\n\
         time.sleep(0.3)\nopen('stopped', 'w').close()\n",
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../flashmind-tools/src/mcp/test_server.py"
        ),
    );
    std::fs::write(home.path().join("server.py"), server).unwrap();
    let config = "[[mcp_servers]]\nname = 'fixture'\ncommand = 'python3'\n\
                  args = ['server.py']\nrequired = true\n";
    std::fs::write(home.path().join("config.toml"), config).unwrap();
    let output = run_in(home.path(), &["--title-model", "off"], true);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success());
    assert!(
        stderr.contains("Error: ") && stderr.contains("Example model failure."),
        "{stderr}"
    );
    assert!(home.path().join("stopped").exists(), "{stderr}");
    assert!(stderr.contains("Resume: flsh resume "), "{stderr}");
}

#[test]
fn a_failed_sign_in_does_not_print_the_secrets_of_the_url() {
    let home = tempfile::tempdir().unwrap();
    let config = r#"
[[mcp_servers]]
name = "remote"
url = "http://user:example-password@127.0.0.1:9/example-path?key=example-query"
"#;
    std::fs::write(home.path().join("config.toml"), config).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_flsh"))
        .args(["mcp", "login", "remote"])
        .env("FLASHMIND_HOME", home.path())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let mut said = String::from_utf8(output.stderr).unwrap();
    for log in std::fs::read_dir(home.path().join("logs")).unwrap() {
        said += &std::fs::read_to_string(log.unwrap().path()).unwrap();
    }
    assert!(said.contains("OAuth"), "{said}");
    assert!(!said.contains("example-"), "{said}");
}

#[test]
fn the_tools_command_lists_the_tools_a_session_gets() {
    let home = tempfile::tempdir().unwrap();
    let server = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flashmind-tools/src/mcp/test_server.py"
    );
    std::fs::write(
        home.path().join("config.toml"),
        format!(
            "[[mcp_servers]]\nname = 'fixture'\ncommand = 'python3'\nargs = ['{server}']\n\
             [[mcp_servers]]\nname = 'broken'\ncommand = '/nonexistent/mcp-server'\n"
        ),
    )
    .unwrap();
    let list = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_flsh"))
            .args(["-m", "ollama:example"])
            .args(args)
            .current_dir(home.path())
            .env("FLASHMIND_HOME", home.path())
            .env("HOME", home.path())
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{stderr}");
        assert!(stderr.contains("MCP server 'broken'"), "{stderr}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        stdout
            .lines()
            .map(|line| line.split_once('\t').unwrap().0.to_owned())
            .collect::<Vec<_>>()
    };

    let all = list(&["tools"]);
    for name in ["exec", "read", "mcp__fixture__start_agent"] {
        assert!(all.iter().any(|tool| tool == name), "{name}: {all:?}");
    }
    assert!(all.is_sorted(), "{all:?}");
    assert_eq!(list(&["--tools", "read", "tools"]), ["read"]);
}
