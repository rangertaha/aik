//! Executes every `$ aik ...` example in `docs/cli.md` and checks that the
//! documented output (stdout followed by stderr) matches exactly, so the CLI
//! reference cannot drift from the program.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use std::path::Path;

use assert_cmd::Command;

/// Splits a command line on whitespace, honouring double quotes.
fn split_args(line: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut has_token = false;
    for c in line.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                has_token = true;
            }
            c if c.is_whitespace() && !quoted => {
                if has_token {
                    args.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        args.push(cur);
    }
    args
}

struct Example {
    line: usize,
    args: Vec<String>,
    expected: String,
}

fn examples(markdown: &str) -> Vec<Example> {
    let mut out = Vec::new();
    let mut in_console = false;
    let mut current: Option<Example> = None;
    for (n, line) in markdown.lines().enumerate() {
        if line.starts_with("```") {
            in_console = !in_console && line.trim() == "```console";
            out.extend(current.take());
            continue;
        }
        if !in_console {
            continue;
        }
        if let Some(cmd) = line.strip_prefix("$ ") {
            out.extend(current.take());
            let mut args = split_args(cmd);
            assert_eq!(
                args.first().map(String::as_str),
                Some("aik"),
                "line {}: not an aik command",
                n + 1
            );
            args.remove(0);
            current = Some(Example {
                line: n + 1,
                args,
                expected: String::new(),
            });
        } else if let Some(ex) = current.as_mut() {
            ex.expected.push_str(line);
            ex.expected.push('\n');
        }
    }
    out
}

#[test]
fn cli_reference_examples_are_accurate() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/cli.md");
    let markdown = std::fs::read_to_string(&path).unwrap();
    let examples = examples(&markdown);
    assert!(
        examples.len() >= 8,
        "expected the reference to contain examples"
    );

    for ex in examples {
        let output = Command::cargo_bin("aik")
            .unwrap()
            .args(&ex.args)
            .output()
            .unwrap();
        let mut actual = String::from_utf8(output.stdout).unwrap();
        actual.push_str(&String::from_utf8(output.stderr).unwrap());
        // Trailing blank lines in docs and clap's help are not significant.
        assert_eq!(
            actual.trim_end(),
            ex.expected.trim_end(),
            "docs/cli.md:{}: `aik {}`",
            ex.line,
            ex.args.join(" ")
        );
    }
}

#[test]
fn split_args_handles_quotes() {
    assert_eq!(
        split_args(r#"aik intent "a b"  c"#),
        ["aik", "intent", "a b", "c"]
    );
    assert_eq!(split_args(r#"aik intent """#), ["aik", "intent", ""]);
}
