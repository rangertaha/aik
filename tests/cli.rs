//! End-to-end tests of the `aik` binary: output, stderr and exit codes.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use assert_cmd::Command;
use predicates::prelude::*;
use predicates::str::contains;

fn aik() -> Command {
    Command::cargo_bin("aik").unwrap()
}

// --- general ---------------------------------------------------------------

#[test]
fn version_and_help() {
    aik()
        .arg("--version")
        .assert()
        .success()
        .stdout(contains(env!("CARGO_PKG_VERSION")));
    let help = aik().arg("--help").assert().success();
    let stdout = String::from_utf8_lossy(&help.get_output().stdout).into_owned();
    for cmd in ["compute", "matmul", "intent", "learn", "pipeline"] {
        assert!(stdout.contains(cmd), "help is missing {cmd}");
        aik().args([cmd, "--help"]).assert().success();
    }
}

#[test]
fn usage_errors_exit_2() {
    aik().assert().code(2).stderr(contains("Usage"));
    aik().arg("frobnicate").assert().code(2);
    aik().args(["compute", "add", "1"]).assert().code(2);
    aik()
        .args(["compute", "pow", "1", "2"])
        .assert()
        .code(2)
        .stderr(contains("unknown operation"));
    aik().args(["compute", "add", "x", "2"]).assert().code(2);
    aik()
        .args(["compute", "add", "9223372036854775808", "0"])
        .assert()
        .code(2);
    aik().args(["matmul", "--threads", "0"]).assert().code(2);
    aik().args(["learn", "--samples", "abc"]).assert().code(2);
}

// --- compute ---------------------------------------------------------------

#[test]
fn compute_results() {
    for (args, out) in [
        (["add", "2", "3"], "5"),
        (["sub", "2", "3"], "-1"),
        (["mul", "-4", "3"], "-12"),
        (["div", "7", "2"], "3"),
        (["div", "-7", "2"], "-3"),
        (["+", "-1", "-1"], "-2"),
        (["x", "6", "7"], "42"),
        (["ADD", "9223372036854775806", "1"], "9223372036854775807"),
    ] {
        aik()
            .arg("compute")
            .args(args)
            .assert()
            .success()
            .stdout(format!("{out}\n"));
    }
}

#[test]
fn compute_errors_report_errno() {
    aik()
        .args(["compute", "div", "1", "0"])
        .assert()
        .code(1)
        .stdout("")
        .stderr("error: div 1 0: division by zero (errno 22)\n");
    aik()
        .args(["compute", "add", "9223372036854775807", "1"])
        .assert()
        .code(1)
        .stderr(contains("arithmetic overflow (errno 34)"));
    aik()
        .args(["compute", "div", "-9223372036854775808", "-1"])
        .assert()
        .code(1)
        .stderr(contains("errno 34"));
}

// --- matmul ----------------------------------------------------------------

#[test]
fn matmul_results_agree_across_threads() {
    for (size, threads) in [("0", "1"), ("1", "4"), ("65", "3"), ("128", "8")] {
        aik()
            .args(["matmul", "--size", size, "--threads", threads])
            .assert()
            .success()
            .stdout(contains(format!("matmul {size}x{size}")))
            .stdout(contains("max |diff|: 0\n"));
    }
}

// --- intent ----------------------------------------------------------------

#[test]
fn intent_commands() {
    aik()
        .args(["intent", "draw a red pixel at (100, 50)"])
        .assert()
        .success()
        .stdout("intent: DrawPixel(100, 50, red)\nframebuffer 320x200: 1 lit pixel(s)\n");
    aik()
        .args([
            "intent",
            "clear the screen magenta",
            "--width",
            "10",
            "--height",
            "5",
        ])
        .assert()
        .success()
        .stdout(contains("Clear(magenta)"))
        .stdout(contains("50 lit pixel(s)"));
    aik()
        .args(["intent", "draw a black pixel at 1 1"])
        .assert()
        .success()
        .stdout(contains("0 lit pixel(s)"));
}

#[test]
fn intent_errors() {
    aik()
        .args(["intent", "draw a pixel at (320, 0)"])
        .assert()
        .code(1)
        .stderr("error: pixel (320, 0) is outside the 320x200 framebuffer\n");
    aik()
        .args(["intent", "draw a pixel"])
        .assert()
        .code(1)
        .stderr(contains("missing coordinates"));
    aik()
        .args(["intent", "make coffee"])
        .assert()
        .code(1)
        .stderr(contains("unrecognised intent"));
    aik().args(["intent", ""]).assert().code(1);
    aik()
        .args([
            "intent",
            "clear",
            "--width",
            "18446744073709551615",
            "--height",
            "2",
        ])
        .assert()
        .code(1)
        .stderr(contains("too large"));
}

// --- learn -----------------------------------------------------------------

#[test]
fn learn_is_deterministic_and_evolves() {
    let first = aik()
        .arg("learn")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let second = aik()
        .arg("learn")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    assert_eq!(first, second);
    let text = String::from_utf8(first).unwrap();
    assert!(text.contains("evolving rule to x % 2 == 0"));
    assert!(text.ends_with("final: generation 1, confidence 0.981 over 50 observations\n"));
}

#[test]
fn learn_without_samples_keeps_prior() {
    aik()
        .args(["learn", "--samples", "0"])
        .assert()
        .success()
        .stdout("final: generation 0, confidence 0.500 over 0 observations\n");
}

// --- pipeline --------------------------------------------------------------

#[test]
fn pipeline_releases_everything() {
    aik()
        .args(["pipeline", "--tasks", "9", "--size", "24"])
        .assert()
        .success()
        .stdout(contains("ran 13 tasks (9 ML,"))
        .stdout(contains("in_use: 0"))
        .stdout(contains("resources free: 8/8"))
        .stdout(contains("knowledge: input -> "));
    aik()
        .args(["pipeline", "--tasks", "0"])
        .assert()
        .success()
        .stdout(contains("ran 1 tasks (0 ML,"))
        .stdout(contains("knowledge").not());
}

#[test]
fn pipeline_invalid_config_fails() {
    aik()
        .args(["pipeline", "--size", "0"])
        .assert()
        .code(1)
        .stderr(contains("block size and block count must be non-zero"));
    // Regression: size * size * 4 overflowed and panicked.
    aik()
        .args(["pipeline", "--size", "4294967296"])
        .assert()
        .code(1)
        .stderr(contains("block size and block count must be non-zero"));
}
