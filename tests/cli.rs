use std::process::Command;

fn tebure(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_tebure"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn version_goes_to_stdout() {
    let out = tebure(&["--version"]);
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("tebure {}\n", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn usage_errors_exit_2_with_empty_stdout() {
    for args in [&[][..], &["in.mp4"], &["--unknown"]] {
        let out = tebure(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
    }
}
