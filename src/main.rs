use clap::Parser;

/// Video stabilization without a camera profile.
///
/// Under development: no command is available yet.
#[derive(Parser)]
#[command(version, arg_required_else_help = true)]
struct Cli {}

fn main() {
    Cli::parse();
}
