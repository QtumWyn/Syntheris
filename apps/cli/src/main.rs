use std::io;
use syntheris_cli::terminal::run;

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();

    run(stdin.lock(), stdout.lock())
}