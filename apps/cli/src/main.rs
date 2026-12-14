use std::fs::OpenOptions;
use std::io::{self, Write};
use syntheris_cli::terminal::run_with_trace;

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut trace_file = match args.next() {
        None => None,
        Some(flag) if flag == "--help" => {
            println!(
                "syntheris-cli [--trace-file NEW_FILE.ndjson]\nRecords only execution events, not expressions or results."
            );
            return Ok(());
        }
        Some(flag) if flag == "--trace-file" => {
            let path = args
                .next()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing trace path"))?;
            if args.next().is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Unexpected extra argument",
                ));
            }
            // Never overwrite or append to a previous session's trace.
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let file = options.open(path)?;
            Some(file)
        }
        Some(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Expected --trace-file PATH or --help",
            ));
        }
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_with_trace(
        stdin.lock(),
        stdout.lock(),
        trace_file.as_mut().map(|file| file as &mut dyn Write),
    )
}
