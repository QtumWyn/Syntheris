use std::io::{self, BufRead, Write};
use strong_force::{ExecutionOutcome, GluonId};
use crate::session::{Session, SessionReply};

pub fn write_banner<W: Write>(output: &mut W) -> io::Result<()> {
    writeln!(output)?;
    writeln!(output, "========================================")?;
    writeln!(output, "          S Y N T H E R I S")?;
    writeln!(output, "========================================")?;
    writeln!(output, "Maximum intelligence. Minimum matter.")?;
    writeln!(output)?;
    writeln!(output, "[ONLINE]  Strong Force")?;
    writeln!(output, "[EXCITED] Impulse")?;
    writeln!(output, "[DORMANT] Core (not loaded)")?;
    writeln!(output)?;
    writeln!(output, "Enter /help for available commands.")?;
    writeln!(output)
}

pub fn write_reply<W: Write>(
    output: &mut W,
    reply: &SessionReply,
) -> io::Result<()> {
    match reply {
        SessionReply::Empty => Ok(()),

        SessionReply::Help => {
            writeln!(output, "Available commands:")?;
            writeln!(output, "  /help  Display available commands")?;
            writeln!(output, "  /exit  Terminate the session")?;
            writeln!(output)?;
            writeln!(output, "Supported arithmetic:")?;
            writeln!(output, "  Addition       +")?;
            writeln!(output, "  Subtraction    -")?;
            writeln!(output, "  Multiplication *")?;
            writeln!(output, "  Division       /")?;
            writeln!(output)?;
            writeln!(output, "Signed 64-bit integers only.")?;
            writeln!(output, "Division must produce an exact integer.")
        }

        SessionReply::Exit => {
            writeln!(output, "Syntheris > Session terminated.")
        }

        SessionReply::UnknownCommand => {
            writeln!(output, "Unknown command. Enter /help.")
        }

        SessionReply::RequestIdsExhausted => {
            writeln!(output, "Request identifier space exhausted.")
        }

        SessionReply::DispatchFailed(error) => {
            writeln!(
                output,
                "Syntheris [Strong Force] > Mediation error: {error:?}"
            )
        }

        SessionReply::Computation(response) => {
            // Derive the displayed signature from actual
            // response provenance.

            match response.source {
                GluonId::Impulse => {
                    write!(output, "Syntherisᴵᴹᴾᵁᴸˢᴱ > ")?;
                }

                source => {
                    write!(output, "Syntheris [{}] > ", source.as_str())?;
                }
            }

            match &response.outcome {
                ExecutionOutcome::Resolved(value) => {
                    writeln!(output, "{value}")
                }

                ExecutionOutcome::Unsupported => {
                    writeln!(output, "Unsupported computation.")
                }

                ExecutionOutcome::Invalid => {
                    writeln!(output, "Invalid expression or arithmetic operation.")
                }

                ExecutionOutcome::Ambiguous => {
                    writeln!(output, "Ambiguous computation.")
                }

                ExecutionOutcome::BudgetExceeded => {
                    writeln!(output, "Expression budget exceeded.")
                }

                ExecutionOutcome::Failed => {
                    writeln!(output, "Computation failed.")
                }
            }
        }
    }
}

pub fn run<R: BufRead, W: Write>(
    mut input: R,
    mut output: W,
) -> io::Result<()> {
    let mut session = Session::new()
        .map_err(|error| {
            io::Error::other(
                format!("Initialization failed: {error:?}")
            )
        })?;

    // Reuse one input buffer throughout the session.
    let mut line = String::with_capacity(256);

    write_banner(&mut output)?;

    loop {
        write!(output, "Wyn > ")?;
        output.flush()?;

        line.clear();

        // Handle EOF, including Ctrl+D.
        if input.read_line(&mut line)? == 0 {
            writeln!(output)?;
            break;
        }

        // Remove the terminal line ending without
        // trimming the arithmetic expression itself.
        if line.ends_with('\n') {
            line.pop();

            if line.ends_with('\r') {
                line.pop();
            }
        }

        let reply = session.handle_line(&line);

        write_reply(&mut output, &reply)?;

        if matches!(&reply, SessionReply::Exit) {
            break;
        }
    }

    output.flush()
}
