use crate::session::{Session, SessionReply};
use crate::spectroscopy::{write_record, write_trace_line};
use std::io::{self, BufRead, Write};
use strong_force::{ExecutionOutcome, GluonId};

// A separate CLI ingestion ceiling, including room for CRLF. Impulse's 128-byte
// expression limit is still enforced by the parser on the original line.
pub const MAX_TERMINAL_LINE_BYTES: usize = 4096;

pub fn write_banner<W: Write>(output: &mut W) -> io::Result<()> {
    writeln!(output, "\n========================================")?;
    writeln!(output, "          S Y N T H E R I S")?;
    writeln!(output, "========================================")?;
    writeln!(output, "Maximum intelligence. Minimum matter.\n")?;
    writeln!(output, "[ONLINE]  Strong Force")?;
    writeln!(output, "[EXCITED] Impulse")?;
    writeln!(output, "[DORMANT] Core (not loaded)\n")?;
    writeln!(output, "Enter /help for available commands.\n")
}

pub fn write_reply<W: Write>(output: &mut W, reply: &SessionReply) -> io::Result<()> {
    match reply {
        SessionReply::Empty => Ok(()),
        SessionReply::Help => {
            writeln!(output, "Available commands:")?;
            for line in [
                "  /help          Display available commands",
                "  /status        Subsystem and trace status",
                "  /gluons        Registered Gluons",
                "  /capabilities  Advertised capabilities",
                "  /trace on      Show observed execution events",
                "  /trace off     Hide console execution events",
                "  /metrics       Session dispatch statistics",
                "  /reset         Reset metrics (not request IDs)",
                "  /exit          Terminate the session",
                "",
                "Supported arithmetic: +, -, *, / (one binary operator).",
                "Signed 64-bit integers only. Division must produce an exact integer.",
                "Use --trace-file NEW_FILE.ndjson at startup to record events.",
            ] {
                writeln!(output, "{line}")?;
            }
            Ok(())
        }
        SessionReply::Exit => writeln!(output, "Syntheris > Session terminated."),
        SessionReply::UnknownCommand => writeln!(output, "Unknown command. Enter /help."),
        SessionReply::RequestIdsExhausted => {
            writeln!(output, "Request identifier space exhausted.")
        }
        SessionReply::Status(status) => {
            writeln!(
                output,
                "Strong Force: online | Registered Gluons: {}/6",
                status.registered
            )?;
            writeln!(output, "Core: not loaded by this CLI")?;
            writeln!(
                output,
                "Console trace: {} | File recording: {}",
                status.trace_enabled, status.recording
            )
        }
        SessionReply::Gluons(entries) => {
            writeln!(output, "Registered Gluons:")?;
            for descriptor in entries.iter().flatten() {
                writeln!(output, "  {}", descriptor.id.as_str())?;
            }
            Ok(())
        }
        SessionReply::Capabilities(entries) => {
            writeln!(output, "Advertised capabilities:")?;
            for descriptor in entries.iter().flatten() {
                for capability in descriptor.capabilities {
                    writeln!(output, "  {:?} -> {}", capability, descriptor.id.as_str())?;
                }
            }
            Ok(())
        }
        SessionReply::Metrics(metrics) => {
            writeln!(
                output,
                "Requests: {} | Resolved: {} | Unsupported: {} | Invalid: {}",
                metrics.requests, metrics.resolved, metrics.unsupported, metrics.invalid
            )?;
            writeln!(
                output,
                "Ambiguous: {} | Budget exceeded: {} | Failed: {} | Mediation errors: {}",
                metrics.ambiguous, metrics.budget_exceeded, metrics.failed, metrics.dispatch_failed
            )?;
            if let (Some(min), Some(mean), Some(max)) =
                (metrics.min_ns, metrics.mean_ns(), metrics.max_ns)
            {
                writeln!(
                    output,
                    "Dispatch latency (ns): min={min} mean={mean} max={max}"
                )?;
            } else {
                writeln!(output, "Dispatch latency: no samples")?;
            }
            writeln!(
                output,
                "Includes synchronous tracing when enabled; excludes terminal and file I/O."
            )
        }
        SessionReply::Reset => writeln!(
            output,
            "Session metrics reset. Request identifiers preserved."
        ),
        SessionReply::Trace(enabled) => writeln!(
            output,
            "Console execution tracing {}.",
            if *enabled { "enabled" } else { "disabled" }
        ),
        SessionReply::DispatchFailed(error) => writeln!(
            output,
            "Syntheris [Strong Force] > Mediation error: {error:?}"
        ),
        SessionReply::Computation(response) => {
            match response.source {
                GluonId::Impulse => write!(output, "Syntherisᴵᴹᴾᵁᴸˢᴱ > ")?,
                source => write!(output, "Syntheris [{}] > ", source.as_str())?,
            }
            match &response.outcome {
                ExecutionOutcome::Resolved(value) => writeln!(output, "{value}"),
                ExecutionOutcome::Unsupported => writeln!(output, "Unsupported computation."),
                ExecutionOutcome::Invalid => {
                    writeln!(output, "Invalid expression or arithmetic operation.")
                }
                ExecutionOutcome::Ambiguous => writeln!(output, "Ambiguous computation."),
                ExecutionOutcome::BudgetExceeded => writeln!(output, "Expression budget exceeded."),
                ExecutionOutcome::Failed => writeln!(output, "Computation failed."),
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum LineState {
    Eof,
    Ready,
    TooLong,
}

/// Consume and drain a whole input line, retaining at most the configured limit
/// plus CRLF. Invalid UTF-8 is dealt with separately, before dispatch.
fn read_bounded_line<R: BufRead>(input: &mut R, buffer: &mut Vec<u8>) -> io::Result<LineState> {
    buffer.clear();
    let cap = MAX_TERMINAL_LINE_BYTES + 2;
    let mut exceeded = false;
    let mut seen = false;
    loop {
        let available = match input.fill_buf() {
            Ok(data) => data,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            break;
        }
        seen = true;
        let newline = available.iter().position(|&byte| byte == b'\n');
        let consumed = newline.map_or(available.len(), |i| i + 1);
        let remaining = cap - buffer.len();
        if consumed > remaining {
            exceeded = true;
        }
        if !exceeded {
            buffer.extend_from_slice(&available[..consumed]);
        }
        input.consume(consumed);
        if newline.is_some() {
            break;
        }
    }
    if !seen {
        return Ok(LineState::Eof);
    }
    if exceeded {
        return Ok(LineState::TooLong);
    }
    if buffer.last() == Some(&b'\n') {
        buffer.pop();
        if buffer.last() == Some(&b'\r') {
            buffer.pop();
        }
    }
    if buffer.len() > MAX_TERMINAL_LINE_BYTES {
        Ok(LineState::TooLong)
    } else {
        Ok(LineState::Ready)
    }
}

pub fn run<R: BufRead, W: Write>(input: R, output: W) -> io::Result<()> {
    run_with_trace(input, output, None)
}

pub fn run_with_trace<R: BufRead, W: Write>(
    mut input: R,
    mut output: W,
    mut trace: Option<&mut dyn Write>,
) -> io::Result<()> {
    let mut session = Session::new()
        .map_err(|error| io::Error::other(format!("Initialization failed: {error:?}")))?;
    session.set_recording(trace.is_some());
    let mut line = Vec::with_capacity(MAX_TERMINAL_LINE_BYTES + 2);
    write_banner(&mut output)?;
    if trace.is_some() {
        writeln!(
            output,
            "[SPECTROSCOPY] Recording execution events (no expressions/results)."
        )?;
    }
    loop {
        write!(output, "Wyn > ")?;
        output.flush()?;
        match read_bounded_line(&mut input, &mut line)? {
            LineState::Eof => {
                writeln!(output)?;
                break;
            }
            LineState::TooLong => {
                writeln!(
                    output,
                    "Syntheris [CLI] > Input exceeds terminal byte limit."
                )?;
                continue;
            }
            LineState::Ready => {}
        }
        let text = match std::str::from_utf8(&line) {
            Ok(text) => text,
            Err(_) => {
                writeln!(output, "Syntheris [CLI] > Invalid UTF-8 input.")?;
                continue;
            }
        };
        let reply = session.handle_line(text);
        // Never report a trace if no instrumentation produced it.
        if session.last_trace().dropped() != 0 {
            return Err(io::Error::other(
                "Trace capacity exceeded; recording stopped rather than presenting an incomplete trace",
            ));
        }
        if session.trace_enabled() {
            for record in session.last_trace().iter() {
                write_trace_line(&mut output, record)?;
            }
        }
        if let Some(writer) = trace.as_deref_mut() {
            for record in session.last_trace().iter() {
                write_record(writer, record)?;
            }
            writer.flush()?;
        }
        write_reply(&mut output, &reply)?;
        if matches!(reply, SessionReply::Exit) {
            break;
        }
    }
    output.flush()
}
