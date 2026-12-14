use std::io::Cursor;
use strong_force::{DispatchEvent, ExecutionOutcome, GluonId, RequestId, Response};
use syntheris_cli::session::{Session, SessionReply};
use syntheris_cli::terminal::{MAX_TERMINAL_LINE_BYTES, run, run_with_trace};

#[test]
fn diagnostic_commands_preserve_request_ids() {
    let mut session = Session::new().unwrap();
    for command in [
        "/help",
        "/status",
        "/gluons",
        "/capabilities",
        "/metrics",
        "/trace on",
        "/trace off",
        "/reset",
        "/unknown",
    ] {
        assert!(!matches!(
            session.handle_line(command),
            SessionReply::Computation(_)
        ));
        assert_eq!(session.last_trace().iter().count(), 0);
    }
    assert_eq!(
        session.handle_line("12+30"),
        SessionReply::Computation(Response {
            request_id: RequestId(1),
            source: GluonId::Impulse,
            outcome: ExecutionOutcome::Resolved(42)
        })
    );
}

#[test]
fn trace_toggle_and_metrics_reset_are_independent() {
    let mut session = Session::new().unwrap();
    session.handle_line("12+30");
    assert_eq!(session.last_trace().iter().count(), 0);
    assert_eq!(session.handle_line("/trace on"), SessionReply::Trace(true));
    session.handle_line("5/2");
    let trace: Vec<_> = session.last_trace().iter().copied().collect();
    assert_eq!(trace.len(), 9);
    assert_eq!(trace.first().unwrap().event, DispatchEvent::Received);
    assert!(trace.windows(2).all(|w| w[0].elapsed_ns <= w[1].elapsed_ns));
    assert!(trace.iter().all(|r| r.request_id == RequestId(2)));
    session.handle_line("42/0");
    let SessionReply::Metrics(metrics) = session.handle_line("/metrics") else {
        panic!("expected metrics");
    };
    assert_eq!(
        (
            metrics.requests,
            metrics.resolved,
            metrics.unsupported,
            metrics.invalid
        ),
        (3, 1, 1, 1)
    );
    assert_eq!(session.handle_line("/reset"), SessionReply::Reset);
    let SessionReply::Metrics(metrics) = session.handle_line("/metrics") else {
        panic!("expected metrics");
    };
    assert_eq!(metrics.requests, 0);
    assert_eq!(metrics.mean_ns(), None);
    assert!(session.trace_enabled());
    assert_eq!(
        session.handle_line("/trace off"),
        SessionReply::Trace(false)
    );
    assert!(matches!(
        session.handle_line("1+2"),
        SessionReply::Computation(Response {
            request_id: RequestId(4),
            ..
        })
    ));
    assert_eq!(session.last_trace().iter().count(), 0);
}

#[test]
fn recording_is_opt_in_and_independent_of_console_trace() {
    let mut output = Vec::new();
    let mut record = Vec::new();
    let input = Cursor::new(b"/trace off\n256*128\n12+\n/exit\n");
    run_with_trace(input, &mut output, Some(&mut record)).unwrap();
    let text = String::from_utf8(output).unwrap();
    let log = String::from_utf8(record).unwrap();
    assert!(text.contains("Syntherisᴵᴹᴾᵁᴸˢᴱ > 32768"));
    assert!(!text.contains("[TRACE +"));
    assert_eq!(log.lines().count(), 16); // success: 9, parse rejection: 7
    assert!(log.contains("\"event\":\"parsed\""));
    assert!(log.contains("\"event\":\"parse_rejected\""));
    assert!(log.contains("\"status\":\"invalid\""));
    assert!(!log.contains("256*128"));
    assert!(!log.contains("\"result\":"));
}

#[test]
fn terminal_drains_oversize_and_invalid_utf8_without_invocation() {
    let mut input = vec![b'1'; MAX_TERMINAL_LINE_BYTES + 100];
    input.extend_from_slice(b"\n\xff\n/trace on\n12+30\n/exit\n");
    let mut output = Vec::new();
    run(Cursor::new(input), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("Input exceeds terminal byte limit"));
    assert!(text.contains("Invalid UTF-8 input"));
    assert!(text.contains("#1 request_received"));
    assert!(!text.contains("#2 request_received"));
    assert!(text.contains("Syntherisᴵᴹᴾᵁᴸˢᴱ > 42"));
}
