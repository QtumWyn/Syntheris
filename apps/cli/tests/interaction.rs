
use std::io::Cursor;

use impulse::MAX_EXPRESSION_BYTES;

use strong_force::{
    ExecutionOutcome,
    GluonId,
    RequestId,
    Response,
};

use syntheris_cli::{
    session::{Session, SessionReply},
    terminal::run,
};

#[test]
fn session_resolves_arithmetic() {
    let mut session = Session::new().unwrap();

    assert_eq!(
        session.handle_line("256 * 128"),
        SessionReply::Computation(Response {
            request_id: RequestId(1),
            source: GluonId::Impulse,
            outcome: ExecutionOutcome::Resolved(32768),
        })
    );

    assert_eq!(
        session.handle_line("12--30"),
        SessionReply::Computation(Response {
            request_id: RequestId(2),
            source: GluonId::Impulse,
            outcome: ExecutionOutcome::Resolved(42),
        })
    );
}

#[test]
fn session_commands_do_not_consume_request_ids() {
    let mut session = Session::new().unwrap();

    assert_eq!(
        session.handle_line(""),
        SessionReply::Empty
    );

    assert_eq!(
        session.handle_line("   "),
        SessionReply::Empty
    );

    assert_eq!(
        session.handle_line("/help"),
        SessionReply::Help
    );

    assert_eq!(
        session.handle_line("/nonexistent"),
        SessionReply::UnknownCommand
    );

    assert_eq!(
        session.handle_line("/exit"),
        SessionReply::Exit
    );

    assert_eq!(
        session.handle_line("12 + 30"),
        SessionReply::Computation(Response {
            request_id: RequestId(1),
            source: GluonId::Impulse,
            outcome: ExecutionOutcome::Resolved(42),
        })
    );
}

#[test]
fn session_preserves_computation_failures() {
    let mut session = Session::new().unwrap();

    let cases = [
        ("5 / 2", ExecutionOutcome::Unsupported),
        ("42 / 0", ExecutionOutcome::Invalid),
        ("12 +", ExecutionOutcome::Invalid),
        ("2 ^ 8", ExecutionOutcome::Unsupported),
        ("12 + 30 * 2", ExecutionOutcome::Unsupported),
        (
            "9223372036854775807 + 1",
            ExecutionOutcome::Invalid,
        ),
    ];

    for (index, (expression, expected)) in
        cases.into_iter().enumerate()
    {
        assert_eq!(
            session.handle_line(expression),
            SessionReply::Computation(Response {
                request_id: RequestId(index as u64 + 1),
                source: GluonId::Impulse,
                outcome: expected,
            })
        );
    }
}

#[test]
fn session_preserves_expression_budget() {
    let mut session = Session::new().unwrap();

    let expression = format!(
        "{}1+2",
        " ".repeat(MAX_EXPRESSION_BYTES - 2)
    );

    assert_eq!(
        expression.len(),
        MAX_EXPRESSION_BYTES + 1
    );

    assert_eq!(
        session.handle_line(&expression),
        SessionReply::Computation(Response {
            request_id: RequestId(1),
            source: GluonId::Impulse,
            outcome: ExecutionOutcome::BudgetExceeded,
        })
    );
}

#[test]
fn complete_terminal_interaction() {
    let input = Cursor::new(
        b"/help\r\n256 * 128\n5 / 2\n42 / 0\n/exit\n999+999\n"
    );

    let mut output = Vec::new();

    run(input, &mut output).unwrap();

    let text = String::from_utf8(output).unwrap();

    assert!(text.contains("[ONLINE]  Strong Force"));
    assert!(text.contains("[EXCITED] Impulse"));
    assert!(text.contains("Available commands:"));

    assert!(text.contains(
        "Syntherisᴵᴹᴾᵁᴸˢᴱ > 32768"
    ));

    assert!(text.contains(
        "Syntherisᴵᴹᴾᵁᴸˢᴱ > Unsupported computation."
    ));

    assert!(text.contains(
        "Syntherisᴵᴹᴾᵁᴸˢᴱ > Invalid expression"
    ));

    assert!(text.contains("Session terminated."));

    // Input after /exit must never execute.
    assert!(!text.contains("1998"));
}

#[test]
fn terminal_handles_end_of_input() {
    let input = Cursor::new(b"12+30");
    let mut output = Vec::new();

    run(input, &mut output).unwrap();

    let text = String::from_utf8(output).unwrap();

    assert!(text.contains(
        "Syntherisᴵᴹᴾᵁᴸˢᴱ > 42"
    ));
}
