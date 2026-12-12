use strong_force::*;

#[test]
fn canonical_gluon_identifiers() {
    assert_eq!(GluonId::Trigger.as_str(), "trigger");
    assert_eq!(GluonId::Impulse.as_str(), "impulse");
    assert_eq!(GluonId::Lattice.as_str(), "lattice");
    assert_eq!(GluonId::Resonance.as_str(), "resonance");
    assert_eq!(GluonId::Equilibrium.as_str(), "equilibrium");
    assert_eq!(GluonId::Annealing.as_str(), "annealing");
}

#[test]
fn execution_status_mapping() {
    let cases = [
        (
            ExecutionOutcome::Resolved(42_i64),
            ExecutionStatus::Resolved,
        ),
        (ExecutionOutcome::Unsupported, ExecutionStatus::Unsupported),
        (ExecutionOutcome::Ambiguous, ExecutionStatus::Ambiguous),
        (ExecutionOutcome::Invalid, ExecutionStatus::Invalid),
        (
            ExecutionOutcome::BudgetExceeded,
            ExecutionStatus::BudgetExceeded,
        ),
        (ExecutionOutcome::Failed, ExecutionStatus::Failed),
    ];

    for (outcome, expected) in cases {
        assert_eq!(outcome.status(), expected);
    }
}

#[test]
fn typed_computational_request() {
    let request = Request {
        id: RequestId(1),
        capability: Capability::Arithmetic,
        payload: "256 * 128",
    };

    assert_eq!(request.id, RequestId(1));
    assert_eq!(request.capability, Capability::Arithmetic);
    assert_eq!(request.payload, "256 * 128");
}

#[test]
fn typed_computational_response() {
    let response = Response {
        request_id: RequestId(1),
        source: GluonId::Impulse,
        outcome: ExecutionOutcome::Resolved(32768_i64),
    };

    assert_eq!(response.request_id, RequestId(1));
    assert_eq!(response.source, GluonId::Impulse);

    assert_eq!(response.outcome.status(), ExecutionStatus::Resolved);

    assert_eq!(response.outcome, ExecutionOutcome::Resolved(32768_i64));
}

#[test]
fn borrowed_request_payload() {
    let expression = String::from("12 + 30");

    let request = Request {
        id: RequestId(2),
        capability: Capability::Arithmetic,
        payload: expression.as_str(),
    };

    assert_eq!(request.payload, "12 + 30");
}

#[test]
fn alternative_response_type() {
    let response = Response {
        request_id: RequestId(3),
        source: GluonId::Resonance,
        outcome: ExecutionOutcome::Resolved([0.25_f32, 0.50, 0.75]),
    };

    assert_eq!(response.outcome.status(), ExecutionStatus::Resolved);
}
