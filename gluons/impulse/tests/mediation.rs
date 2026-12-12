use impulse::{Impulse, MAX_EXPRESSION_BYTES};
use strong_force::*;

#[test]
fn mediated_impulse_execution() {
    let impulse = Impulse;
    let mut registry = CapabilityRegistry::new();

    registry.register(&impulse).unwrap();

    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&impulse];

    let cases = [
        ("256 * 128", ExecutionOutcome::Resolved(32768)),
        ("12--30", ExecutionOutcome::Resolved(42)),
        ("-6 * -7", ExecutionOutcome::Resolved(42)),
        ("84 / 2", ExecutionOutcome::Resolved(42)),
        ("5 / 2", ExecutionOutcome::Unsupported),
        ("42 / 0", ExecutionOutcome::Invalid),
        ("12 +", ExecutionOutcome::Invalid),
        ("2 ^ 8", ExecutionOutcome::Unsupported),
        ("12 + 30 * 2", ExecutionOutcome::Unsupported),
        ("9223372036854775807 + 1", ExecutionOutcome::Invalid),
    ];

    for (index, (payload, expected)) in cases.into_iter().enumerate() {
        let request = Request {
            id: RequestId(index as u64 + 1),
            capability: Capability::Arithmetic,
            payload,
        };

        let response = dispatch(&registry, &executors, &request).unwrap();

        assert_eq!(response.request_id, request.id);
        assert_eq!(response.source, GluonId::Impulse);
        assert_eq!(response.outcome, expected);
    }

    let excessive = "1".repeat(MAX_EXPRESSION_BYTES + 1);

    let request = Request {
        id: RequestId(100),
        capability: Capability::Arithmetic,
        payload: excessive.as_str(),
    };

    let response = dispatch(&registry, &executors, &request).unwrap();

    assert_eq!(response.request_id, RequestId(100));
    assert_eq!(response.source, GluonId::Impulse);

    assert_eq!(response.outcome, ExecutionOutcome::BudgetExceeded);
}
