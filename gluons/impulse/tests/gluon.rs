use impulse::{Impulse, MAX_EXPRESSION_BYTES};

use strong_force::{
    Capability, CapabilityRegistry, ExecutionOutcome, Gluon, GluonExecutor, GluonId, Request,
    RequestId,
};

fn request(payload: &str) -> Request<&str> {
    Request {
        id: RequestId(1),
        capability: Capability::Arithmetic,
        payload,
    }
}

#[test]
fn impulse_identity_and_registration() {
    let impulse = Impulse;
    let mut registry = CapabilityRegistry::new();

    assert_eq!(impulse.id(), GluonId::Impulse);

    assert_eq!(impulse.capabilities(), &[Capability::Arithmetic]);

    assert!(impulse.supports(Capability::Arithmetic));

    assert_eq!(registry.register(&impulse), Ok(()));

    let descriptor = registry
        .get(GluonId::Impulse)
        .expect("Impulse must be registered");

    assert_eq!(descriptor.id, GluonId::Impulse);

    assert_eq!(
        registry.providers(Capability::Arithmetic).next(),
        Some(GluonId::Impulse)
    );

    assert_eq!(std::mem::size_of::<Impulse>(), 0);
}

#[test]
fn impulse_resolves_arithmetic() {
    let impulse = Impulse;

    let cases = [
        ("12 + 30", 42),
        ("256 * 128", 32768),
        ("50 - 8", 42),
        ("84 / 2", 42),
        ("12--30", 42),
        ("-6 * -7", 42),
        ("-9223372036854775808 + 0", i64::MIN),
    ];

    for (text, expected) in cases {
        assert_eq!(
            impulse.execute(&request(text)),
            ExecutionOutcome::Resolved(expected),
            "Expression: {text:?}"
        );
    }
}

#[test]
fn impulse_preserves_execution_failures() {
    let impulse = Impulse;

    let cases = [
        ("12 +", ExecutionOutcome::Invalid),
        ("42 / 0", ExecutionOutcome::Invalid),
        ("5 / 2", ExecutionOutcome::Unsupported),
        ("2 ^ 8", ExecutionOutcome::Unsupported),
        ("12 + 30 * 2", ExecutionOutcome::Unsupported),
        ("9223372036854775807 + 1", ExecutionOutcome::Invalid),
        ("-9223372036854775808 / -1", ExecutionOutcome::Invalid),
        ("9223372036854775808 + 0", ExecutionOutcome::Invalid),
    ];

    for (text, expected) in cases {
        assert_eq!(
            impulse.execute(&request(text)),
            expected,
            "Expression: {text:?}"
        );
    }

    let excessive = "1".repeat(MAX_EXPRESSION_BYTES + 1);

    assert_eq!(
        impulse.execute(&request(&excessive)),
        ExecutionOutcome::BudgetExceeded
    );
}
