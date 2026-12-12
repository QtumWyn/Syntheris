use std::cell::Cell;
use strong_force::*;

const ARITHMETIC: &[Capability] = &[Capability::Arithmetic];

struct MockExecutor {
    id: GluonId,
    capabilities: &'static [Capability],
    outcome: ExecutionOutcome<i64>,
    calls: Cell<usize>,
}

impl Gluon for MockExecutor {
    fn id(&self) -> GluonId {
        self.id
    }

    fn capabilities(&self) -> &'static [Capability] {
        self.capabilities
    }
}

impl<'a> GluonExecutor<&'a str, i64> for MockExecutor {
    fn execute(&self, _request: &Request<&'a str>) -> ExecutionOutcome<i64> {
        self.calls.set(self.calls.get() + 1);
        self.outcome.clone()
    }
}

fn mock(id: GluonId) -> MockExecutor {
    MockExecutor {
        id,
        capabilities: ARITHMETIC,
        outcome: ExecutionOutcome::Resolved(42),
        calls: Cell::new(0),
    }
}

fn request() -> Request<&'static str> {
    Request {
        id: RequestId(415),
        capability: Capability::Arithmetic,
        payload: "12 + 30",
    }
}

#[test]
fn successful_dispatch() {
    let mut registry = CapabilityRegistry::new();

    let impulse = mock(GluonId::Impulse);
    let resonance = mock(GluonId::Resonance);

    registry.register(&impulse).unwrap();

    let executors: [&dyn GluonExecutor<&str, i64>; 2] = [&resonance, &impulse];

    let response = dispatch(&registry, &executors, &request()).unwrap();

    assert_eq!(response.request_id, RequestId(415));
    assert_eq!(response.source, GluonId::Impulse);

    assert_eq!(response.outcome, ExecutionOutcome::Resolved(42));

    assert_eq!(impulse.calls.get(), 1);
    assert_eq!(resonance.calls.get(), 0);
}

#[test]
fn reject_missing_provider() {
    let registry = CapabilityRegistry::new();
    let impulse = mock(GluonId::Impulse);

    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&impulse];

    assert_eq!(
        dispatch(&registry, &executors, &request()),
        Err(DispatchError::NoProvider(Capability::Arithmetic))
    );

    assert_eq!(impulse.calls.get(), 0);
}

#[test]
fn reject_ambiguous_providers() {
    let mut registry = CapabilityRegistry::new();

    let impulse = mock(GluonId::Impulse);
    let resonance = mock(GluonId::Resonance);

    registry.register(&impulse).unwrap();
    registry.register(&resonance).unwrap();

    let executors: [&dyn GluonExecutor<&str, i64>; 2] = [&impulse, &resonance];

    assert_eq!(
        dispatch(&registry, &executors, &request()),
        Err(DispatchError::AmbiguousProviders(Capability::Arithmetic))
    );

    assert_eq!(impulse.calls.get(), 0);
    assert_eq!(resonance.calls.get(), 0);
}

#[test]
fn reject_unavailable_executor() {
    let mut registry = CapabilityRegistry::new();

    let impulse = mock(GluonId::Impulse);
    let resonance = mock(GluonId::Resonance);

    registry.register(&impulse).unwrap();

    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&resonance];

    assert_eq!(
        dispatch(&registry, &executors, &request()),
        Err(DispatchError::ExecutorUnavailable(GluonId::Impulse))
    );

    assert_eq!(impulse.calls.get(), 0);
    assert_eq!(resonance.calls.get(), 0);
}

#[test]
fn reject_duplicate_executors() {
    let mut registry = CapabilityRegistry::new();

    let first = mock(GluonId::Impulse);
    let second = mock(GluonId::Impulse);

    registry.register(&first).unwrap();

    let executors: [&dyn GluonExecutor<&str, i64>; 2] = [&first, &second];

    assert_eq!(
        dispatch(&registry, &executors, &request()),
        Err(DispatchError::DuplicateExecutor(GluonId::Impulse))
    );

    assert_eq!(first.calls.get(), 0);
    assert_eq!(second.calls.get(), 0);
}

#[test]
fn reject_capability_mismatch() {
    let mut registry = CapabilityRegistry::new();

    let registered = mock(GluonId::Impulse);

    registry.register(&registered).unwrap();

    let executor = MockExecutor {
        id: GluonId::Impulse,
        capabilities: &[],
        outcome: ExecutionOutcome::Resolved(42),
        calls: Cell::new(0),
    };

    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&executor];

    assert_eq!(
        dispatch(&registry, &executors, &request()),
        Err(DispatchError::CapabilityMismatch(GluonId::Impulse))
    );

    assert_eq!(executor.calls.get(), 0);
    assert_eq!(registered.calls.get(), 0);
}

#[test]
fn preserve_execution_outcomes() {
    let cases = [
        ExecutionOutcome::Resolved(42),
        ExecutionOutcome::Unsupported,
        ExecutionOutcome::Invalid,
        ExecutionOutcome::Ambiguous,
        ExecutionOutcome::BudgetExceeded,
        ExecutionOutcome::Failed,
    ];

    for expected in cases {
        let mut registry = CapabilityRegistry::new();

        let executor = MockExecutor {
            id: GluonId::Impulse,
            capabilities: ARITHMETIC,
            outcome: expected.clone(),
            calls: Cell::new(0),
        };

        registry.register(&executor).unwrap();

        let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&executor];

        let response = dispatch(&registry, &executors, &request()).unwrap();

        assert_eq!(response.request_id, RequestId(415));
        assert_eq!(response.source, GluonId::Impulse);
        assert_eq!(response.outcome, expected);
        assert_eq!(executor.calls.get(), 1);
    }
}
