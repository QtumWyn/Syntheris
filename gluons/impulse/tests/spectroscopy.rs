use impulse::Impulse;
use strong_force::*;

#[test]
fn observed_execution_is_identical_and_phases_are_real() {
    let impulse = Impulse;
    let mut registry = CapabilityRegistry::new();
    registry.register(&impulse).unwrap();
    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&impulse];
    for (text, expected, phases) in [
        (
            "256*128",
            ExecutionOutcome::Resolved(32768),
            vec![
                GluonPhase::ParsingStarted,
                GluonPhase::Parsed,
                GluonPhase::EvaluationStarted,
                GluonPhase::Evaluated,
            ],
        ),
        (
            "12+",
            ExecutionOutcome::Invalid,
            vec![GluonPhase::ParsingStarted, GluonPhase::ParseRejected],
        ),
        (
            "5/2",
            ExecutionOutcome::Unsupported,
            vec![
                GluonPhase::ParsingStarted,
                GluonPhase::Parsed,
                GluonPhase::EvaluationStarted,
                GluonPhase::EvaluationRejected,
            ],
        ),
        (
            "42/0",
            ExecutionOutcome::Invalid,
            vec![
                GluonPhase::ParsingStarted,
                GluonPhase::Parsed,
                GluonPhase::EvaluationStarted,
                GluonPhase::EvaluationRejected,
            ],
        ),
    ] {
        let request = Request {
            id: RequestId(7),
            capability: Capability::Arithmetic,
            payload: text,
        };
        let plain = dispatch(&registry, &executors, &request).unwrap();
        let mut events = Vec::new();
        let traced =
            dispatch_observed(&registry, &executors, &request, |event| events.push(event)).unwrap();
        assert_eq!(plain, traced);
        assert_eq!(traced.outcome, expected);
        let mut expected_events = vec![
            DispatchEvent::Received,
            DispatchEvent::ProviderSelected(GluonId::Impulse),
            DispatchEvent::ExecutorValidated(GluonId::Impulse),
            DispatchEvent::Invoked(GluonId::Impulse),
        ];
        expected_events.extend(phases.into_iter().map(|phase| DispatchEvent::Phase {
            source: GluonId::Impulse,
            phase,
        }));
        expected_events.push(DispatchEvent::Completed {
            source: GluonId::Impulse,
            status: expected.status(),
        });
        assert_eq!(events, expected_events);
    }
}

#[test]
fn mediation_failure_never_invents_impulse_activity() {
    let impulse = Impulse;
    let registry = CapabilityRegistry::new();
    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&impulse];
    let request = Request {
        id: RequestId(7),
        capability: Capability::Arithmetic,
        payload: "12+30",
    };
    let mut events = Vec::new();
    let result = dispatch_observed(&registry, &executors, &request, |event| events.push(event));
    let error = DispatchError::NoProvider(Capability::Arithmetic);
    assert_eq!(result, Err(error));
    assert_eq!(
        events,
        vec![DispatchEvent::Received, DispatchEvent::Rejected(error)]
    );
}
