use strong_force::*;

const ARITHMETIC: &[Capability] = &[Capability::Arithmetic];

struct MockGluon {
    id: GluonId,
    capabilities: &'static [Capability],
}

impl Gluon for MockGluon {
    fn id(&self) -> GluonId {
        self.id
    }

    fn capabilities(&self) -> &'static [Capability] {
        self.capabilities
    }
}

fn mock_gluon(id: GluonId) -> MockGluon {
    MockGluon {
        id,
        capabilities: ARITHMETIC,
    }
}

const ALL_GLUONS: [GluonId; 6] = [
    GluonId::Trigger,
    GluonId::Impulse,
    GluonId::Lattice,
    GluonId::Resonance,
    GluonId::Equilibrium,
    GluonId::Annealing,
];

#[test]
fn empty_registry() {
    let registry = CapabilityRegistry::new();

    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);

    for id in ALL_GLUONS {
        assert!(registry.get(id).is_none());
    }

    assert_eq!(registry.providers(Capability::Arithmetic).count(), 0);

    assert!(CapabilityRegistry::default().is_empty());
}

#[test]
fn register_single_gluon() {
    let mut registry = CapabilityRegistry::new();
    let impulse = mock_gluon(GluonId::Impulse);

    assert!(impulse.supports(Capability::Arithmetic));

    assert_eq!(registry.register(&impulse), Ok(()));
    assert_eq!(registry.len(), 1);
    assert!(!registry.is_empty());

    let descriptor = registry
        .get(GluonId::Impulse)
        .expect("Impulse must be registered");

    assert_eq!(descriptor.id, GluonId::Impulse);
    assert_eq!(descriptor.capabilities, ARITHMETIC);

    assert!(descriptor.supports(Capability::Arithmetic));

    assert_eq!(
        registry.providers(Capability::Arithmetic).next(),
        Some(GluonId::Impulse)
    );

    assert!(registry.get(GluonId::Trigger).is_none());
}

#[test]
fn all_gluon_slots_are_independent() {
    let mut registry = CapabilityRegistry::new();

    for (index, id) in ALL_GLUONS.iter().enumerate() {
        let gluon = mock_gluon(*id);

        assert_eq!(registry.register(&gluon), Ok(()));
        assert_eq!(registry.len(), index + 1);
    }

    assert_eq!(registry.len(), 6);

    for id in ALL_GLUONS {
        let descriptor = registry.get(id).expect("Every Gluon must be registered");

        assert_eq!(descriptor.id, id);
        assert_eq!(descriptor.capabilities, ARITHMETIC);
    }
}

#[test]
fn reject_duplicate_gluon() {
    let mut registry = CapabilityRegistry::new();
    let impulse = mock_gluon(GluonId::Impulse);

    assert_eq!(registry.register(&impulse), Ok(()));

    assert_eq!(
        registry.register(&impulse),
        Err(RegistryError::DuplicateGluon(GluonId::Impulse))
    );

    assert_eq!(registry.len(), 1);

    assert_eq!(
        registry.get(GluonId::Impulse),
        Some(&GluonDescriptor {
            id: GluonId::Impulse,
            capabilities: ARITHMETIC,
        })
    );
}

#[test]
fn reject_empty_capabilities() {
    let mut registry = CapabilityRegistry::new();

    let gluon = MockGluon {
        id: GluonId::Trigger,
        capabilities: &[],
    };

    assert_eq!(
        registry.register(&gluon),
        Err(RegistryError::EmptyCapabilities(GluonId::Trigger))
    );

    assert!(registry.is_empty());
    assert!(registry.get(GluonId::Trigger).is_none());
}

#[test]
fn reject_duplicate_capabilities() {
    let mut registry = CapabilityRegistry::new();

    let gluon = MockGluon {
        id: GluonId::Impulse,
        capabilities: &[Capability::Arithmetic, Capability::Arithmetic],
    };

    assert_eq!(
        registry.register(&gluon),
        Err(RegistryError::DuplicateCapability {
            gluon: GluonId::Impulse,
            capability: Capability::Arithmetic,
        })
    );

    assert!(registry.is_empty());
    assert!(registry.get(GluonId::Impulse).is_none());
}

#[test]
fn discover_multiple_providers() {
    let mut registry = CapabilityRegistry::new();

    let impulse = mock_gluon(GluonId::Impulse);
    let resonance = mock_gluon(GluonId::Resonance);

    // Register in reverse canonical order.
    assert_eq!(registry.register(&resonance), Ok(()));
    assert_eq!(registry.register(&impulse), Ok(()));

    let providers: Vec<GluonId> = registry.providers(Capability::Arithmetic).collect();

    assert_eq!(providers, vec![GluonId::Impulse, GluonId::Resonance,]);

    assert_eq!(registry.len(), 2);
}

// A mock executor for testing the typed interface.
// This is not an arithmetic implementation.

impl<'a> GluonExecutor<&'a str, i64> for MockGluon {
    fn execute(&self, request: &Request<&'a str>) -> ExecutionOutcome<i64> {
        match request.payload {
            "fixture" => ExecutionOutcome::Resolved(42),
            _ => ExecutionOutcome::Unsupported,
        }
    }
}

#[test]
fn typed_gluon_execution_contract() {
    let impulse = mock_gluon(GluonId::Impulse);
    let expression = String::from("fixture");

    let request = Request {
        id: RequestId(1),
        capability: Capability::Arithmetic,
        payload: expression.as_str(),
    };

    assert_eq!(impulse.execute(&request), ExecutionOutcome::Resolved(42));

    let unsupported = Request {
        id: RequestId(2),
        capability: Capability::Arithmetic,
        payload: "unsupported fixture",
    };

    assert_eq!(impulse.execute(&unsupported), ExecutionOutcome::Unsupported);
}
