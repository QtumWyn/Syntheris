#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GluonId {
    Trigger,
    Impulse,
    Lattice,
    Resonance,
    Equilibrium,
    Annealing,
}

impl GluonId {
    pub const fn as_str(self) -> &'static str {
        // Return the canonical lowercase identifier for each Gluon using a match expression.
        match self {
            Self::Trigger => "trigger",
            Self::Impulse => "impulse",
            Self::Lattice => "lattice",
            Self::Resonance => "resonance",
            Self::Equilibrium => "equilibrium",
            Self::Annealing => "annealing",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Capability {
    Arithmetic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request<P> {
    pub id: RequestId,
    pub capability: Capability,
    pub payload: P,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionStatus {
    Resolved,
    Unsupported,
    Ambiguous,
    Invalid,
    BudgetExceeded,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionOutcome<R> {
    Resolved(R),
    Unsupported,
    Ambiguous,
    Invalid,
    BudgetExceeded,
    Failed,
}

impl<R> ExecutionOutcome<R> {
    pub const fn status(&self) -> ExecutionStatus {
        // Match each outcome to its corresponding ExecutionStatus.
        match self {
            ExecutionOutcome::Resolved(_) => ExecutionStatus::Resolved,
            ExecutionOutcome::Unsupported => ExecutionStatus::Unsupported,
            ExecutionOutcome::Ambiguous => ExecutionStatus::Ambiguous,
            ExecutionOutcome::Invalid => ExecutionStatus::Invalid,
            ExecutionOutcome::BudgetExceeded => ExecutionStatus::BudgetExceeded,
            ExecutionOutcome::Failed => ExecutionStatus::Failed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response<R> {
    pub request_id: RequestId,
    pub source: GluonId,
    pub outcome: ExecutionOutcome<R>,
}
