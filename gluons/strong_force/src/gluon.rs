use crate::contracts::{Capability, ExecutionOutcome, GluonId, Request};

/// Optional observations emitted at the actual computation boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GluonPhase {
    ParsingStarted,
    Parsed,
    ParseRejected,
    EvaluationStarted,
    Evaluated,
    EvaluationRejected,
}

pub trait Gluon {
    fn id(&self) -> GluonId;
    fn capabilities(&self) -> &'static [Capability];
    fn supports(&self, capability: Capability) -> bool {
        self.capabilities().contains(&capability)
    }
}

pub trait GluonExecutor<P, R>: Gluon {
    fn execute(&self, request: &Request<P>) -> ExecutionOutcome<R>;

    /// Uninstrumented executors produce no fabricated internal events.
    fn execute_observed(
        &self,
        request: &Request<P>,
        _observe: &mut dyn FnMut(GluonPhase),
    ) -> ExecutionOutcome<R> {
        self.execute(request)
    }
}
