use crate::contracts::{Capability, ExecutionOutcome, GluonId, Request};

pub trait Gluon {
    fn id(&self) -> GluonId;

    fn capabilities(&self) -> &'static [Capability];

    fn supports(&self, capability: Capability) -> bool {
        self.capabilities().contains(&capability)
    }
}

pub trait GluonExecutor<P, R>: Gluon {
    fn execute(&self, request: &Request<P>) -> ExecutionOutcome<R>;
}
