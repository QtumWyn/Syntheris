use crate::contracts::{Capability, ExecutionStatus, GluonId, Request, Response};
use crate::gluon::{GluonExecutor, GluonPhase};
use crate::registry::CapabilityRegistry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchError {
    NoProvider(Capability),
    AmbiguousProviders(Capability),
    ExecutorUnavailable(GluonId),
    DuplicateExecutor(GluonId),
    CapabilityMismatch(GluonId),
}

/// These events describe execution, not evidence quality or factual certainty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchEvent {
    Received,
    ProviderSelected(GluonId),
    ExecutorValidated(GluonId),
    Invoked(GluonId),
    Phase {
        source: GluonId,
        phase: GluonPhase,
    },
    Completed {
        source: GluonId,
        status: ExecutionStatus,
    },
    Rejected(DispatchError),
}

/// Resolve a unique registered executor before allowing any invocation.
fn select_executor<'a, P, R>(
    registry: &CapabilityRegistry,
    executors: &[&'a dyn GluonExecutor<P, R>],
    request: &Request<P>,
    mut observe: impl FnMut(DispatchEvent),
) -> Result<(GluonId, &'a dyn GluonExecutor<P, R>), DispatchError> {
    let mut providers = registry.providers(request.capability);
    let source = providers
        .next()
        .ok_or(DispatchError::NoProvider(request.capability))?;
    if providers.next().is_some() {
        return Err(DispatchError::AmbiguousProviders(request.capability));
    }
    observe(DispatchEvent::ProviderSelected(source));

    let mut filtered = executors
        .iter()
        .copied()
        .filter(|executor| executor.id() == source);
    let executor = filtered
        .next()
        .ok_or(DispatchError::ExecutorUnavailable(source))?;
    if filtered.next().is_some() {
        return Err(DispatchError::DuplicateExecutor(source));
    }
    if !executor.capabilities().contains(&request.capability) {
        return Err(DispatchError::CapabilityMismatch(source));
    }
    observe(DispatchEvent::ExecutorValidated(source));
    Ok((source, executor))
}

/// The ordinary fast path has no trace buffer, clock calls, or I/O.
pub fn dispatch<P, R>(
    registry: &CapabilityRegistry,
    executors: &[&dyn GluonExecutor<P, R>],
    request: &Request<P>,
) -> Result<Response<R>, DispatchError> {
    let (source, executor) = select_executor(registry, executors, request, |_| {})?;
    let outcome = executor.execute(request);
    Ok(Response {
        request_id: request.id,
        source,
        outcome,
    })
}

/// Synchronous, opt-in observer; no ownership or heap allocation imposed by the dispatcher.
/// The caller is responsible for observer cost and failure policy.
pub fn dispatch_observed<P, R>(
    registry: &CapabilityRegistry,
    executors: &[&dyn GluonExecutor<P, R>],
    request: &Request<P>,
    mut observe: impl FnMut(DispatchEvent),
) -> Result<Response<R>, DispatchError> {
    observe(DispatchEvent::Received);
    let (source, executor) = match select_executor(registry, executors, request, &mut observe) {
        Ok(selected) => selected,
        Err(error) => {
            observe(DispatchEvent::Rejected(error));
            return Err(error);
        }
    };
    observe(DispatchEvent::Invoked(source));
    let outcome = executor.execute_observed(request, &mut |phase| {
        observe(DispatchEvent::Phase { source, phase });
    });
    let response = Response {
        request_id: request.id,
        source,
        outcome,
    };
    observe(DispatchEvent::Completed {
        source,
        status: response.outcome.status(),
    });
    Ok(response)
}
