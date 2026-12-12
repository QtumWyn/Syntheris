use crate::contracts::{Capability, GluonId, Request, Response};

use crate::gluon::GluonExecutor;
use crate::registry::CapabilityRegistry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchError {
    NoProvider(Capability),
    AmbiguousProviders(Capability),
    ExecutorUnavailable(GluonId),
    DuplicateExecutor(GluonId),
    CapabilityMismatch(GluonId),
}

pub fn dispatch<P, R>(
    registry: &CapabilityRegistry,
    executors: &[&dyn GluonExecutor<P, R>],
    request: &Request<P>,
) -> Result<Response<R>, DispatchError> {
    // =============================================
    // STAGE 1: PROVIDER DISCOVERY
    // =============================================
    let mut providers = registry.providers(request.capability);

    // Retrieve the first provider.
    let source = providers
        .next()
        .ok_or(DispatchError::NoProvider(request.capability))?;

    // Check whether another provider exists.
    // Return AmbiguousProviders if it does.
    if providers.next().is_some() {
        return Err(DispatchError::AmbiguousProviders(request.capability));
    }

    // =============================================
    // STAGE 2: EXECUTOR DISCOVERY
    // =============================================
    // Construct an iterator over executors whose
    // Gluon identity matches the selected provider.
    let mut filtered = executors
        .iter()
        .copied()
        .filter(|executor| executor.id() == source);

    // Retrieve the matching executor.
    // Return ExecutorUnavailable if none exists.
    let executor = filtered
        .next()
        .ok_or(DispatchError::ExecutorUnavailable(source))?;

    // Reject additional executors claiming
    // the same identity.
    if filtered.next().is_some() {
        return Err(DispatchError::DuplicateExecutor(source));
    }

    // =============================================
    // STAGE 3: CAPABILITY VALIDATION
    // =============================================
    // Verify that the selected executable instance
    // advertises request.capability.
    // Return CapabilityMismatch otherwise.
    let capable = executor.capabilities().contains(&request.capability);
    if !capable {
        return Err(DispatchError::CapabilityMismatch(source));
    }

    // =============================================
    // STAGE 4: COMPUTATIONAL EXECUTION
    // =============================================
    // Execute the request using the selected Gluon.
    let outcome = executor.execute(request);

    // =============================================
    // STAGE 5: RESPONSE CONSTRUCTION
    // =============================================
    // Construct and return a Response containing:
    //
    // - Original request ID
    // - Selected Gluon identity
    // - Actual execution outcome
    Ok(Response {
        request_id: request.id,
        source,
        outcome,
    })
}
