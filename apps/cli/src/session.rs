
use impulse::Impulse;

use strong_force::{
    Capability,
    CapabilityRegistry,
    DispatchError,
    GluonExecutor,
    RegistryError,
    Request,
    RequestId,
    Response,
    dispatch,
};

#[derive(Debug, PartialEq, Eq)]
pub enum SessionReply {
    Empty,
    Help,
    Exit,
    UnknownCommand,
    RequestIdsExhausted,
    Computation(Response<i64>),
    DispatchFailed(DispatchError),
}

pub struct Session {
    registry: CapabilityRegistry,
    impulse: Impulse,
    next_request_id: Option<u64>,
}

impl Session {
    pub fn new() -> Result<Self, RegistryError> {
        let impulse = Impulse;
        let mut registry = CapabilityRegistry::new();

        registry.register(&impulse)?;

        Ok(Self {
            registry,
            impulse,
            next_request_id: Some(1),
        })
    }

    pub fn handle_line(&mut self, line: &str) -> SessionReply {
        let command = line.trim_ascii();

        // =============================================
        // STAGE 1: COMMAND RECOGNITION
        // =============================================

        // TODO 1:
        // Return SessionReply::Empty for blank input.
        //
        // Recognize /help and /exit.
        //
        // Return UnknownCommand for any other input
        // beginning with '/'.


        // =============================================
        // STAGE 2: REQUEST ID ALLOCATION
        // =============================================

        // TODO 2:
        // Extract the next request ID.
        //
        // If no IDs remain, return RequestIdsExhausted.
        //
        // Advance the stored ID using checked_add(1).


        // =============================================
        // STAGE 3: REQUEST CONSTRUCTION
        // =============================================

        // TODO 3:
        // Construct a Request containing:
        //
        // - The allocated RequestId
        // - Capability::Arithmetic
        // - The original, untrimmed line as payload


        // =============================================
        // STAGE 4: EXECUTOR COLLECTION
        // =============================================

        let executors: [&dyn GluonExecutor<&str, i64>; 1] = [
            &self.impulse,
        ];


        // =============================================
        // STAGE 5: MEDIATION
        // =============================================

        // TODO 4:
        // Invoke Strong Force's dispatch().
        //
        // Match its Result:
        //
        // Ok(response) -> SessionReply::Computation
        // Err(error)   -> SessionReply::DispatchFailed

        todo!()
    }
}
