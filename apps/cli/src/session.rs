use crate::spectroscopy::{SessionMetrics, TraceBuffer, TraceRecord};
use impulse::Impulse;
use std::time::Instant;
use strong_force::{
    Capability, CapabilityRegistry, DispatchError, GluonDescriptor, GluonExecutor, GluonId,
    RegistryError, Request, RequestId, Response, dispatch, dispatch_observed,
};

const ALL_GLUONS: [GluonId; 6] = [
    GluonId::Trigger,
    GluonId::Impulse,
    GluonId::Lattice,
    GluonId::Resonance,
    GluonId::Equilibrium,
    GluonId::Annealing,
];
pub type RegistrySnapshot = [Option<GluonDescriptor>; 6];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionStatus {
    pub registered: usize,
    pub trace_enabled: bool,
    pub recording: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SessionReply {
    Empty,
    Help,
    Exit,
    UnknownCommand,
    RequestIdsExhausted,
    Computation(Response<i64>),
    DispatchFailed(DispatchError),
    Status(SessionStatus),
    Gluons(RegistrySnapshot),
    Capabilities(RegistrySnapshot),
    Metrics(SessionMetrics),
    Reset,
    Trace(bool),
}

pub struct Session {
    registry: CapabilityRegistry,
    impulse: Impulse,
    next_request_id: Option<u64>,
    metrics: SessionMetrics,
    trace_enabled: bool,
    recording: bool,
    last_trace: TraceBuffer,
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
            metrics: SessionMetrics::default(),
            trace_enabled: false,
            recording: false,
            last_trace: TraceBuffer::new(),
        })
    }
    pub fn set_recording(&mut self, enabled: bool) {
        self.recording = enabled;
    }
    pub fn trace_enabled(&self) -> bool {
        self.trace_enabled
    }
    pub fn last_trace(&self) -> &TraceBuffer {
        &self.last_trace
    }
    fn snapshot(&self) -> RegistrySnapshot {
        ALL_GLUONS.map(|id| self.registry.get(id).copied())
    }

    pub fn handle_line(&mut self, line: &str) -> SessionReply {
        self.last_trace.clear();
        let command = line.trim_ascii();
        match command {
            "/help" => return SessionReply::Help,
            "/exit" => return SessionReply::Exit,
            "" => return SessionReply::Empty,
            "/status" => {
                return SessionReply::Status(SessionStatus {
                    registered: self.registry.len(),
                    trace_enabled: self.trace_enabled,
                    recording: self.recording,
                });
            }
            "/gluons" => return SessionReply::Gluons(self.snapshot()),
            "/capabilities" => return SessionReply::Capabilities(self.snapshot()),
            "/metrics" => return SessionReply::Metrics(self.metrics),
            "/reset" => {
                // Metrics only: preserve identities, registration, and trace settings.
                self.metrics = SessionMetrics::default();
                return SessionReply::Reset;
            }
            "/trace on" => {
                self.trace_enabled = true;
                return SessionReply::Trace(true);
            }
            "/trace off" => {
                self.trace_enabled = false;
                return SessionReply::Trace(false);
            }
            cmd if cmd.starts_with('/') => return SessionReply::UnknownCommand,
            _ => {}
        }

        let Some(id) = self.next_request_id else {
            return SessionReply::RequestIdsExhausted;
        };
        self.next_request_id = id.checked_add(1);
        let request = Request {
            id: RequestId(id),
            capability: Capability::Arithmetic,
            payload: line,
        };
        let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&self.impulse];
        let started = Instant::now();
        let result = if self.trace_enabled || self.recording {
            let trace = &mut self.last_trace;
            dispatch_observed(&self.registry, &executors, &request, |event| {
                trace.push(TraceRecord {
                    request_id: request.id,
                    elapsed_ns: started.elapsed().as_nanos(),
                    event,
                });
            })
        } else {
            dispatch(&self.registry, &executors, &request)
        };
        let elapsed = started.elapsed().as_nanos();
        self.metrics.record(
            result
                .as_ref()
                .ok()
                .map(|response| response.outcome.status()),
            elapsed,
        );
        match result {
            Ok(response) => SessionReply::Computation(response),
            Err(error) => SessionReply::DispatchFailed(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_ids_never_wrap_or_reset() {
        let mut session = Session::new().unwrap();
        session.next_request_id = Some(u64::MAX);
        assert!(matches!(
            session.handle_line("1+2"),
            SessionReply::Computation(Response {
                request_id: RequestId(u64::MAX),
                ..
            })
        ));
        assert_eq!(session.handle_line("/reset"), SessionReply::Reset);
        assert_eq!(
            session.handle_line("1+2"),
            SessionReply::RequestIdsExhausted
        );
    }
}
