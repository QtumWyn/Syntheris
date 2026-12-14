//! Bounded request telemetry. Raw input and numerical results are deliberately absent.
use std::io::{self, Write};
use strong_force::{DispatchError, DispatchEvent, ExecutionStatus, GluonPhase, RequestId};

pub const TRACE_CAPACITY: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceRecord {
    pub request_id: RequestId,
    pub elapsed_ns: u128,
    pub event: DispatchEvent,
}

#[derive(Debug)]
pub struct TraceBuffer {
    entries: [Option<TraceRecord>; TRACE_CAPACITY],
    len: usize,
    dropped: usize,
}
impl Default for TraceBuffer {
    fn default() -> Self {
        Self::new()
    }
}
impl TraceBuffer {
    pub const fn new() -> Self {
        Self {
            entries: [None; TRACE_CAPACITY],
            len: 0,
            dropped: 0,
        }
    }
    pub fn clear(&mut self) {
        self.len = 0;
        self.dropped = 0;
    }
    pub fn push(&mut self, record: TraceRecord) {
        if self.len < TRACE_CAPACITY {
            self.entries[self.len] = Some(record);
            self.len += 1;
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = &TraceRecord> {
        self.entries[..self.len].iter().flatten()
    }
    pub fn dropped(&self) -> usize {
        self.dropped
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionMetrics {
    pub requests: u64,
    pub resolved: u64,
    pub unsupported: u64,
    pub invalid: u64,
    pub ambiguous: u64,
    pub budget_exceeded: u64,
    pub failed: u64,
    pub dispatch_failed: u64,
    pub total_ns: u128,
    pub min_ns: Option<u128>,
    pub max_ns: Option<u128>,
}
impl SessionMetrics {
    pub fn record(&mut self, status: Option<ExecutionStatus>, ns: u128) {
        self.requests = self.requests.saturating_add(1);
        let target = match status {
            Some(ExecutionStatus::Resolved) => &mut self.resolved,
            Some(ExecutionStatus::Unsupported) => &mut self.unsupported,
            Some(ExecutionStatus::Invalid) => &mut self.invalid,
            Some(ExecutionStatus::Ambiguous) => &mut self.ambiguous,
            Some(ExecutionStatus::BudgetExceeded) => &mut self.budget_exceeded,
            Some(ExecutionStatus::Failed) => &mut self.failed,
            None => &mut self.dispatch_failed,
        };
        *target = target.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(ns);
        self.min_ns = Some(self.min_ns.map_or(ns, |v| v.min(ns)));
        self.max_ns = Some(self.max_ns.map_or(ns, |v| v.max(ns)));
    }
    pub fn mean_ns(&self) -> Option<u128> {
        self.total_ns.checked_div(u128::from(self.requests))
    }
}

fn status_name(status: ExecutionStatus) -> &'static str {
    match status {
        ExecutionStatus::Resolved => "resolved",
        ExecutionStatus::Unsupported => "unsupported",
        ExecutionStatus::Ambiguous => "ambiguous",
        ExecutionStatus::Invalid => "invalid",
        ExecutionStatus::BudgetExceeded => "budget_exceeded",
        ExecutionStatus::Failed => "failed",
    }
}
fn phase_name(phase: GluonPhase) -> &'static str {
    match phase {
        GluonPhase::ParsingStarted => "parse_started",
        GluonPhase::Parsed => "parsed",
        GluonPhase::ParseRejected => "parse_rejected",
        GluonPhase::EvaluationStarted => "evaluation_started",
        GluonPhase::Evaluated => "evaluated",
        GluonPhase::EvaluationRejected => "evaluation_rejected",
    }
}
fn error_name(error: DispatchError) -> &'static str {
    match error {
        DispatchError::NoProvider(_) => "no_provider",
        DispatchError::AmbiguousProviders(_) => "ambiguous_providers",
        DispatchError::ExecutorUnavailable(_) => "executor_unavailable",
        DispatchError::DuplicateExecutor(_) => "duplicate_executor",
        DispatchError::CapabilityMismatch(_) => "capability_mismatch",
    }
}

fn event_fields(
    event: DispatchEvent,
) -> (
    &'static str,
    Option<&'static str>,
    Option<&'static str>,
    Option<&'static str>,
) {
    match event {
        DispatchEvent::Received => ("request_received", None, None, None),
        DispatchEvent::ProviderSelected(source) => {
            ("provider_selected", Some(source.as_str()), None, None)
        }
        DispatchEvent::ExecutorValidated(source) => {
            ("executor_validated", Some(source.as_str()), None, None)
        }
        DispatchEvent::Invoked(source) => ("invoked", Some(source.as_str()), None, None),
        DispatchEvent::Phase { source, phase } => {
            (phase_name(phase), Some(source.as_str()), None, None)
        }
        DispatchEvent::Completed { source, status } => (
            "completed",
            Some(source.as_str()),
            Some(status_name(status)),
            None,
        ),
        DispatchEvent::Rejected(error) => ("rejected", None, None, Some(error_name(error))),
    }
}

fn write_optional(w: &mut (impl Write + ?Sized), value: Option<&'static str>) -> io::Result<()> {
    match value {
        // Values are exclusively closed enum names from event_fields, never user data.
        Some(value) => write!(w, "\"{value}\""),
        None => write!(w, "null"),
    }
}

/// NDJSON v1. IDs and times are decimal strings to preserve their full integer range in browsers.
pub fn write_record(w: &mut (impl Write + ?Sized), record: &TraceRecord) -> io::Result<()> {
    let (event, source, status, reason) = event_fields(record.event);
    write!(
        w,
        "{{\"schema\":1,\"request_id\":\"{}\",\"elapsed_ns\":\"{}\",\"event\":\"{event}\",\"source\":",
        record.request_id.0, record.elapsed_ns
    )?;
    write_optional(w, source)?;
    write!(w, ",\"status\":")?;
    write_optional(w, status)?;
    write!(w, ",\"reason\":")?;
    write_optional(w, reason)?;
    writeln!(w, "}}")
}

pub fn write_trace_line(w: &mut (impl Write + ?Sized), record: &TraceRecord) -> io::Result<()> {
    let (event, source, status, reason) = event_fields(record.event);
    write!(
        w,
        "[TRACE +{} ns] #{} {event}",
        record.elapsed_ns, record.request_id.0
    )?;
    if let Some(source) = source {
        write!(w, " · {source}")?;
    }
    if let Some(status) = status {
        write!(w, " · {status}")?;
    }
    if let Some(reason) = reason {
        write!(w, " · {reason}")?;
    }
    writeln!(w)
}
