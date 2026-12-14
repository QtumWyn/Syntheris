use crate::arithmetic::{ArithmeticError, evaluate};
use crate::parser::{ParseError, parse_expression};
use strong_force::{
    Capability, ExecutionOutcome, Gluon, GluonExecutor, GluonId, GluonPhase, Request,
};

const CAPABILITIES: &[Capability] = &[Capability::Arithmetic];

#[derive(Debug, Clone, Copy, Default)]
pub struct Impulse;

impl Gluon for Impulse {
    fn id(&self) -> GluonId {
        GluonId::Impulse
    }
    fn capabilities(&self) -> &'static [Capability] {
        CAPABILITIES
    }
}

impl Impulse {
    /// One computational implementation shared by the traced and ordinary paths.
    fn execute_inner(
        &self,
        request: &Request<&str>,
        mut observe: impl FnMut(GluonPhase),
    ) -> ExecutionOutcome<i64> {
        if !self.supports(request.capability) {
            return ExecutionOutcome::Unsupported;
        }
        observe(GluonPhase::ParsingStarted);
        let expression = match parse_expression(request.payload) {
            Ok(expression) => {
                observe(GluonPhase::Parsed);
                expression
            }
            Err(error) => {
                observe(GluonPhase::ParseRejected);
                return match error {
                    ParseError::InvalidSyntax | ParseError::OperandOutOfRange => {
                        ExecutionOutcome::Invalid
                    }
                    ParseError::UnsupportedSyntax => ExecutionOutcome::Unsupported,
                    ParseError::BudgetExceeded => ExecutionOutcome::BudgetExceeded,
                };
            }
        };
        observe(GluonPhase::EvaluationStarted);
        match evaluate(expression) {
            Ok(value) => {
                observe(GluonPhase::Evaluated);
                ExecutionOutcome::Resolved(value)
            }
            Err(error) => {
                observe(GluonPhase::EvaluationRejected);
                match error {
                    ArithmeticError::Overflow | ArithmeticError::DivisionByZero => {
                        ExecutionOutcome::Invalid
                    }
                    ArithmeticError::NonIntegralDivision => ExecutionOutcome::Unsupported,
                }
            }
        }
    }
}

impl<'a> GluonExecutor<&'a str, i64> for Impulse {
    fn execute(&self, request: &Request<&'a str>) -> ExecutionOutcome<i64> {
        self.execute_inner(request, |_| {})
    }
    fn execute_observed(
        &self,
        request: &Request<&'a str>,
        observe: &mut dyn FnMut(GluonPhase),
    ) -> ExecutionOutcome<i64> {
        self.execute_inner(request, observe)
    }
}
