use strong_force::{Capability, ExecutionOutcome, Gluon, GluonExecutor, GluonId, Request};

use crate::arithmetic::{ArithmeticError, evaluate};

use crate::parser::{ParseError, parse_expression};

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

impl<'a> GluonExecutor<&'a str, i64> for Impulse {
    fn execute(&self, request: &Request<&'a str>) -> ExecutionOutcome<i64> {
        // Reject unsupported capabilities.
        if !self.supports(request.capability) {
            return ExecutionOutcome::Unsupported;
        }

        // Parse request.payload.
        // Convert any ParseError into the appropriate ExecutionOutcome.
        let expression = match parse_expression(request.payload) {
            Ok(expression) => expression,
            Err(error) => {
                return match error {
                    ParseError::InvalidSyntax | ParseError::OperandOutOfRange => {
                        ExecutionOutcome::Invalid
                    }
                    ParseError::UnsupportedSyntax => ExecutionOutcome::Unsupported,
                    ParseError::BudgetExceeded => ExecutionOutcome::BudgetExceeded,
                };
            }
        };

        // Evaluate the parsed expression.
        // Convert the result into the appropriate ExecutionOutcome.
        match evaluate(expression) {
            Ok(value) => ExecutionOutcome::Resolved(value),
            Err(error) => match error {
                ArithmeticError::Overflow | ArithmeticError::DivisionByZero => {
                    ExecutionOutcome::Invalid
                }

                ArithmeticError::NonIntegralDivision => ExecutionOutcome::Unsupported,
            },
        }
    }
}
