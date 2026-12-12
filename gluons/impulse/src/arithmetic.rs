#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArithmeticExpression {
    pub left: i64,
    pub operator: Operator,
    pub right: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithmeticError {
    Overflow,
    DivisionByZero,
    NonIntegralDivision,
}

pub fn evaluate(expression: ArithmeticExpression) -> Result<i64, ArithmeticError> {
    let left = expression.left;
    let right = expression.right;

    match expression.operator {
        Operator::Add => {
            // Perform checked addition.
            // Convert None into ArithmeticError::Overflow.
            left.checked_add(right).ok_or(ArithmeticError::Overflow)
        }

        Operator::Subtract => {
            // Perform checked subtraction.
            left.checked_sub(right).ok_or(ArithmeticError::Overflow)
        }

        Operator::Multiply => {
            // Perform checked multiplication.
            left.checked_mul(right).ok_or(ArithmeticError::Overflow)
        }

        Operator::Divide => {
            // Reject division by zero.
            if right == 0 {
                return Err(ArithmeticError::DivisionByZero);
            }

            // Perform checked division and reject overflow.
            let quotient = left.checked_div(right).ok_or(ArithmeticError::Overflow)?;

            // Reject non-integral division.
            if left % right != 0 {
                return Err(ArithmeticError::NonIntegralDivision);
            }

            // Return the exact integer quotient.
            Ok(quotient)
        }
    }
}
