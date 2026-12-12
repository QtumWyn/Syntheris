use crate::arithmetic::{ArithmeticExpression, Operator};

pub const MAX_EXPRESSION_BYTES: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    InvalidSyntax,
    UnsupportedSyntax,
    OperandOutOfRange,
    BudgetExceeded,
}

#[inline]
fn skip_whitespace(bytes: &[u8], cursor: &mut usize) {
    while let Some(&byte) = bytes.get(*cursor) {
        if !byte.is_ascii_whitespace() {
            break;
        }

        *cursor += 1;
    }
}

fn parse_integer(expression: &str, cursor: &mut usize) -> Result<i64, ParseError> {
    let bytes = expression.as_bytes();
    let start = *cursor;

    // If the current byte is '+' or '-', advance the cursor by one.
    if matches!(bytes.get(start).copied(), Some(b'+' | b'-')) {
        *cursor += 1;
    }

    let digits_start = *cursor;

    // Advance the cursor while the current byte is an ASCII digit.
    while let Some(&byte) = bytes.get(*cursor) {
        if !byte.is_ascii_digit() {
            break;
        }
        *cursor += 1;
    }

    // If no digits were consumed,
    // return Err(ParseError::InvalidSyntax).
    if digits_start == *cursor {
        return Err(ParseError::InvalidSyntax);
    }

    // Borrow the substring from start to *cursor.
    //
    // Parse it into an i64.
    // Map a failed conversion to OperandOutOfRange.
    let token = &expression[start..*cursor];
    token
        .parse::<i64>()
        .map_err(|_| ParseError::OperandOutOfRange)
}

pub fn parse_expression(expression: &str) -> Result<ArithmeticExpression, ParseError> {
    // Reject inputs larger than MAX_EXPRESSION_BYTES.
    if expression.len() > MAX_EXPRESSION_BYTES {
        return Err(ParseError::BudgetExceeded);
    }

    // Reject non-ASCII input.
    if !expression.is_ascii() {
        return Err(ParseError::UnsupportedSyntax);
    }

    let bytes = expression.as_bytes();
    let mut cursor = 0;

    // Skip initial whitespace.
    // Parse the left operand using parse_integer().
    // Skip whitespace following the operand.
    skip_whitespace(bytes, &mut cursor);
    let left = parse_integer(expression, &mut cursor)?;
    skip_whitespace(bytes, &mut cursor);

    // Inspect the current byte and match it to the appropriate Operator.
    // Advance the cursor after consuming the operator.
    let operator = match bytes.get(cursor).copied() {
        Some(b'+') => Operator::Add,
        Some(b'-') => Operator::Subtract,
        Some(b'*') => Operator::Multiply,
        Some(b'/') => Operator::Divide,
        None => return Err(ParseError::InvalidSyntax),
        _ => return Err(ParseError::UnsupportedSyntax),
    };
    cursor += 1;

    // Skip whitespace.
    // Parse the right operand.
    // Skip trailing whitespace.
    skip_whitespace(bytes, &mut cursor);
    let right = parse_integer(expression, &mut cursor)?;
    skip_whitespace(bytes, &mut cursor);

    // Ensure the cursor has reached the end.
    // Additional content -> UnsupportedSyntax.
    // Never silently ignore trailing input.
    if cursor != bytes.len() {
        return Err(ParseError::UnsupportedSyntax);
    }

    // Return the complete ArithmeticExpression.
    Ok(ArithmeticExpression {
        left,
        operator,
        right,
    })
}
