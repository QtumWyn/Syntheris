use impulse::*;

fn calculate(left: i64, operator: Operator, right: i64) -> Result<i64, ArithmeticError> {
    evaluate(ArithmeticExpression {
        left,
        operator,
        right,
    })
}

#[test]
fn addition() {
    assert_eq!(calculate(12, Operator::Add, 30), Ok(42));
    assert_eq!(calculate(-12, Operator::Add, 30), Ok(18));
    assert_eq!(calculate(-12, Operator::Add, -30), Ok(-42));
    assert_eq!(calculate(42, Operator::Add, 0), Ok(42));
}

#[test]
fn subtraction() {
    assert_eq!(calculate(50, Operator::Subtract, 8), Ok(42));
    assert_eq!(calculate(8, Operator::Subtract, 50), Ok(-42));
    assert_eq!(calculate(12, Operator::Subtract, -30), Ok(42));
    assert_eq!(calculate(42, Operator::Subtract, 42), Ok(0));
}

#[test]
fn multiplication() {
    assert_eq!(calculate(256, Operator::Multiply, 128), Ok(32768));

    assert_eq!(calculate(-6, Operator::Multiply, 7), Ok(-42));
    assert_eq!(calculate(-6, Operator::Multiply, -7), Ok(42));
    assert_eq!(calculate(42, Operator::Multiply, 0), Ok(0));
}

#[test]
fn exact_integer_division() {
    assert_eq!(calculate(84, Operator::Divide, 2), Ok(42));
    assert_eq!(calculate(-84, Operator::Divide, 2), Ok(-42));
    assert_eq!(calculate(84, Operator::Divide, -2), Ok(-42));
    assert_eq!(calculate(-84, Operator::Divide, -2), Ok(42));
    assert_eq!(calculate(0, Operator::Divide, 42), Ok(0));
}

#[test]
fn division_by_zero() {
    for left in [0, 1, -1, i64::MIN, i64::MAX] {
        assert_eq!(
            calculate(left, Operator::Divide, 0),
            Err(ArithmeticError::DivisionByZero)
        );
    }
}

#[test]
fn reject_non_integral_division() {
    for (left, right) in [(5, 2), (-5, 2), (5, -2), (-5, -2), (1, 3)] {
        assert_eq!(
            calculate(left, Operator::Divide, right),
            Err(ArithmeticError::NonIntegralDivision)
        );
    }
}

#[test]
fn arithmetic_overflow() {
    let cases = [
        (i64::MAX, Operator::Add, 1),
        (i64::MIN, Operator::Add, -1),
        (i64::MIN, Operator::Subtract, 1),
        (i64::MAX, Operator::Subtract, -1),
        (i64::MAX, Operator::Multiply, 2),
        (i64::MIN, Operator::Multiply, -1),
        (i64::MIN, Operator::Divide, -1),
    ];

    for (left, operator, right) in cases {
        assert_eq!(
            calculate(left, operator, right),
            Err(ArithmeticError::Overflow)
        );
    }
}

#[test]
fn valid_boundary_operations() {
    assert_eq!(calculate(i64::MAX, Operator::Add, 0), Ok(i64::MAX));

    assert_eq!(calculate(i64::MIN, Operator::Subtract, 0), Ok(i64::MIN));

    assert_eq!(calculate(i64::MIN, Operator::Multiply, 1), Ok(i64::MIN));

    assert_eq!(calculate(i64::MIN, Operator::Divide, 1), Ok(i64::MIN));

    assert_eq!(calculate(i64::MIN, Operator::Multiply, 0), Ok(0));
}

#[test]
fn exhaustive_small_integer_arithmetic() {
    for left in -32_i64..=32 {
        for right in -32_i64..=32 {
            assert_eq!(calculate(left, Operator::Add, right), Ok(left + right));

            assert_eq!(calculate(left, Operator::Subtract, right), Ok(left - right));

            assert_eq!(calculate(left, Operator::Multiply, right), Ok(left * right));

            let expected = if right == 0 {
                Err(ArithmeticError::DivisionByZero)
            } else if left % right != 0 {
                Err(ArithmeticError::NonIntegralDivision)
            } else {
                Ok(left / right)
            };

            assert_eq!(calculate(left, Operator::Divide, right), expected);
        }
    }
}
