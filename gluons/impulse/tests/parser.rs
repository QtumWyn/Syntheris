use impulse::*;

#[test]
fn valid_arithmetic_expressions() {
    let cases = [
        ("12 + 30", 12, Operator::Add, 30),
        ("12+30", 12, Operator::Add, 30),
        ("50 - 8", 50, Operator::Subtract, 8),
        ("256*128", 256, Operator::Multiply, 128),
        ("84 / 2", 84, Operator::Divide, 2),
        ("-12 + 30", -12, Operator::Add, 30),
        ("12--30", 12, Operator::Subtract, -30),
        ("-6*-7", -6, Operator::Multiply, -7),
        ("+12 + +30", 12, Operator::Add, 30),
        ("  12\t+\t30\n", 12, Operator::Add, 30),
        ("0 + -0", 0, Operator::Add, 0),
        ("00012 + 030", 12, Operator::Add, 30),
    ];

    for (text, left, operator, right) in cases {
        assert_eq!(
            parse_expression(text),
            Ok(ArithmeticExpression {
                left,
                operator,
                right,
            }),
            "Expression: {text:?}"
        );
    }
}

#[test]
fn signed_integer_boundaries() {
    assert_eq!(
        parse_expression("-9223372036854775808 + 0"),
        Ok(ArithmeticExpression {
            left: i64::MIN,
            operator: Operator::Add,
            right: 0,
        })
    );

    assert_eq!(
        parse_expression("0 + 9223372036854775807"),
        Ok(ArithmeticExpression {
            left: 0,
            operator: Operator::Add,
            right: i64::MAX,
        })
    );
}

#[test]
fn invalid_expressions() {
    for text in [
        "",
        " ",
        "+",
        "42",
        "12 +",
        "12 + -",
        "12 + - 30",
        "12 + * 30",
        "hello",
    ] {
        assert_eq!(
            parse_expression(text),
            Err(ParseError::InvalidSyntax),
            "Expression: {text:?}"
        );
    }
}

#[test]
fn unsupported_expressions() {
    for text in [
        "2 ^ 8",
        "2 × 3",
        "84 ÷ 2",
        "3.14 + 2",
        "2 + 3.14",
        "12 + 30 * 2",
        "12 + 30 trailing",
        "12 + 30 = 42",
    ] {
        assert_eq!(
            parse_expression(text),
            Err(ParseError::UnsupportedSyntax),
            "Expression: {text:?}"
        );
    }
}

#[test]
fn operand_overflow() {
    for text in [
        "9223372036854775808 + 0",
        "-9223372036854775809 + 0",
        "0 + 9223372036854775808",
        "0 + -9223372036854775809",
    ] {
        assert_eq!(
            parse_expression(text),
            Err(ParseError::OperandOutOfRange),
            "Expression: {text:?}"
        );
    }
}

#[test]
fn expression_budget() {
    let exact = format!("{}1+2", " ".repeat(MAX_EXPRESSION_BYTES - 3));

    assert_eq!(exact.len(), MAX_EXPRESSION_BYTES);
    assert!(parse_expression(&exact).is_ok());

    let excessive = format!(" {exact}");

    assert_eq!(
        parse_expression(&excessive),
        Err(ParseError::BudgetExceeded)
    );
}
