module unit.normalization_test;

import syntheris.data.normalization :
    normalizeLineEndings,
    normalizeWhitespace;

import std.exception : assertThrown;
import std.utf : UTFException;

unittest
{
    // Empty input
    assert(normalizeLineEndings("") == "");

    // No line endings
    assert(normalizeLineEndings("Syntheris") == "Syntheris");

    // Unix
    assert(normalizeLineEndings("a\nb") == "a\nb");

    // Windows
    assert(normalizeLineEndings("a\r\nb") == "a\nb");

    // Legacy Macintosh
    assert(normalizeLineEndings("a\rb") == "a\nb");

    // Mixed conventions
    assert(normalizeLineEndings("a\r\nb\rc\nd") == "a\nb\nc\nd");

    // Consecutive newlines
    assert(normalizeLineEndings("\r\n\r\n") == "\n\n");

    // Consecutive carriage returns
    assert(normalizeLineEndings("\r\r\n") == "\n\n");

    // Trailing carriage return
    assert(normalizeLineEndings("abc\r") == "abc\n");

    // Whitespace preservation
    assert(normalizeLineEndings("  a\r\n\tb  ") == "  a\n\tb  ");

    // Multilingual text
    assert(
        normalizeLineEndings("ქართული\r\nFøroyskt\rGaeilge")
        == "ქართული\nFøroyskt\nGaeilge"
    );

    // Idempotence
    string normalized = normalizeLineEndings("a\r\nb\rc\n");

    assert(normalizeLineEndings(normalized) == normalized);
}

unittest
{
    // Empty input
    assert(normalizeWhitespace("") == "");

    // Already normalized
    assert(normalizeWhitespace("Syntheris") == "Syntheris");
    assert(normalizeWhitespace("Hello world") == "Hello world");

    // Leading and trailing spaces
    assert(normalizeWhitespace("   Hello") == "Hello");
    assert(normalizeWhitespace("Hello   ") == "Hello");
    assert(normalizeWhitespace("  Hello  ") == "Hello");

    // Repeated spaces
    assert(
        normalizeWhitespace("Hello     world")
        == "Hello world"
    );

    // Mixed whitespace
    assert(
        normalizeWhitespace("Hello\t\n\r  world")
        == "Hello world"
    );

    // Whitespace-only input
    assert(normalizeWhitespace("    ") == "");
    assert(normalizeWhitespace("\t\r\n") == "");

    // Unicode non-breaking space
    assert(normalizeWhitespace("a\u00A0b") == "a b");

    // Unicode em space
    assert(normalizeWhitespace("a\u2003b") == "a b");

    // Ideographic space
    assert(normalizeWhitespace("a\u3000b") == "a b");

    // Multilingual text
    assert(
        normalizeWhitespace("  ქართული\t Føroyskt   ")
        == "ქართული Føroyskt"
    );

    // Supplementary Unicode code points
    assert(normalizeWhitespace("🦇   🖤") == "🦇 🖤");

    // Preserve punctuation
    assert(
        normalizeWhitespace("Hello,   world!")
        == "Hello, world!"
    );

    // Preserve combining characters
    assert(normalizeWhitespace(" e\u0301 ") == "e\u0301");

    // Preserve non-whitespace control characters
    assert(normalizeWhitespace("a\0b") == "a\0b");

    // Idempotence
    string normalized = normalizeWhitespace("  a\t b\n c  ");

    assert(normalizeWhitespace(normalized) == normalized);
}


