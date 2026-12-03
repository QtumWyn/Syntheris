module syntheris.data.unicode;

import std.utf : validate, decode, UTFException;

size_t countCodePoints(string text) pure @safe
{
    validate(text);
    size_t count = 0;

    foreach (dchar c; text)
    {
        count++;
    }
    return count;
}

size_t firstInvalidUTF8Offset(string text) pure @safe
{
    if (text.length == 0)
    {
        return 0;
    }
    size_t index = 0;
    while (index < text.length)
    {
        try
        {
            decode(text, index);
        }
        catch (UTFException e)
        {
            return index;
        }
    }
    return text.length;
}

unittest
{
    // Empty input
    assert(countCodePoints("") == 0);

    // ASCII
    assert(countCodePoints("Syntheris") == 9);

    // Latin extended
    assert(countCodePoints("Austėja") == 7);
    assert(countCodePoints("é") == 1);
    assert(countCodePoints("Føroyskt") == 8);

    // Georgian
    assert(countCodePoints("ქართული") == 7);

    // Cyrillic
    assert(countCodePoints("Привет") == 6);

    // Japanese
    assert(countCodePoints("日本語") == 3);

    // Supplementary Unicode plane
    assert(countCodePoints("🦇") == 1);

    // Mixed scripts
    assert(countCodePoints("AქЯ🦇") == 4);

    // Whitespace
    assert(countCodePoints("a b\nc") == 5);

    // Combining characters
    assert(countCodePoints("e\u0301") == 2);

    // Regional indicator pair
    assert(countCodePoints("🇬🇪") == 2);

    // Null code point
    assert(countCodePoints("a\0b") == 3);
}

unittest
{
    import std.exception : assertThrown;
    import std.utf : UTFException;

    assertThrown!UTFException(
        countCodePoints("\xFF")
    );
}

unittest
{
    // Empty input
    assert(firstInvalidUTF8Offset("") == 0);

    // Valid ASCII
    assert(firstInvalidUTF8Offset("Syntheris") == 9);

    // Valid multilingual text
    assert(firstInvalidUTF8Offset("ქართული") == 21);
    assert(firstInvalidUTF8Offset("Aქ🦇") == 8);
    assert(firstInvalidUTF8Offset("🦇") == 4);

    // Invalid leading byte
    assert(firstInvalidUTF8Offset("\xFF") == 0);

    // Invalid byte after valid text
    assert(firstInvalidUTF8Offset("abc\xFF") == 3);

    // Unexpected continuation byte
    assert(firstInvalidUTF8Offset("a\x80") == 1);

    // Truncated sequence
    assert(firstInvalidUTF8Offset("ab\xE1\x83") == 2);

    // Invalid continuation byte
    assert(firstInvalidUTF8Offset("a\xE2\x28\xA1") == 1);

    // Overlong encoding
    assert(firstInvalidUTF8Offset("\xC0\xAF") == 0);

    // UTF-16 surrogate encoded as UTF-8
    assert(firstInvalidUTF8Offset("\xED\xA0\x80") == 0);

    // Beyond maximum Unicode code point
    assert(firstInvalidUTF8Offset("\xF4\x90\x80\x80") == 0);

    // Invalid byte following a multibyte character
    assert(firstInvalidUTF8Offset("ქ\xFF") == 3);

    // Valid embedded null
    assert(firstInvalidUTF8Offset("a\0b") == 3);
}
