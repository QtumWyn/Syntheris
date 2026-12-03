module unit.unicode_test;

import syntheris.data.unicode :
countCodePoints,
firstInvalidUTF8Offset;

import std.exception : assertThrown;
import std.utf : UTFException;

unittest
{
    assert(countCodePoints("") == 0);
    assert(countCodePoints("Syntheris") == 9);
    assert(countCodePoints("ქართული") == 7);
    assert(countCodePoints("🦇") == 1);

    // Move the remaining code point regression tests here.
}

unittest
{
    assert(firstInvalidUTF8Offset("") == 0);
    assert(firstInvalidUTF8Offset("abc") == 3);
    assert(firstInvalidUTF8Offset("abc\xFF") == 3);

    // Move the remaining UTF-8 regression tests here.
}
