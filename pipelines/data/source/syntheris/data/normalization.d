module syntheris.data.normalization;

import std.array : appender;
import std.uni : isWhite;
import std.utf : validate;

string normalizeLineEndings(string text)
{
    if (text.length == 0)
    {
        return text;
    }
    string result = "";

    for (size_t i = 0; i < text.length; i++)
    {
        char current = text[i];

        if (current == '\r')
        {
            result ~= '\n';

            if (i + 1 < text.length && text[i + 1] == '\n')
            {
                i++;
            }
        }
        else
        {
            result ~= current;
        }
    }
    return result;
}

string normalizeWhitespace(string text) pure @safe
{
    if (text.length == 0)
    {
        return text;
    }

    validate(text);
    auto result = appender!string();
    bool pendingSpace = false;

    foreach (dchar current; text)
    {
        if (isWhite(current))
        {
            pendingSpace = result.length > 0;
            continue;
        }

        if (pendingSpace)
        {
            result.put(' ');
            pendingSpace = false;
        }

        result.put(current);
    }

    return result[];
}
