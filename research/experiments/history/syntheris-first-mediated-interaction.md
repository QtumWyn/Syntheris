# Syntheris: first mediated CLI interaction

**Reported:** 2026-12-14. User-supplied terminal transcript; not a separately reproduced test run.

```text
========================================
          S Y N T H E R I S
========================================
Maximum intelligence. Minimum matter.

[ONLINE]  Strong Force
[EXCITED] Impulse
[DORMANT] Core (not loaded)

Enter /help for available commands.

Wyn > 100 * 2
Syntherisᴵᴹᴾᵁᴸˢᴱ > 200
Wyn > 50000 / 50
Syntherisᴵᴹᴾᵁᴸˢᴱ > 1000
Wyn > 256 / 4
Syntherisᴵᴹᴾᵁᴸˢᴱ > 64
Wyn > 7830236 + 12 / 300 
Syntherisᴵᴹᴾᵁᴸˢᴱ > Unsupported computation.
Wyn > 49302 + 473829
Syntherisᴵᴹᴾᵁᴸˢᴱ > 523131
Wyn >
```

All five observed responses are consistent with the implemented single-binary-operator, signed-i64 grammar and checked arithmetic policy. The fourth correctly rejects trailing unsupported syntax rather than evaluating only part of the request. The CLI does not load a neural Core. This establishes an operational mediated interaction, not general language understanding or a performance certification.

First recorded interactive computation: `100 * 2 = 200`. Preserve alongside the original statistical generation, *Whinje*.
