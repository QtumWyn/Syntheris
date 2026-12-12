#!/usr/bin/env python3
"""Regenerate the self-contained Interaction Chamber with local JSON data."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
snapshot=json.loads((here/'snapshot.json').read_text())
template=(here/'chamber_template.html').read_text()
assert template.count('__DATA__')==1
output=here.parent/'output'/'Interaction-Chamber.html'
output.parent.mkdir(exist_ok=True)
output.write_text(template.replace('__DATA__',json.dumps(snapshot,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')
print(output)
