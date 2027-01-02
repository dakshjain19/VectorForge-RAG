#!/usr/bin/env python3
"""Static frontend checks for the single-file dashboard."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys


class InlineScripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_script = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "script" and not dict(attrs).get("src"):
            self.in_script = True

    def handle_endtag(self, tag):
        if tag.lower() == "script":
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            self.parts.append(data)


html = Path("index.html").read_text(encoding="utf-8")
parser = InlineScripts()
parser.feed(html)
script = "\n".join(parser.parts)
if not script.strip():
    raise SystemExit("No inline JavaScript found in index.html")

subprocess.run(["node", "--check"], input=script, text=True, check=True)

required = [
    "@media (max-width: 900px)",
    "@media (prefers-reduced-motion: reduce)",
    'id="readOnlyBadge"',
    "readOnlyMode=!!d.readOnly",
    "INSPECTOR",
    "async function inspectDocuments()",
    "/doc/inspect",
]
missing = [item for item in required if item not in html]
if missing:
    raise SystemExit("Missing frontend regression markers: " + ", ".join(missing))

print("VectorForge frontend syntax and responsive/read-only smoke checks passed.")
