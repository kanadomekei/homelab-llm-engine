"""Checks that the documents only point to files and headings that are there. Usage: python tests/documents.py"""

import re
import subprocess
from pathlib import Path


def headings(text: str) -> set[str]:
    """As GitHub names them in links."""
    return {
        re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
        for h in re.findall(r"^#+ (.*)$", text, re.M)
    }


files = [
    Path(f)
    for f in subprocess.run(
        ["git", "ls-files", "*.md"], capture_output=True, text=True, check=True
    ).stdout.split()
]
links = wrong = 0
for file in files:
    for link in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"```.*?```", "", file.read_text(), flags=re.S)):
        if "://" in link:
            continue
        links += 1
        path, _, heading = link.partition("#")
        to = file.parent / path if path else file
        if not to.exists() or heading and heading not in headings(to.read_text()):
            wrong += 1
            print(f"FAIL {file}: {link} leads nowhere")
print(f"{'FAIL' if wrong or not links else 'OK  '} {links} links in {len(files)} documents")
raise SystemExit(wrong > 0 or not links)
