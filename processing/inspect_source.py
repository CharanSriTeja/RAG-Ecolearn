
from pathlib import Path

file = Path(
    "extracted/markdown/class_10_Agriculture.md"
)

text = file.read_text(encoding="utf-8")

print(text[:7000])
