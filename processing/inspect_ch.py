
import json
from pathlib import Path

FILE = Path("processed/chunks.jsonl")

chunks = []

with FILE.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            chunks.append(json.loads(line))

print("Total chunks:", len(chunks))

# Show the first 3 chunks.
for chunk in chunks[:3]:
    print("\n" + "=" * 70)
    print("Chunk ID:", chunk["metadata"]["chunk_id"])
    print("Source:", chunk["metadata"]["source"])
    print("Class:", chunk["metadata"]["class"])
    print("Subject:", chunk["metadata"]["subject"])
    print("Chapter:", chunk["metadata"]["chapter"])
    print("Pages:", chunk["metadata"]["pages"])
    print("Headings:", chunk["metadata"]["heading_paths"])
    print("Characters:", len(chunk["page_content"]))
    print("\nCONTENT:\n")
    print(chunk["page_content"])
