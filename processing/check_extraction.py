
import json
from pathlib import Path

file_path = Path("extracted/pages.jsonl")

pages = []

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        pages.append(json.loads(line))

print("Total pages:", len(pages))

# Find pages with very little extracted text
print("\nPages with less than 100 characters:")

for page in pages:
    content = page["page_content"]

    if len(content.strip()) < 100:
        print(
            page["metadata"]["source"],
            "Page:", page["metadata"]["page"],
            "Characters:", len(content)
        )

# Display a sample page
print("\n========== SAMPLE PAGE ==========")

for page in pages:
    if len(page["page_content"].strip()) > 500:
        print("Source:", page["metadata"]["source"])
        print("Page:", page["metadata"]["page"])
        print(page["page_content"][:2000])
        break
