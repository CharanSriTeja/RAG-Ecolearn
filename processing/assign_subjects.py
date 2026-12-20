
import json
from pathlib import Path

INPUT_FILE = Path("processed/enriched_pages.jsonl")
OUTPUT_FILE = Path("processed/final_pages.jsonl")

SUBJECT_MAPPING = {
    "class_10_Agriculture.pdf": "Geography",
    "class_10_Minerals and Energy Resources.pdf": "Geography",
    "class_10_Our Environment.pdf": "Science",
    "class_10_Water Resources.pdf": "Geography",
    "class_10_Wildlife and Forest Resources.pdf": "Geography",

    "class_11_Biointeractive  Organisms and Populations.pdf": "Biology",

    "class_12_BIODIVERSITY AND CONSERVATION.pdf": "Biology",
    "class_12_Ecosystem.pdf": "Biology",

    "class_6_A Journey through states of water.pdf": "Science",
    "class_6_Landforms and Life.pdf": "Science",
    "class_6_Materials Around Us.pdf": "Science",
    "class_6_Nature’s Treasures.pdf": "Science",

    "class_7_Heat Transfer.pdf": "Science",
    "class_7_Life Processes.pdf": "Science",

    "class_8_Agriculture.pdf": "Geography",
    "class_8_COAL AND PETROLEUM.pdf": "Science",
    "class_8_CONSERVATION OF PLANTS AND ANIMALS.pdf": "Science",
    "class_8_Land, Soil, Water,Natural Vegetation and wildlife resources.pdf": "Geography",
    "class_8_Our Home Earth A Unique Planet.pdf": "Geography",
    "class_8_Resources.pdf": "Geography",

    "class_9_Diversity and Classification.pdf": "Science",
}


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    unknown = set()

    with INPUT_FILE.open("r", encoding="utf-8") as infile, \
         OUTPUT_FILE.open("w", encoding="utf-8") as outfile:

        for line in infile:
            record = json.loads(line)

            source = record["metadata"]["source"]
            subject = SUBJECT_MAPPING.get(source)

            if subject is None:
                unknown.add(source)
            else:
                record["metadata"]["subject"] = subject

            outfile.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            total += 1

    print("Subject assignment completed!")
    print(f"Total pages processed: {total}")
    print(f"Output: {OUTPUT_FILE}")

    if unknown:
        print("\nFiles without subject mapping:")
        for source in sorted(unknown):
            print(source)
    else:
        print("All PDF files have a subject assigned!")


if __name__ == "__main__":
    main()
