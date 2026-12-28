
from pathlib import Path
import cv2
import os
import shutil
import time

# Original dataset: read-only source
SOURCE = Path(
    r"E:\RetailYOLOv12_OCC_Final\datasets\SKU110K_fixed"
)

# Duplicate dataset: CLAHE output destination
DEST = Path(
    r"E:\RetailYOLOv12_OCC_Final\datasets\SKU110K_CLAHE"
)

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# CLAHE settings
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

total_processed = 0
total_failed = 0
failed_files = []

print("Starting full dataset CLAHE preprocessing...")
print("Original:", SOURCE)
print("Destination:", DEST)

start_time = time.time()

for split in SPLITS:

    source_dir = SOURCE / "images" / split
    dest_dir = DEST / "images" / split
    label_dir = DEST / "labels" / split

    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    if not dest_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Destination images or labels missing for {split}"
        )

    image_files = sorted(
        f for f in source_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"\nProcessing {split}: {len(image_files)} images")

    for index, image_path in enumerate(image_files, start=1):

        destination_path = dest_dir / image_path.name
        temp_path = dest_dir / (
            image_path.stem + ".clahe_tmp" + image_path.suffix
        )

        image = cv2.imread(str(image_path))

        if image is None:
            total_failed += 1
            failed_files.append(
                f"{split}/{image_path.name}"
            )
            print(f"WARNING: Could not read {image_path.name}")
            continue

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        enhanced_l = clahe.apply(l_channel)

        enhanced_lab = cv2.merge(
            (enhanced_l, a_channel, b_channel)
        )

        enhanced = cv2.cvtColor(
            enhanced_lab, cv2.COLOR_LAB2BGR
        )

        success = cv2.imwrite(str(temp_path), enhanced)

        if not success:
            total_failed += 1
            failed_files.append(
                f"{split}/{image_path.name} (write failed)"
            )
            continue

        # Replace only the duplicate image.
        os.replace(temp_path, destination_path)
        total_processed += 1

        if index % 250 == 0 or index == len(image_files):
            print(
                f"{split}: {index}/{len(image_files)} "
                f"| Successfully processed: {total_processed}"
            )

elapsed = (time.time() - start_time) / 60

# Save processing report
report_path = DEST / "clahe_processing_report.txt"

with open(report_path, "w", encoding="utf-8") as report:
    report.write("CLAHE Full Dataset Processing Report\n")
    report.write("------------------------------------\n")
    report.write(f"Processed images: {total_processed}\n")
    report.write(f"Failed images: {total_failed}\n")
    report.write(f"Elapsed minutes: {elapsed:.2f}\n")
    report.write("CLAHE clipLimit: 2.0\n")
    report.write("CLAHE tileGridSize: (8, 8)\n")
    report.write("\nFailed files:\n")
    report.write("\n".join(failed_files))

print("\n========== FINAL REPORT ==========")
print("Successfully processed:", total_processed)
print("Failed images:", total_failed)
print(f"Time taken: {elapsed:.2f} minutes")
print("Report saved at:", report_path)

if total_failed:
    print("Please inspect failed files before training.")
else:
    print("All images processed successfully!")
