
"""
Convert SKU-110K CSV annotations into YOLO detection labels.
Processes train, validation and test splits.
"""

from pathlib import Path
import pandas as pd

# Dataset directories
DATASET_ROOT = Path(
    r"E:\RetailYOLOv12_OCC_Final\datasets\SKU110K_fixed"
)

ANNOTATIONS_DIR = DATASET_ROOT / "annotations"
IMAGES_DIR = DATASET_ROOT / "images"
LABELS_DIR = DATASET_ROOT / "labels"

# Dataset splits and their CSV filenames
SPLITS = {
    "train": "annotations_train.csv",
    "val": "annotations_val.csv",
    "test": "annotations_test.csv",
}

# Original CSV has no header row
COLUMNS = [
    "image", "xmin", "ymin", "xmax", "ymax",
    "class", "image_width", "image_height"
]


def convert_split(split, csv_filename):
    """Convert one dataset split into YOLO label files."""

    csv_path = ANNOTATIONS_DIR / csv_filename
    output_dir = LABELS_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing {split}: {csv_filename}")

    # Read CSV without a header
    df = pd.read_csv(csv_path, header=None, names=COLUMNS)

    # Validate the annotation class
    if not (df["class"] == "object").all():
        raise ValueError(f"Unexpected class found in {split}")

    # Validate bounding-box coordinates
    if (
        (df["xmax"] <= df["xmin"]).any()
        or (df["ymax"] <= df["ymin"]).any()
        or (df["image_width"] <= 0).any()
        or (df["image_height"] <= 0).any()
    ):
        raise ValueError(f"Invalid bounding box found in {split}")

    # Convert pixel coordinates to normalized YOLO coordinates
    x_center = ((df["xmin"] + df["xmax"]) / 2) / df["image_width"]
    y_center = ((df["ymin"] + df["ymax"]) / 2) / df["image_height"]
    width = (df["xmax"] - df["xmin"]) / df["image_width"]
    height = (df["ymax"] - df["ymin"]) / df["image_height"]

    # Add YOLO class ID 0 (object)
    df["yolo_label"] = (
        "0 "
        + x_center.astype(str) + " "
        + y_center.astype(str) + " "
        + width.astype(str) + " "
        + height.astype(str)
    )

    # Write one .txt file per image
    for image_name, group in df.groupby("image", sort=False):
        label_name = Path(image_name).with_suffix(".txt").name
        label_path = output_dir / label_name

        label_path.write_text(
            "\n".join(group["yolo_label"]) + "\n",
            encoding="utf-8"
        )

    print(f"Annotations processed: {len(df):,}")
    print(f"Label files generated: {df['image'].nunique():,}")


if __name__ == "__main__":
    for split, csv_filename in SPLITS.items():
        convert_split(split, csv_filename)

    print("\nAll three splits converted successfully!")
