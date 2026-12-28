from pathlib import Path
import csv
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"E:\RetailYOLOv12_OCC_Final")
MODEL = ROOT / "results" / "clahe_oaf_yolov12n_30epochs" / "weights" / "best.pt"
IMAGE_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "images" / "test"
LABEL_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "labels" / "test"
LIST_FILE = ROOT / "results" / "selected_20_test_images.txt"
OUTPUT_DIR = ROOT / "results" / "batch_20_predictions"
CSV_FILE = ROOT / "results" / "batch_20_evaluation.csv"

def load_boxes(path):
    if not path.exists() or path.stat().st_size == 0:
        return np.empty((0, 4))
    return np.loadtxt(path, ndmin=2)[:, 1:5]

def to_xyxy(x):
    if len(x) == 0:
        return np.empty((0, 4))
    return np.column_stack((
        x[:, 0] - x[:, 2] / 2,
        x[:, 1] - x[:, 3] / 2,
        x[:, 0] + x[:, 2] / 2,
        x[:, 1] + x[:, 3] / 2
    ))

def match_boxes(gt, pred, threshold=0.50):
    A = to_xyxy(gt)
    B = to_xyxy(pred)

    if len(A) == 0 or len(B) == 0:
        return 0, len(B), len(A)

    inter = np.maximum(
        0,
        np.minimum(A[:, None, 2:], B[None, :, 2:])
        - np.maximum(A[:, None, :2], B[None, :, :2])
    ).prod(axis=2)

    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    iou = inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)

    pairs = sorted(
        [(iou[i, j], i, j)
         for i in range(len(A))
         for j in range(len(B))
         if iou[i, j] >= threshold],
        reverse=True
    )

    used_gt, used_pred = set(), set()
    tp = 0

    for score, i, j in pairs:
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
            tp += 1

    return tp, len(B) - tp, len(A) - tp

image_names = [
    line.strip() for line in LIST_FILE.read_text().splitlines()
    if line.strip()
]

if len(image_names) != 20:
    raise ValueError(f"Expected 20 image names, found {len(image_names)}")

images = [IMAGE_DIR / name for name in image_names]

for image_path in images:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

print("Loading trained model...")
model = YOLO(str(MODEL))

print("Generating predictions for all 20 images...")
model.predict(
    source=[str(p) for p in images],
    imgsz=320,
    conf=0.35,
    iou=0.7,
    device=0,
    save=True,
    save_txt=True,
    project=str(ROOT / "results"),
    name="batch_20_predictions",
    exist_ok=True
)

rows = []
total_tp = total_fp = total_fn = 0

print("\nEvaluating images with IoU threshold 0.50...\n")

for name in image_names:
    gt_path = LABEL_DIR / (Path(name).stem + ".txt")
    pred_path = OUTPUT_DIR / "labels" / (Path(name).stem + ".txt")

    gt = load_boxes(gt_path)
    pred = load_boxes(pred_path)

    tp, fp, fn = match_boxes(gt, pred)

    precision = tp / (tp + fp) * 100 if tp + fp else 0
    recall = tp / (tp + fn) * 100 if tp + fn else 0

    total_tp += tp
    total_fp += fp
    total_fn += fn

    rows.append({
        "Image": name,
        "Ground_Truth": len(gt),
        "Predictions": len(pred),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision_Percent": round(precision, 2),
        "Recall_Percent": round(recall, 2)
    })

    print(
        f"{name}: TP={tp}, FP={fp}, FN={fn}, "
        f"Precision={precision:.2f}%, Recall={recall:.2f}%"
    )

micro_precision = total_tp / (total_tp + total_fp) * 100 if total_tp + total_fp else 0
micro_recall = total_tp / (total_tp + total_fn) * 100 if total_tp + total_fn else 0

with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== OVERALL 20-IMAGE RESULTS ==========")
print("Total TP:", total_tp)
print("Total FP:", total_fp)
print("Total FN:", total_fn)
print(f"Micro Precision: {micro_precision:.2f}%")
print(f"Micro Recall: {micro_recall:.2f}%")
print("\nCSV saved at:", CSV_FILE)
