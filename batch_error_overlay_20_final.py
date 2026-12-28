
from pathlib import Path
import cv2
import csv

ROOT = Path(r"E:\RetailYOLOv12_OCC_Final")
IMAGE_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "images" / "test"
GT_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "labels" / "test"
PRED_DIR = ROOT / "results" / "batch_20_predictions" / "labels"
LIST_FILE = ROOT / "results" / "selected_20_test_images.txt"
OUT_DIR = ROOT / "results" / "error_analysis_20_overlays_oafusion_conf035"

OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_boxes(path):
    boxes = []
    if not path.exists():
        return boxes

    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue

        x, y, w, h = map(float, parts[1:5])
        boxes.append((x, y, w, h))

    return boxes


def iou(a, b):
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2

    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2

    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))

    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter

    return inter / union if union > 0 else 0


names = [
    Path(x.strip()).name
    for x in LIST_FILE.read_text().splitlines()
    if x.strip()
]

rows = []

for name in names:
    stem = Path(name).stem

    image = cv2.imread(str(IMAGE_DIR / name))

    if image is None:
        print(f"SKIPPED: image missing - {name}")
        continue

    h, w = image.shape[:2]

    gt = read_boxes(GT_DIR / f"{stem}.txt")
    pred = read_boxes(PRED_DIR / f"{stem}.txt")

    pairs = []

    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            score = iou(g, p)

            if score >= 0.5:
                pairs.append((score, gi, pi))

    pairs.sort(reverse=True)

    used_gt = set()
    used_pred = set()

    for score, gi, pi in pairs:
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)

    tp = len(used_gt)
    fn = len(gt) - tp
    fp = len(pred) - tp

    # Green: missed ground-truth boxes (FN)
    for i, box in enumerate(gt):
        if i not in used_gt:
            x, y, bw, bh = box

            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)

            cv2.rectangle(
                image, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

    # Blue: matched predictions; Red: false positives
    for i, box in enumerate(pred):
        x, y, bw, bh = box

        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)

        color = (255, 0, 0) if i in used_pred else (0, 0, 255)

        cv2.rectangle(
            image, (x1, y1), (x2, y2), color, 2
        )

    cv2.imwrite(str(OUT_DIR / f"{stem}_error.jpg"), image)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    rows.append([
        name,
        len(gt),
        len(pred),
        tp,
        fp,
        fn,
        round(precision * 100, 2),
        round(recall * 100, 2)
    ])

    print(f"{name}: TP={tp}, FP={fp}, FN={fn}")


with (OUT_DIR / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "Image", "GT", "Predictions", "TP", "FP", "FN",
        "Precision_%", "Recall_%"
    ])

    writer.writerows(rows)


print("\nCompleted overlays:", len(rows), "/", len(names))
print("Output folder:", OUT_DIR)

