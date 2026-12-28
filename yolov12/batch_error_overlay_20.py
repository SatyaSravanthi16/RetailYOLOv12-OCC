from pathlib import Path
import cv2
import csv

ROOT = Path(r"E:\RetailYOLOv12_OCC_Final")
IMAGE_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "images" / "test"
GT_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "labels" / "test"
PRED_DIR = ROOT / "results" / "batch_20_predictions" / "labels"
LIST_FILE = ROOT / "results" / "selected_20_test_images.txt"
OUT_DIR = ROOT / "results" / "error_analysis_20_overlays"

OUT_DIR.mkdir(parents=True, exist_ok=True)

def read_labels(path):
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cls, x, y, w, h = map(float, parts[:5])
            boxes.append((cls, x, y, w, h))
    return boxes

def iou(a, b):
    ax1, ay1 = a[1] - a[3]/2, a[2] - a[4]/2
    ax2, ay2 = a[1] + a[3]/2, a[2] + a[4]/2
    bx1, by1 = b[1] - b[3]/2, b[2] - b[4]/2
    bx2, by2 = b[1] + b[3]/2, b[2] + b[4]/2
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[3]*a[4] + b[3]*b[4] - inter
    return inter / union if union > 0 else 0

def pixel_box(box, width, height):
    _, x, y, w, h = box
    return (
        int((x-w/2)*width), int((y-h/2)*height),
        int((x+w/2)*width), int((y+h/2)*height)
    )

names = [x.strip() for x in LIST_FILE.read_text().splitlines() if x.strip()]
summary = []

for name in names:
    image_path = IMAGE_DIR / name
    gt_path = GT_DIR / (Path(name).stem + ".txt")
    pred_path = PRED_DIR / (Path(name).stem + ".txt")

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"SKIPPED: Cannot read image {name}")
        continue

    gt = read_labels(gt_path)
    pred = read_labels(pred_path)

    pairs = []
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            if int(p[0]) == int(g[0]):
                score = iou(p, g)
                if score >= 0.5:
                    pairs.append((score, pi, gi))

    pairs.sort(reverse=True)
    matched_pred, matched_gt = set(), set()
    for score, pi, gi in pairs:
        if pi not in matched_pred and gi not in matched_gt:
            matched_pred.add(pi)
            matched_gt.add(gi)

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    h, w = image.shape[:2]

    # Draw missed ground-truth boxes in green.
    for gi, box in enumerate(gt):
        if gi not in matched_gt:
            x1, y1, x2, y2 = pixel_box(box, w, h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, "FN", (x1, max(18, y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    # Draw matched predictions in blue and false positives in red.
    for pi, box in enumerate(pred):
        x1, y1, x2, y2 = pixel_box(box, w, h)
        if pi in matched_pred:
            color, label = (255, 0, 0), "TP"
        else:
            color, label = (0, 0, 255), "FP"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, max(18, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    cv2.rectangle(image, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.putText(image, f"{name} | TP:{tp} FP:{fp} FN:{fn}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)

    cv2.imwrite(str(OUT_DIR / name), image)
    summary.append({
        "image": name, "GT": len(gt), "Predictions": len(pred),
        "TP": tp, "FP": fp, "FN": fn,
        "Precision_percent": round(precision*100, 2),
        "Recall_percent": round(recall*100, 2)
    })
    print(f"{name}: TP={tp}, FP={fp}, FN={fn}")

csv_path = OUT_DIR / "error_analysis_summary.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "image", "GT", "Predictions", "TP", "FP", "FN",
        "Precision_percent", "Recall_percent"
    ])
    writer.writeheader()
    writer.writerows(summary)

print(f"\nCompleted: {len(summary)} images")
print(f"Overlays saved in: {OUT_DIR}")
print(f"Summary CSV: {csv_path}")
