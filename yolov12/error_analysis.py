from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

root = Path(r"E:\RetailYOLOv12_OCC_Final")
image_path = root / "datasets/SKU110K_CLAHE/images/test/test_1702.jpg"
label_path = root / "datasets/SKU110K_CLAHE/labels/test/test_1702.txt"
model_path = root / "results/clahe_oaf_lite_yolov12n_30epochs/weights/best.pt"
output_path = root / "results/error_analysis_test_1702.jpg"

model = YOLO(str(model_path))
image = cv2.imread(str(image_path))
h, w = image.shape[:2]

gt = []
for line in label_path.read_text().splitlines():
    values = list(map(float, line.split()))
    _, x, y, bw, bh = values[:5]
    gt.append([(x-bw/2)*w, (y-bh/2)*h,
               (x+bw/2)*w, (y+bh/2)*h])

result = model.predict(
    source=str(image_path), imgsz=320,
    conf=0.25, iou=0.7, device=0, verbose=False
)[0]

pred = result.boxes.xyxy.cpu().numpy()
matched_gt = set()
matched_pred = set()

def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / (area_a + area_b - inter + 1e-9)

candidates = []
for gi, g in enumerate(gt):
    for pi, p in enumerate(pred):
        score = box_iou(g, p)
        if score >= 0.5:
            candidates.append((score, gi, pi))

for score, gi, pi in sorted(candidates, reverse=True):
    if gi not in matched_gt and pi not in matched_pred:
        matched_gt.add(gi)
        matched_pred.add(pi)

for i, box in enumerate(gt):
    if i not in matched_gt:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1,y1), (x2,y2), (0,255,0), 2)

for i, box in enumerate(pred):
    x1, y1, x2, y2 = map(int, box)
    color = (255,0,0) if i in matched_pred else (0,0,255)
    cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)

cv2.imwrite(str(output_path), image)

print("Ground truth:", len(gt))
print("Predictions:", len(pred))
print("True Positives:", len(matched_gt))
print("False Negatives:", len(gt)-len(matched_gt))
print("False Positives:", len(pred)-len(matched_pred))
print("Saved:", output_path)
