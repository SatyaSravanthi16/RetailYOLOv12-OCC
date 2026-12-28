from pathlib import Path
import cv2
import numpy as np

ROOT = Path(r"E:\RetailYOLOv12_OCC_Final")
IMAGE = ROOT / "datasets/SKU110K_CLAHE/images/test/test_1702.jpg"
GT_FILE = ROOT / "datasets/SKU110K_CLAHE/labels/test/test_1702.txt"
PRED_FILE = ROOT / "results/batch_20_predictions/labels/test_1702.txt"
OUTPUT = ROOT / "results/error_analysis_test_1702_batch.jpg"

def load_boxes(path):
    return np.loadtxt(path, ndmin=2)[:, 1:5]

def to_xyxy(x):
    return np.column_stack((
        x[:, 0] - x[:, 2] / 2,
        x[:, 1] - x[:, 3] / 2,
        x[:, 0] + x[:, 2] / 2,
        x[:, 1] + x[:, 3] / 2
    ))

gt = load_boxes(GT_FILE)
pred = load_boxes(PRED_FILE)

A, B = to_xyxy(gt), to_xyxy(pred)

inter = np.maximum(
    0, np.minimum(A[:, None, 2:], B[None, :, 2:])
    - np.maximum(A[:, None, :2], B[None, :, :2])
).prod(axis=2)

area_a = (A[:, 2]-A[:, 0]) * (A[:, 3]-A[:, 1])
area_b = (B[:, 2]-B[:, 0]) * (B[:, 3]-B[:, 1])
iou = inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)

pairs = sorted(
    [(iou[i,j], i, j) for i in range(len(A))
     for j in range(len(B)) if iou[i,j] >= 0.50],
    reverse=True
)

used_gt, used_pred = set(), set()
for score, i, j in pairs:
    if i not in used_gt and j not in used_pred:
        used_gt.add(i)
        used_pred.add(j)

image = cv2.imread(str(IMAGE))
h, w = image.shape[:2]

def draw(box, color):
    x1, y1, x2, y2 = box
    p1 = (int(x1*w), int(y1*h))
    p2 = (int(x2*w), int(y2*h))
    cv2.rectangle(image, p1, p2, color, 2)

for i, box in enumerate(A):
    if i not in used_gt:
        draw(box, (0, 255, 0))

for j, box in enumerate(B):
    draw(box, (255, 0, 0) if j in used_pred else (0, 0, 255))

cv2.imwrite(str(OUTPUT), image)

print("Ground truth:", len(gt))
print("Predictions:", len(pred))
print("True Positives:", len(used_gt))
print("False Negatives:", len(gt)-len(used_gt))
print("False Positives:", len(pred)-len(used_pred))
print("Saved:", OUTPUT)
