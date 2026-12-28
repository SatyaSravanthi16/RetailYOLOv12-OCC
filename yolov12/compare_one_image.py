import numpy as np
from pathlib import Path

g = Path(r"E:\RetailYOLOv12_OCC_Final\datasets\SKU110K_CLAHE\labels\test\test_1852.txt")
p = Path(r"E:\RetailYOLOv12_OCC_Final\results\test_1852_comparison\labels\test_1852.txt")

A0 = np.loadtxt(g, ndmin=2)[:, 1:5]
B0 = np.loadtxt(p, ndmin=2)[:, 1:5]

def to_xyxy(x):
    return np.column_stack((
        x[:, 0] - x[:, 2] / 2,
        x[:, 1] - x[:, 3] / 2,
        x[:, 0] + x[:, 2] / 2,
        x[:, 1] + x[:, 3] / 2
    ))

A = to_xyxy(A0)
B = to_xyxy(B0)

inter = np.maximum(
    0,
    np.minimum(A[:, None, 2:], B[None, :, 2:])
    - np.maximum(A[:, None, :2], B[None, :, :2])
).prod(axis=2)

area_A = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
area_B = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])

iou = inter / (area_A[:, None] + area_B[None, :] - inter + 1e-9)

pairs = sorted(
    [(iou[i, j], i, j)
     for i in range(len(A))
     for j in range(len(B))
     if iou[i, j] >= 0.5],
    reverse=True
)

used_gt = set()
used_pred = set()
tp = 0

for score, i, j in pairs:
    if i not in used_gt and j not in used_pred:
        used_gt.add(i)
        used_pred.add(j)
        tp += 1

fp = len(B) - tp
fn = len(A) - tp

print("Ground Truth:", len(A))
print("Predictions:", len(B))
print("TP:", tp, "| FP:", fp, "| FN:", fn)
print("Precision:", round(tp / (tp + fp) * 100, 2), "%")
print("Recall:", round(tp / (tp + fn) * 100, 2), "%")
print("IoU threshold: 0.50")
