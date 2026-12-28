from pathlib import Path
import cv2

root = Path(r"E:\RetailYOLOv12_OCC_Final")
image_path = root / "datasets/SKU110K_CLAHE/images/test/test_1702.jpg"
label_path = root / "datasets/SKU110K_CLAHE/labels/test/test_1702.txt"
output_path = root / "results/ground_truth_test_1702.jpg"

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)

height, width = image.shape[:2]
count = 0

for line in label_path.read_text().splitlines():
    values = list(map(float, line.split()))
    _, x, y, w, h = values[:5]

    x1 = int((x - w / 2) * width)
    y1 = int((y - h / 2) * height)
    x2 = int((x + w / 2) * width)
    y2 = int((y + h / 2) * height)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    count += 1

cv2.imwrite(str(output_path), image)
print(f"Ground-truth boxes: {count}")
print(f"Saved: {output_path}")
