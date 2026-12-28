from pathlib import Path
import cv2

ROOT = Path(r"E:\RetailYOLOv12_OCC_Final")
SOURCE = ROOT / "datasets" / "SKU110K_fixed" / "images" / "test"
LIST = ROOT / "results" / "selected_20_test_images.txt"
DEST = ROOT / "results" / "recovered_clahe_20"

DEST.mkdir(parents=True, exist_ok=True)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
names = [Path(x.strip()).name for x in LIST.read_text().splitlines() if x.strip()]

success = 0
for name in names:
    image = cv2.imread(str(SOURCE / name))
    if image is None:
        print("FAILED:", name)
        continue

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    enhanced = cv2.cvtColor(
        cv2.merge((clahe.apply(l), a, b)),
        cv2.COLOR_LAB2BGR
    )

    if cv2.imwrite(str(DEST / name), enhanced):
        success += 1
        print("Recovered:", name)

print(f"\nRecovery completed: {success}/{len(names)}")
print("Saved separately at:", DEST)
