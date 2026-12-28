
from pathlib import Path
import cv2

# Original SKU-110K training images
input_dir = Path(
    r"E:\RetailYOLOv12_OCC_Final\datasets\SKU110K_fixed\images\train"
)

# Separate output folder
output_dir = Path(
    r"E:\RetailYOLOv12_OCC_Final\results\clahe_sample_test"
)

output_dir.mkdir(parents=True, exist_ok=True)

# CLAHE configuration
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# Select 5 images
image_files = sorted(input_dir.glob("*.jpg"))[:5]

print("Selected images:", len(image_files))

for image_path in image_files:

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        continue

    # Convert image to LAB colour space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Apply CLAHE to brightness channel
    l, a, b = cv2.split(lab)
    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge((enhanced_l, a, b))
    enhanced = cv2.cvtColor(
        enhanced_lab, cv2.COLOR_LAB2BGR
    )

    # Side-by-side comparison
    comparison = cv2.hconcat([image, enhanced])

    cv2.imwrite(
        str(output_dir / f"enhanced_{image_path.name}"),
        enhanced
    )

    cv2.imwrite(
        str(output_dir / f"comparison_{image_path.name}"),
        comparison
    )

    print("Processed:", image_path.name)

print("CLAHE preprocessing completed!")
print("Output saved at:", output_dir)
