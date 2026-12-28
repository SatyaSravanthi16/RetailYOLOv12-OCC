import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shutil
from ultralytics import YOLO

WEIGHTS = r"E:\RetailYOLOv12_OCC_Final\weights\yolov12n.pt"
DATA = r"E:\RetailYOLOv12_OCC_Final\configs\sku110k_rehearsal.yaml"
PROJECT = r"E:\RetailYOLOv12_OCC_Final\results\resume_rehearsal"

model = YOLO(WEIGHTS)

def pause_after_epoch_one(trainer):
    completed_epoch = trainer.epoch + 1

    if completed_epoch == 1:
        backup = Path(trainer.wdir) / "backup_epoch1.pt"
        shutil.copy2(trainer.last, backup)
        print(f"\nCheckpoint backup created: {backup}")
        input("Epoch 1 saved. Press Ctrl+C to test interruption: ")

model.add_callback("on_fit_epoch_end", pause_after_epoch_one)

model.train(
    data=DATA,
    epochs=3,
    imgsz=320,
    batch=1,
    workers=0,
    device=0,
    amp=False,
    cache=False,
    optimizer="auto",
    seed=0,
    deterministic=True,
    patience=10,
    project=PROJECT,
    name="pause_test",
    exist_ok=True,
    save=True,
    plots=False,
)
