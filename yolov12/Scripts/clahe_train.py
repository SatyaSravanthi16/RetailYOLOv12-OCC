import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

WEIGHTS = Path(r"E:\RetailYOLOv12_OCC_Final\weights\yolov12n.pt")
DATA = r"E:\RetailYOLOv12_OCC_Final\configs\sku110k_clahe_matched.yaml"
PROJECT = Path(r"E:\RetailYOLOv12_OCC_Final\results")
NAME = "clahe_yolov12n_30epochs"

RUN_DIR = PROJECT / NAME
LAST = RUN_DIR / "weights" / "last.pt"

if LAST.exists():
    print(f"Resuming from checkpoint: {LAST}")
    model = YOLO(str(LAST))
    resume_training = True
else:
    print(f"Starting fresh from pretrained weights: {WEIGHTS}")
    model = YOLO(str(WEIGHTS))
    resume_training = False


def pause_after_ten_epochs(trainer):
    completed_epoch = trainer.epoch + 1

    if completed_epoch in (10, 20):
        print(f"\nCheckpoint saved after epoch {completed_epoch}.")
        input(
            f"Session {completed_epoch // 10} completed. "
            "Press Ctrl+C to stop safely and resume next session later: "
        )


model.add_callback("on_fit_epoch_end", pause_after_ten_epochs)

train_args = {
    "data": DATA,
    "epochs": 30,
    "imgsz": 320,
    "batch": 1,
    "workers": 0,
    "device": 0,
    "amp": False,
    "cache": False,
    "optimizer": "auto",
    "seed": 0,
    "deterministic": True,
    "patience": 10,
    "close_mosaic": 10,
    "project": str(PROJECT),
    "name": NAME,
    "exist_ok": True,
    "save": True,
    "plots": True,
    "pretrained": True,
}

model.train(resume=resume_training, **train_args)
