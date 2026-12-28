from pathlib import Path
import cv2
import csv

ROOT = Path(r"E:\RetailYOLOv12_OCC_Final")
IMAGE_DIR = ROOT / "results" / "recovered_clahe_20"
GT_DIR = ROOT / "datasets" / "SKU110K_CLAHE" / "labels" / "test"
PRED_DIR = ROOT / "results" / "batch_20_predictions" / "labels"
LIST_FILE = ROOT / "results" / "selected_20_test_images.txt"
OUT_DIR = ROOT / "results" / "error_analysis_20_overlays_fixed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def read_labels(path):
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                boxes.append(tuple(map(float, p[:5])))
    return boxes

def iou(a, b):
    ax1, ay1, ax2, ay2 = a[1]-a[3]/2, a[2]-a[4]/2, a[1]+a[3]/2, a[2]+a[4]/2
    bx1, by1, bx2, by2 = b[1]-b[3]/2, b[2]-b[4]/2, b[1]+b[3]/2, b[2]+b[4]/2
    iw, ih = max(0, min(ax2,bx2)-max(ax1,bx1)), max(0, min(ay2,by2)-max(ay1,by1))
    inter = iw*ih
    union = a[3]*a[4]+b[3]*b[4]-inter
    return inter/union if union > 0 else 0

def pixel_box(box, w, h):
    _, x, y, bw, bh = box
    return (int((x-bw/2)*w), int((y-bh/2)*h), int((x+bw/2)*w), int((y+bh/2)*h))

names = [Path(x.strip()).name for x in LIST_FILE.read_text().splitlines() if x.strip()]
summary = []

for name in names:
    image = cv2.imread(str(IMAGE_DIR / name))
    if image is None:
        print("MISSING IMAGE:", name)
        continue

    gt = read_labels(GT_DIR / (Path(name).stem + ".txt"))
    pred = read_labels(PRED_DIR / (Path(name).stem + ".txt"))

    pairs = sorted(
        [(iou(p, g), pi, gi) for pi, p in enumerate(pred)
         for gi, g in enumerate(gt) if int(p[0]) == int(g[0]) and iou(p, g) >= 0.5],
        reverse=True
    )
    mp, mg = set(), set()
    for score, pi, gi in pairs:
        if pi not in mp and gi not in mg:
            mp.add(pi)
            mg.add(gi)

    tp, fp, fn = len(mp), len(pred)-len(mp), len(gt)-len(mg)
    h, w = image.shape[:2]

    for gi, box in enumerate(gt):
        if gi not in mg:
            x1,y1,x2,y2 = pixel_box(box,w,h)
            cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(image,"FN",(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1)

    for pi, box in enumerate(pred):
        x1,y1,x2,y2 = pixel_box(box,w,h)
        color, label = ((255,0,0),"TP") if pi in mp else ((0,0,255),"FP")
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        cv2.putText(image,label,(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.45,color,1)

    cv2.rectangle(image,(0,0),(w,32),(0,0,0),-1)
    cv2.putText(image,f"{name} | TP:{tp} FP:{fp} FN:{fn}",(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)
    cv2.imwrite(str(OUT_DIR / name),image)

    summary.append({
        "image":name,"GT":len(gt),"Predictions":len(pred),
        "TP":tp,"FP":fp,"FN":fn,
        "Precision_percent":round(tp/(tp+fp)*100,2) if tp+fp else 0,
        "Recall_percent":round(tp/(tp+fn)*100,2) if tp+fn else 0
    })
    print(f"{name}: TP={tp}, FP={fp}, FN={fn}")

with (OUT_DIR / "error_analysis_summary.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0].keys()) if summary else [])
    if summary:
        writer.writeheader()
        writer.writerows(summary)

print(f"\nCompleted: {len(summary)}/{len(names)}")
print("Output:",OUT_DIR)
