from pathlib import Path
import time
import cv2
import pandas as pd
from ultralytics import YOLO

base = Path(__file__).parent
video_path = base / "sample.mp4"
model = YOLO("yolo11n.pt")

configs = [
    ("conf025_640", 0.25, 640),
    ("conf065_640", 0.65, 640),
]

rows = []
for name, conf, imgsz in configs:
    cap = cv2.VideoCapture(str(video_path))
    frames, total_det, t0 = 0, 0, time.perf_counter()
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        res = model(frame, conf=conf, imgsz=imgsz, classes=[0], verbose=False)
        boxes = res[0].boxes
        total_det += len(boxes) if boxes is not None else 0
    cap.release()
    dt = max(time.perf_counter() - t0, 1e-6)
    rows.append({"run": name, "frames": frames, "total_det": total_det, "fps": round(frames / dt, 2)})

df = pd.DataFrame(rows)
df.to_csv(base / "results.csv", index=False)
print(df.to_string(index=False))