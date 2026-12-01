from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
FOTO = BASE / "messi.jpeg"

model = YOLO("yolo26n.pt")
model = YOLO("EjemplosYOLO/runs/detect/train/weights/last.pt")
results = model.predict(source=FOTO, save = True, show = False, conf = 0.50)

print(results)