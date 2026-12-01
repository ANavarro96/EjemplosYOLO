from ultralytics import YOLO

model = YOLO("yolo26n.pt")

FOTO = "messi.jpeg"

results = model.predict(source=FOTO, save = True, show = False,
                         conf = 0.75)

print(results)