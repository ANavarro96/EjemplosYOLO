from ultralytics import YOLO

# Codigo sacado de: https://docs.ultralytics.com/es/modes/track
model = YOLO("yolo26n.pt")

# Rastreador predeterminado (TrackTrack)
results = model.track(source="https://youtu.be/LNwODJXcvt4", show=True)

# Cambiar a ByteTrack
results = model.track(source="https://youtu.be/LNwODJXcvt4", show=True, tracker="bytetrack.yaml")