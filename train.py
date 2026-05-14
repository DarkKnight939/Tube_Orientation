from ultralytics import YOLO

# load model
model = YOLO("yolo11n.pt")

# train
model.train(
    data="data.yaml",
    epochs= 40,
    imgsz=320,
    batch=8,
    device="cpu"
)