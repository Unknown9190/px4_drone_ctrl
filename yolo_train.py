from ultralytics import YOLO

model = YOLO("./yolo11n.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(data="/home/timer/Downloads/BucketyProject.v8i.yolov8/data.yaml", epochs=100, imgsz=640, batch=0.5)