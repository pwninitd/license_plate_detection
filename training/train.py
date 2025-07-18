from ultralytics import YOLO

model = YOLO('yolov12n.yaml')

# Train the model
results = model.train(
  data='./data/cfg.yaml',
  epochs=1, 
  batch=8, 
  imgsz=680,
)

# Evaluate model performance on the validation set
metrics = model.val()

# Perform object detection on an image
model.export(format="engine", half=True)  # or format="onnx"
