from ultralytics import YOLO


model = YOLO('yolov12n.yaml')

# Train the model
results = model.train(
  data='./cfg.yaml',
  epochs=5, 
  batch=8, 
  imgsz=1280,
)

# Evaluate model performance on the validation set
metrics = model.val()
license_plates = model('./data/UC3M-LP-yolo/LP/images/train/00008.jpg')[0]
