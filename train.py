from ultralytics import YOLO

# For pose estimation
model = YOLO('yolov8n-pose.pt')


results = model.train(
    data='coco8-pose.yaml',
    epochs=5,
    imgsz=640,
    batch=4,
    name='yolov8n_pose_estimation_check'
)
