# Disable wandb and clearml to prevent callback bugs in 8.3.20
import os
os.environ['WANDB_MODE'] = 'disabled'
os.environ['CLEARML_AGENT_SKIP_PYTHON_ENV_INSTALL'] = 'true'  # If ClearML is nagging

from ultralytics import YOLO

# Define the model with pretrained weights (use 'yolov8n-seg.pt' for nano version; adjust as needed for other sizes like 'yolov8s.pt')
model = YOLO('yolov8s-seg.pt')  # Download pretrained weights if not already present

# Specify a simple project name (no slashes!) - this becomes both the wandb project and base save dir
project_name = 'yolo_seg'  # Change this to whatever you like, e.g., 'my_project'

# Train the model
results = model.train(
    data='/mnt/d/segmentation/data.yaml',  # Path to the dataset configuration file
    epochs=10,
    project=project_name,  # Simple name: saves to /mnt/d/segmentation/models/yolo_seg/...
    name='yolo_training',  # Name of the training run (creates a subfolder)
    save_dir='/mnt/d/segmentation/models',  # Optional: Override full save path if needed (YOLOv8.3+ supports this)
    device=0,  # Use GPU (0 for first GPU); set to 'cpu' if no GPU
    workers=4,  # Number of data loader workers (adjust based on system resources)
    batch=16,  # Batch size (adjust based on GPU memory)
    imgsz=2048  # Image size (adjust if needed)
)

# Optional: Validate results after training
print(results)