import torch
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tkinter import Tk, filedialog, messagebox
import matplotlib
from matplotlib.widgets import Button
from data_managers import BackupManager, LabelManager

# Enforce the use of a specific backend
matplotlib.use('TkAgg')

# Define class names to match the first script
class_names = [
    "BDJT", "BDTR", "BKRD", "BLKS", "BLSP", "BLST", "BRSP", "CLSP",
    "DISC", "FLWS", "FRMT", "LDFL", "METL", "MLDD", "MRKR", "NONE",
    "NONF", "PLIN", "PLPR", "PLTO", "PNCH", "SETU", "UDCR"
]

# Load the YOLO model
model_path = r"/mnt/d/segmentation/yolo_seg/yolo_training5/weights/best.pt"
model = YOLO(model_path)

# Initialize BackupManager and LabelManager
backup_manager = BackupManager()
label_manager = LabelManager()

# Helper function to load labels (for segmentation: return polygons)
def load_labels(label_path):
    if not os.path.exists(label_path):
        return None
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        labels = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5 or len(parts) % 2 == 0:  # At least class + 2 points (4 coords), even number after class
                continue  # Skip invalid lines
            cls = int(parts[0])
            coords = [float(p) for p in parts[1:]]
            points = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]  # normalized (x,y) pairs
            labels.append((cls, points))
        return labels
    except Exception as e:
        print(f"Error loading labels from {label_path}: {e}")
        return None

# Helper function to get predictions for a single image (for segmentation: return polygons)
def get_predictions(image_path):
    """
    Get predictions for a single image.
    
    Error Handling:
        - Catches and logs model inference failures
        - Returns empty list on any error
        - Filters invalid predictions
    
    Validates: Requirements 11.1, 11.4
    """
    try:
        results = model([image_path])
        predicted_polys = []
        for result in results:
            if result.masks is not None and result.masks.xy:
                masks_xy = result.masks.xy  # list of np arrays (N,2), absolute pixels
                confidences = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                
                # Filter by confidence threshold (e.g., >0.25)
                valid_indices = confidences > 0.25
                if valid_indices.sum() == 0:
                    return []
                
                filtered_masks = [masks_xy[i] for i in range(len(masks_xy)) if valid_indices[i]]
                filtered_classes = classes[valid_indices]
                filtered_confidences = confidences[valid_indices]
                
                # Prepare predictions: take top per class or all
                class_predictions = {}
                for i, cls in enumerate(filtered_classes):
                    cls_int = int(cls)
                    if cls_int not in class_predictions:
                        class_predictions[cls_int] = []
                    class_predictions[cls_int].append((filtered_masks[i], filtered_confidences[i]))
                
                # Sort by conf and take top 2 per class (or all)
                h, w = get_image_size(image_path)
                for cls, preds in class_predictions.items():
                    preds.sort(key=lambda x: x[1], reverse=True)  # sort by conf desc
                    for mask, conf in preds[:2]:  # top 2
                        # Normalize and validate coordinates
                        points = []
                        valid_polygon = True
                        for x, y in mask:
                            norm_x = float(x) / w
                            norm_y = float(y) / h
                            # Filter invalid coordinates (Requirement 11.4)
                            if not (0 <= norm_x <= 1 and 0 <= norm_y <= 1):
                                valid_polygon = False
                                break
                            points.append((norm_x, norm_y))
                        
                        if valid_polygon and len(points) >= 3:
                            predicted_polys.append((cls, points))
                
                return predicted_polys
            else:
                return []
    except Exception as e:
        error_msg = f"Error getting predictions for {os.path.basename(image_path)}: {str(e)}"
        print(f"ERROR: {error_msg}")
        return []

# Helper function to get image dimensions
def get_image_size(image_path):
    image = cv2.imread(image_path)
    if image is not None:
        return image.shape[:2]  # (height, width)
    return 2048, 1728  # fallback dimensions from your training

# Helper function to plot polygons
def plot_polygons(image, polys, color, label):
    if polys is None or len(polys) == 0:
        return
    h, w, _ = image.shape
    for cls, points_norm in polys:
        points_abs = np.array([(int(x * w), int(y * h)) for x, y in points_norm], np.int32)
        if len(points_abs) < 3:
            continue
        cv2.polylines(image, [points_abs], isClosed=True, color=color, thickness=2)
        # Label at first point
        x1, y1 = points_abs[0]
        class_name = class_names[int(cls)] if 0 <= int(cls) < len(class_names) else f"Class{int(cls)}"
        cv2.putText(image, f"{label}: {class_name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

# File selector to choose the initial image
def choose_initial_image():
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.bmp")]
    )
    root.destroy()
    return file_path

# Get list of image files
image_dir = r"/mnt/d/segmentation/images/train"
label_dir = r"/mnt/d/segmentation/labels/train"

if not os.path.exists(image_dir):
    raise FileNotFoundError(f"Image directory not found: {image_dir}")

image_names = [f for f in os.listdir(image_dir) if f.endswith('.bmp')]
if not image_names:
    raise FileNotFoundError(f"No .bmp images found in {image_dir}")

# Cache for loaded data (optional, to avoid reprocessing)
image_cache = {}

def load_image_data(image_name):
    """Load image, labels, and predictions for a specific image"""
    if image_name in image_cache:
        return image_cache[image_name]
    
    image_path = os.path.join(image_dir, image_name)
    label_path = os.path.join(label_dir, image_name.replace('.bmp', '.txt'))
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        return None
    
    # Load labels (may return None if not found)
    actual_polys = load_labels(label_path)
    
    # Get predictions
    predicted_polys = get_predictions(image_path)
    
    # Cache the data
    image_cache[image_name] = {
        'image': image,
        'actual_polys': actual_polys,
        'predicted_polys': predicted_polys,
        'has_labels': actual_polys is not None
    }
    
    return image_cache[image_name]

# Initialize with first image or selected image
initial_image_path = choose_initial_image()
if initial_image_path and os.path.basename(initial_image_path) in image_names:
    initial_index = image_names.index(os.path.basename(initial_image_path))
else:
    initial_index = 0

current_index = initial_index
current_data = None

# Initialize the figure
fig, ax = plt.subplots(figsize=(12, 10))
warning_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, fontsize=12, 
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                      verticalalignment='top')

# Add "Replace All with AI" button
ax_button = plt.axes([0.81, 0.01, 0.18, 0.04])
replace_button = Button(ax_button, 'Replace All with AI')

def on_replace_all(event):
    """
    Handle Replace All with AI button click.
    
    Error Handling:
        - Checks if data is loaded
        - Checks if predictions are available
        - Handles backup creation failures
        - Catches and displays save failures
        - Attempts automatic restoration from backup on corruption
    
    Validates: Requirements 11.1, 11.2, 11.3, 11.5
    """
    global current_data
    
    if current_data is None:
        messagebox.showwarning("No Data", "No image data loaded.")
        return
    
    image_name = image_names[current_index]
    label_path = os.path.join(label_dir, image_name.replace('.bmp', '.txt'))
    
    # Check if we have predictions
    if not current_data['predicted_polys']:
        messagebox.showinfo("No Predictions", "No AI predictions available for this image.")
        return
    
    # Show confirmation dialog
    num_predictions = len(current_data['predicted_polys'])
    message = f"Replace all labels with {num_predictions} AI predictions for {image_name}?\n\nThis will create a backup of the original labels."
    
    if not messagebox.askyesno("Confirm Replacement", message):
        return
    
    try:
        # Create backup before replacement
        try:
            backup_created = backup_manager.create_backup(label_path)
            if backup_created:
                print(f"Backup created for {label_path}")
            else:
                print(f"Backup already exists for {label_path}")
        except OSError as e:
            messagebox.showerror(
                "Backup Error",
                f"Cannot create backup: {str(e)}\n\nReplacement cancelled for safety."
            )
            return
        
        # Convert predictions to the format expected by LabelManager
        # Predictions are (class_id, points), need to convert to (points, class_id)
        ai_polygons = [(points, cls) for cls, points in current_data['predicted_polys']]
        
        # Save the new labels
        try:
            label_manager.save_labels(label_path, ai_polygons)
        except OSError as e:
            # If save fails, try to restore from backup (Requirement 11.3)
            messagebox.showerror(
                "Save Error",
                f"Failed to save labels: {str(e)}\n\nAttempting to restore from backup..."
            )
            try:
                if backup_manager.restore_backup(label_path):
                    messagebox.showinfo("Restored", "Successfully restored from backup.")
                else:
                    messagebox.showwarning("Restore Failed", "Could not restore from backup.")
            except Exception as restore_error:
                messagebox.showerror("Critical Error", f"Restore failed: {str(restore_error)}")
            return
        
        # Clear cache for this image to force reload
        if image_name in image_cache:
            del image_cache[image_name]
        
        # Refresh display
        update_display()
        
        messagebox.showinfo("Success", f"Successfully replaced labels with {num_predictions} AI predictions.")
        
    except Exception as e:
        # Catch any unexpected errors (Requirement 11.5)
        error_msg = f"An unexpected error occurred: {str(e)}"
        print(f"ERROR: {error_msg}")
        messagebox.showerror("Error", error_msg)

replace_button.on_clicked(on_replace_all)

def update_display():
    global current_data
    image_name = image_names[current_index]
    current_data = load_image_data(image_name)
    
    if current_data is None:
        ax.clear()
        ax.text(0.5, 0.5, f"Failed to load image: {image_name}", ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'Error loading {image_name}')
        fig.canvas.draw()
        return
    
    ax.clear()
    image = current_data['image'].copy()
    
    # Plot actual polygons (green) if available
    if current_data['has_labels']:
        plot_polygons(image, current_data['actual_polys'], (0, 255, 0), 'Actual')
    else:
        # Show warning if no labels
        warning_text.set_text(f"⚠️ No label file found for {image_name}")
    
    # Plot predicted polygons (red)
    if current_data['predicted_polys']:
        plot_polygons(image, current_data['predicted_polys'], (255, 0, 0), 'Pred')
    else:
        warning_text.set_text(warning_text.get_text() + f"\nℹ️ No predictions found")
    
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    title = f'Image {current_index + 1}/{len(image_names)}: {image_name}'
    if not current_data['has_labels']:
        title += " [NO LABELS]"
    ax.set_title(title)
    fig.canvas.draw()

def on_key(event):
    global current_index, current_data
    if event.key == 'right' and current_index < len(image_names) - 1:
        current_index += 1
        update_display()
    elif event.key == 'left' and current_index > 0:
        current_index -= 1
        update_display()

# Connect events and show first image
fig.canvas.mpl_connect('key_press_event', on_key)
update_display()
plt.tight_layout()
plt.show()