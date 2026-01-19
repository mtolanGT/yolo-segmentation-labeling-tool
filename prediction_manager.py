"""
AI Prediction Manager for YOLO segmentation model.

This module provides:
- PredictionManager: Coordinates AI prediction generation and caching
"""

import os
import glob
from typing import List, Tuple, Optional, Dict

# Try to import YOLO dependencies, but allow module to load without them
try:
    import numpy as np
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    YOLO = None
    np = None


class PredictionManager:
    """Manages AI prediction generation and caching for YOLO segmentation model."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize PredictionManager with path to best.pt model.
        
        Args:
            model_path: Path to YOLO model file. If None, will search for best.pt
        """
        self.model_path = model_path
        self.model = None
        self.prediction_cache: Dict[str, List[Tuple[int, List[Tuple[float, float]]]]] = {}
        self.confidence_cache: Dict[str, List[float]] = {}  # Store confidences separately
        self.confidence_threshold = 0.25
        
        # If no model path provided, try to find it
        if self.model_path is None:
            self.model_path = self.find_best_model()
    
    def find_best_model(self, base_dir: str = ".") -> Optional[str]:
        """
        Search for most recent best.pt in training directories.
        
        Args:
            base_dir: Base directory to search from (default: current directory)
            
        Returns:
            Path to model file or None if not found
        """
        # Search patterns for model files
        search_patterns = [
            os.path.join(base_dir, "yolo_seg", "*", "weights", "best.pt"),
            os.path.join(base_dir, "models", "*", "weights", "best.pt"),
            os.path.join(base_dir, "**", "best.pt")
        ]
        
        model_files = []
        for pattern in search_patterns:
            found = glob.glob(pattern, recursive=True)
            model_files.extend(found)
        
        if not model_files:
            return None
        
        # Return most recently modified file
        model_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return model_files[0]
    
    def _load_model(self) -> bool:
        """
        Lazy-load YOLO model on first prediction request.
        
        Returns:
            True if model loaded successfully, False otherwise
        
        Error Handling:
            - Logs error if YOLO dependencies unavailable
            - Logs error if model path is None or doesn't exist
            - Catches and logs any exceptions during model loading
            - Returns False on any error, allowing system to continue
        
        Validates: Requirements 11.1
        """
        if self.model is not None:
            return True
        
        if not YOLO_AVAILABLE:
            error_msg = "YOLO dependencies not available. Cannot load model. Please install ultralytics package."
            print(f"ERROR: {error_msg}")
            return False
        
        if self.model_path is None:
            error_msg = "No model path specified. AI predictions will not be available."
            print(f"ERROR: {error_msg}")
            return False
        
        if not os.path.exists(self.model_path):
            error_msg = f"Model file not found at {self.model_path}. Please ensure training has completed and best.pt exists."
            print(f"ERROR: {error_msg}")
            return False
        
        try:
            self.model = YOLO(self.model_path)
            print(f"Successfully loaded YOLO model from {self.model_path}")
            return True
        except Exception as e:
            error_msg = f"Failed to load YOLO model from {self.model_path}: {str(e)}"
            print(f"ERROR: {error_msg}")
            return False
    
    def get_predictions(self, image_path: str) -> List[Tuple[int, List[Tuple[float, float]]]]:
        """
        Get AI predictions for an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            List of (class_id, normalized_polygon_points) tuples
            where normalized_polygon_points is a list of (x, y) tuples in [0, 1] range
            Returns empty list on any error
        
        Error Handling:
            - Returns cached predictions if available
            - Returns empty list if model fails to load
            - Catches and logs exceptions during inference
            - Filters out invalid coordinates (outside [0,1] range)
            - Returns empty list on any error, allowing system to continue
        
        Validates: Requirements 11.1, 11.4
        """
        # Check cache first
        if image_path in self.prediction_cache:
            return self.prediction_cache[image_path]
        
        # Load model if not already loaded
        if not self._load_model():
            print(f"WARNING: Cannot get predictions for {image_path} - model not loaded")
            return []
        
        # Verify image file exists
        if not os.path.exists(image_path):
            print(f"ERROR: Image file not found: {image_path}")
            return []
        
        try:
            # Run inference
            results = self.model([image_path])
            predictions = []
            confidences = []
            invalid_coord_count = 0
            
            for result in results:
                if result.masks is not None and result.masks.xy:
                    masks_xy = result.masks.xy  # list of np arrays (N,2), absolute pixels
                    pred_confidences = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy()
                    
                    # Get image dimensions for normalization
                    img_height, img_width = result.orig_shape
                    
                    # Filter by confidence threshold and normalize coordinates
                    for i, (mask, conf, cls) in enumerate(zip(masks_xy, pred_confidences, classes)):
                        if conf > self.confidence_threshold:
                            # Normalize coordinates to [0, 1] range
                            normalized_points = []
                            valid_polygon = True
                            
                            for x, y in mask:
                                norm_x = float(x) / img_width
                                norm_y = float(y) / img_height
                                
                                # Filter out invalid coordinates (Requirement 11.4)
                                if not (0 <= norm_x <= 1 and 0 <= norm_y <= 1):
                                    valid_polygon = False
                                    invalid_coord_count += 1
                                    break
                                
                                normalized_points.append((norm_x, norm_y))
                            
                            # Only add if polygon is valid and has at least 3 points
                            if valid_polygon and len(normalized_points) >= 3:
                                predictions.append((int(cls), normalized_points))
                                confidences.append(float(conf))
            
            # Log warning if invalid coordinates were found
            if invalid_coord_count > 0:
                print(f"WARNING: Skipped {invalid_coord_count} predictions with invalid coordinates for {os.path.basename(image_path)}")
            
            # Cache the predictions and confidences
            self.prediction_cache[image_path] = predictions
            self.confidence_cache[image_path] = confidences
            
            if len(predictions) == 0:
                print(f"INFO: No valid predictions found for {os.path.basename(image_path)}")
            
            return predictions
            
        except Exception as e:
            error_msg = f"Error generating predictions for {os.path.basename(image_path)}: {str(e)}"
            print(f"ERROR: {error_msg}")
            # Return empty list to allow system to continue
            return []
    
    def get_prediction_confidences(self, image_path: str) -> List[float]:
        """
        Get confidence scores for predictions of an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            List of confidence scores corresponding to predictions
        """
        # Ensure predictions are loaded
        if image_path not in self.prediction_cache:
            self.get_predictions(image_path)
        
        return self.confidence_cache.get(image_path, [])
    
    def clear_cache(self):
        """Clear prediction cache."""
        self.prediction_cache.clear()
        self.confidence_cache.clear()
