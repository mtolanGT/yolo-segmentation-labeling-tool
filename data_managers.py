"""
Core data management components for AI label replacement feature.

This module provides:
- BackupManager: Handles label file backup operations
- LabelManager: Manages label file I/O and polygon data
- UndoManager: Maintains undo/redo history for current session
"""

import os
import shutil
from datetime import datetime
from typing import List, Tuple, Optional, Dict
import copy


class BackupManager:
    """Manages backup operations for label files."""
    
    def __init__(self, backup_root: str = "labels_backup"):
        """
        Initialize BackupManager with root backup directory.
        
        Args:
            backup_root: Root directory for backups (default: "labels_backup")
        """
        self.backup_root = backup_root
    
    def create_backup(self, label_path: str) -> bool:
        """
        Create timestamped backup of label file.
        Only creates backup if one doesn't already exist for this file.
        
        Args:
            label_path: Path to the label file to backup
            
        Returns:
            True if backup was created, False if backup already exists
            
        Raises:
            OSError: If backup directory cannot be created
        """
        if not os.path.exists(label_path):
            return False
        
        # Check if backup already exists
        existing_backup = self.get_backup_path(label_path)
        if existing_backup:
            return False
        
        # Create backup directory structure
        backup_path = self._get_new_backup_path(label_path)
        backup_dir = os.path.dirname(backup_path)
        
        try:
            os.makedirs(backup_dir, exist_ok=True)
            shutil.copy2(label_path, backup_path)
            return True
        except OSError as e:
            raise OSError(f"Failed to create backup: {e}")
    
    def restore_backup(self, label_path: str) -> bool:
        """
        Restore most recent backup for label file.
        
        Args:
            label_path: Path to the label file to restore
            
        Returns:
            True if restored, False if no backup exists
        """
        backup_path = self.get_backup_path(label_path)
        if not backup_path or not os.path.exists(backup_path):
            return False
        
        try:
            shutil.copy2(backup_path, label_path)
            return True
        except OSError:
            return False
    
    def get_backup_path(self, label_path: str) -> Optional[str]:
        """
        Get path to most recent backup for label file.
        
        Args:
            label_path: Path to the original label file
            
        Returns:
            Path to backup file or None if no backup exists
        """
        backup_dir = self._get_backup_dir(label_path)
        if not os.path.exists(backup_dir):
            return None
        
        base_name = os.path.basename(label_path)
        name_without_ext = os.path.splitext(base_name)[0]
        
        # Find all backups for this file
        backups = []
        for filename in os.listdir(backup_dir):
            if filename.startswith(f"{name_without_ext}.backup."):
                backups.append(os.path.join(backup_dir, filename))
        
        if not backups:
            return None
        
        # Return most recent (sorted by filename which includes timestamp)
        return sorted(backups)[-1]
    
    def _get_backup_dir(self, label_path: str) -> str:
        """Get backup directory path mirroring original structure."""
        # Extract relative path from labels directory
        if "train" in label_path.lower():
            split_name = "train"
        elif "val" in label_path.lower():
            split_name = "val"
        else:
            split_name = "train"
        
        return os.path.join(self.backup_root, split_name)
    
    def _get_new_backup_path(self, label_path: str) -> str:
        """Generate new backup path with timestamp."""
        backup_dir = self._get_backup_dir(label_path)
        base_name = os.path.basename(label_path)
        name_without_ext = os.path.splitext(base_name)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"{name_without_ext}.backup.{timestamp}.txt"
        return os.path.join(backup_dir, backup_filename)


class LabelManager:
    """Manages label file I/O and polygon data structures."""
    
    def load_labels(self, label_path: str) -> List[Tuple[List[Tuple[float, float]], int]]:
        """
        Load polygons from label file.
        
        Args:
            label_path: Path to the label file
            
        Returns:
            List of (points, class_id) tuples where points is a list of (x, y) tuples
            Returns empty list if file doesn't exist or on error
        
        Error Handling:
            - Returns empty list if file doesn't exist
            - Skips invalid lines (malformed data, insufficient points)
            - Catches and handles OSError during file reading
            - Logs warnings for skipped lines
        
        Validates: Requirements 11.4
        """
        polygons = []
        
        if not os.path.exists(label_path):
            return polygons
        
        try:
            with open(label_path, 'r') as f:
                line_num = 0
                for line in f:
                    line_num += 1
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) < 7:  # class_id + at least 3 points (6 coords)
                        print(f"WARNING: Skipping line {line_num} in {os.path.basename(label_path)}: insufficient coordinates")
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        coords = [float(x) for x in parts[1:]]
                        
                        # Parse coordinate pairs
                        points = []
                        for i in range(0, len(coords), 2):
                            if i + 1 < len(coords):
                                points.append((coords[i], coords[i + 1]))
                        
                        if len(points) >= 3:
                            polygons.append((points, class_id))
                        else:
                            print(f"WARNING: Skipping line {line_num} in {os.path.basename(label_path)}: less than 3 points")
                    except (ValueError, IndexError) as e:
                        print(f"WARNING: Skipping line {line_num} in {os.path.basename(label_path)}: invalid format ({str(e)})")
                        continue
        except OSError as e:
            print(f"ERROR: Failed to read label file {label_path}: {str(e)}")
            return []
        
        return polygons
    
    def save_labels(self, label_path: str, polygons: List[Tuple[List[Tuple[float, float]], int]]):
        """
        Save polygons to label file in YOLO format.
        
        Args:
            label_path: Path to the label file
            polygons: List of (points, class_id) tuples
        
        Error Handling:
            - Creates directory if it doesn't exist
            - Raises OSError if directory creation fails
            - Raises OSError if file write fails
        
        Validates: Requirements 11.2
        """
        try:
            os.makedirs(os.path.dirname(label_path), exist_ok=True)
        except OSError as e:
            error_msg = f"Failed to create directory for {label_path}: {str(e)}"
            print(f"ERROR: {error_msg}")
            raise OSError(error_msg)
        
        try:
            with open(label_path, 'w') as f:
                for points, class_id in polygons:
                    # Flatten points to alternating x, y coordinates
                    flat_coords = []
                    for x, y in points:
                        flat_coords.append(f"{x:.6f}")
                        flat_coords.append(f"{y:.6f}")
                    
                    f.write(f"{class_id} {' '.join(flat_coords)}\n")
        except OSError as e:
            error_msg = f"Failed to write label file {label_path}: {str(e)}"
            print(f"ERROR: {error_msg}")
            raise OSError(error_msg)
    
    def replace_polygon(self, polygons: List, index: int, new_polygon: Tuple) -> List:
        """
        Replace polygon at index with new polygon.
        
        Args:
            polygons: List of (points, class_id) tuples
            index: Index of polygon to replace
            new_polygon: New (points, class_id) tuple
            
        Returns:
            Updated polygon list
        """
        if 0 <= index < len(polygons):
            polygons[index] = new_polygon
        return polygons
    
    def replace_all_polygons(self, ai_predictions: List) -> List:
        """
        Replace all polygons with AI predictions.
        
        Args:
            ai_predictions: List of (points, class_id) tuples from AI
            
        Returns:
            New polygon list containing only AI predictions
        """
        return list(ai_predictions)


class UndoManager:
    """Maintains undo/redo history for current session."""
    
    def __init__(self, max_stack_depth: int = 20):
        """
        Initialize UndoManager.
        
        Args:
            max_stack_depth: Maximum number of states to keep per image
        """
        self.max_stack_depth = max_stack_depth
        self.undo_stacks: Dict[str, List[List[Tuple[List[Tuple[float, float]], int]]]] = {}
    
    def push_state(self, image_path: str, polygons: List):
        """
        Save current polygon state to undo stack.
        
        Args:
            image_path: Path to the image (used as key)
            polygons: Current polygon list to save
        """
        if image_path not in self.undo_stacks:
            self.undo_stacks[image_path] = []
        
        # Deep copy to prevent reference issues
        state_copy = copy.deepcopy(polygons)
        self.undo_stacks[image_path].append(state_copy)
        
        # Limit stack depth
        if len(self.undo_stacks[image_path]) > self.max_stack_depth:
            self.undo_stacks[image_path].pop(0)
    
    def undo(self, image_path: str) -> Optional[List]:
        """
        Restore previous state for image.
        
        Args:
            image_path: Path to the image
            
        Returns:
            Previous polygon list or None if stack is empty
        """
        if image_path not in self.undo_stacks or not self.undo_stacks[image_path]:
            return None
        
        # Pop and return the last state
        return self.undo_stacks[image_path].pop()
    
    def can_undo(self, image_path: str) -> bool:
        """
        Check if undo is available for image.
        
        Args:
            image_path: Path to the image
            
        Returns:
            True if undo is available, False otherwise
        """
        return image_path in self.undo_stacks and len(self.undo_stacks[image_path]) > 0
    
    def clear_history(self, image_path: str):
        """
        Clear undo history for image.
        
        Args:
            image_path: Path to the image
        """
        if image_path in self.undo_stacks:
            self.undo_stacks[image_path] = []
