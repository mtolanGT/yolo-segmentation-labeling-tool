"""
Property-based and unit tests for error handling across both tools.

Tests cover:
- Error state preservation during failures
- Model loading failure handling
- Backup creation failure handling
- File corruption recovery
"""

import os
import tempfile
import shutil
from hypothesis import given, strategies as st, settings
from data_managers import BackupManager, LabelManager, UndoManager
from prediction_manager import PredictionManager


# ============================================================================
# Property-Based Test for Error State Preservation
# ============================================================================

# Strategy for generating valid polygons
polygon_strategy = st.lists(
    st.tuples(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    ),
    min_size=3,
    max_size=20
)

polygon_list_strategy = st.lists(
    st.tuples(polygon_strategy, st.integers(min_value=0, max_value=22)),
    min_size=1,
    max_size=10
)


@settings(max_examples=100)
@given(
    original_polygons=polygon_list_strategy,
    filename=st.text(min_size=1, max_size=50, alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=48, max_codepoint=122
    ))
)
def test_error_state_preservation(original_polygons, filename):
    """
    Property 16: Error State Preservation
    
    Feature: ai-label-replacement, Property 16: For any unexpected error during 
    polygon replacement, the polygon state must remain unchanged from before the 
    operation was attempted.
    
    Validates: Requirements 11.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup
        labels_dir = os.path.join(tmpdir, "labels", "train")
        os.makedirs(labels_dir, exist_ok=True)
        
        label_path = os.path.join(labels_dir, f"{filename}.txt")
        
        # Save original polygons
        label_manager = LabelManager()
        label_manager.save_labels(label_path, original_polygons)
        
        # Load to verify
        loaded_polygons = label_manager.load_labels(label_path)
        assert len(loaded_polygons) == len(original_polygons), "Initial load should match"
        
        # Simulate an error during replacement by making the directory read-only
        # (This will cause save_labels to fail)
        try:
            # Make directory read-only on Unix-like systems
            if os.name != 'nt':  # Not Windows
                os.chmod(labels_dir, 0o444)
            else:
                # On Windows, we'll simulate by trying to write to a non-existent directory
                bad_label_path = os.path.join(tmpdir, "nonexistent", "labels", f"{filename}.txt")
                try:
                    label_manager.save_labels(bad_label_path, [])
                except Exception:
                    pass  # Expected to fail
                
                # Verify original file is unchanged
                reloaded_polygons = label_manager.load_labels(label_path)
                assert len(reloaded_polygons) == len(original_polygons), \
                    "Polygons should be unchanged after error"
                return
            
            # Try to save modified polygons (should fail due to permissions)
            modified_polygons = []
            try:
                label_manager.save_labels(label_path, modified_polygons)
            except (OSError, PermissionError):
                pass  # Expected to fail
            
            # Restore permissions to read the file
            os.chmod(labels_dir, 0o755)
            
            # Verify original polygons are still intact
            reloaded_polygons = label_manager.load_labels(label_path)
            assert len(reloaded_polygons) == len(original_polygons), \
                "Polygons should be unchanged after error"
            
            # Verify content matches
            for i, (orig, reloaded) in enumerate(zip(original_polygons, reloaded_polygons)):
                orig_points, orig_class = orig
                reloaded_points, reloaded_class = reloaded
                assert orig_class == reloaded_class, f"Class {i} should match"
                assert len(orig_points) == len(reloaded_points), f"Point count {i} should match"
        
        finally:
            # Ensure permissions are restored for cleanup
            if os.name != 'nt':
                try:
                    os.chmod(labels_dir, 0o755)
                except:
                    pass


# ============================================================================
# Unit Tests for Error Handling
# ============================================================================

def test_model_loading_failure_handling():
    """
    Test model loading failure handling.
    
    Validates: Requirements 11.1
    """
    # Test with non-existent model path
    pm = PredictionManager(model_path="definitely_nonexistent_model.pt")
    
    # Model should not be loaded
    assert pm.model is None
    
    # Attempting to load should fail gracefully
    result = pm._load_model()
    assert result is False, "Model loading should fail gracefully"
    assert pm.model is None, "Model should remain None after failed load"
    
    # Getting predictions should return empty list, not crash
    predictions = pm.get_predictions("test_image.jpg")
    assert predictions == [], "Should return empty list on model loading failure"


def test_backup_creation_failure_handling():
    """
    Test backup creation failure handling.
    
    Validates: Requirements 11.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a label file
        labels_dir = os.path.join(tmpdir, "labels", "train")
        os.makedirs(labels_dir, exist_ok=True)
        
        label_path = os.path.join(labels_dir, "test.txt")
        with open(label_path, 'w') as f:
            f.write("14 0.5 0.3 0.6 0.3 0.6 0.4 0.5 0.4\n")
        
        # Create backup manager with a path that will fail
        # (e.g., trying to create backup in a read-only location)
        if os.name != 'nt':  # Unix-like systems
            # Create a read-only backup root
            backup_root = os.path.join(tmpdir, "readonly_backup")
            os.makedirs(backup_root, exist_ok=True)
            os.chmod(backup_root, 0o444)  # Read-only
            
            backup_manager = BackupManager(backup_root)
            
            # Attempting to create backup should raise OSError
            try:
                backup_manager.create_backup(label_path)
                assert False, "Should have raised OSError"
            except OSError as e:
                # Expected - backup creation should fail with clear error
                assert "Failed to create backup" in str(e)
            finally:
                # Restore permissions for cleanup
                os.chmod(backup_root, 0o755)
        else:
            # On Windows, test with invalid path characters
            backup_root = os.path.join(tmpdir, "backup<>invalid")
            backup_manager = BackupManager(backup_root)
            
            # This should handle the error gracefully
            try:
                backup_manager.create_backup(label_path)
            except OSError:
                pass  # Expected on Windows


def test_file_corruption_recovery():
    """
    Test file corruption recovery using backup restoration.
    
    Validates: Requirements 11.3
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup
        labels_dir = os.path.join(tmpdir, "labels", "train")
        os.makedirs(labels_dir, exist_ok=True)
        
        label_path = os.path.join(labels_dir, "test.txt")
        
        # Create original valid label file
        original_content = "14 0.5 0.3 0.6 0.3 0.6 0.4 0.5 0.4\n"
        with open(label_path, 'w') as f:
            f.write(original_content)
        
        # Create backup
        backup_root = os.path.join(tmpdir, "labels_backup")
        backup_manager = BackupManager(backup_root)
        backup_created = backup_manager.create_backup(label_path)
        assert backup_created, "Backup should be created"
        
        # Simulate file corruption
        with open(label_path, 'w') as f:
            f.write("corrupted invalid data @#$%\n")
        
        # Verify file is corrupted
        label_manager = LabelManager()
        corrupted_polygons = label_manager.load_labels(label_path)
        assert len(corrupted_polygons) == 0, "Corrupted file should load no polygons"
        
        # Restore from backup
        restored = backup_manager.restore_backup(label_path)
        assert restored, "Restore should succeed"
        
        # Verify restoration
        with open(label_path, 'r') as f:
            restored_content = f.read()
        assert restored_content == original_content, "Content should be restored"
        
        # Verify polygons can be loaded again
        restored_polygons = label_manager.load_labels(label_path)
        assert len(restored_polygons) == 1, "Should load 1 polygon after restoration"


def test_prediction_generation_failure_handling():
    """
    Test that prediction generation failures are handled gracefully.
    
    Validates: Requirements 11.1
    """
    # Create prediction manager with no model
    pm = PredictionManager(model_path=None)
    
    # Attempting to get predictions should not crash
    predictions = pm.get_predictions("nonexistent_image.jpg")
    assert predictions == [], "Should return empty list on prediction failure"
    
    # Cache should remain empty
    assert len(pm.prediction_cache) == 0, "Cache should be empty after failure"


def test_invalid_label_file_handling():
    """
    Test handling of various invalid label file formats.
    
    Validates: Requirements 11.4
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        label_path = os.path.join(tmpdir, "invalid.txt")
        label_manager = LabelManager()
        
        # Test 1: File with invalid class IDs
        with open(label_path, 'w') as f:
            f.write("not_a_number 0.5 0.3 0.6 0.3 0.6 0.4\n")
        
        polygons = label_manager.load_labels(label_path)
        assert len(polygons) == 0, "Invalid class ID should be skipped"
        
        # Test 2: File with invalid coordinates
        with open(label_path, 'w') as f:
            f.write("14 invalid 0.3 0.6 0.3 0.6 0.4\n")
        
        polygons = label_manager.load_labels(label_path)
        assert len(polygons) == 0, "Invalid coordinates should be skipped"
        
        # Test 3: File with too few coordinates
        with open(label_path, 'w') as f:
            f.write("14 0.5 0.3\n")  # Only 1 point
        
        polygons = label_manager.load_labels(label_path)
        assert len(polygons) == 0, "Too few coordinates should be skipped"
        
        # Test 4: Mixed valid and invalid lines
        with open(label_path, 'w') as f:
            f.write("14 0.5 0.3\n")  # Invalid - too few
            f.write("5 0.1 0.1 0.2 0.1 0.15 0.2\n")  # Valid
            f.write("invalid line\n")  # Invalid
        
        polygons = label_manager.load_labels(label_path)
        assert len(polygons) == 1, "Should load only valid polygon"
        assert polygons[0][1] == 5, "Should be class 5"


def test_backup_with_nonexistent_source_file():
    """
    Test backup creation when source file doesn't exist.
    
    Validates: Requirements 11.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        backup_root = os.path.join(tmpdir, "backup")
        backup_manager = BackupManager(backup_root)
        
        nonexistent_path = os.path.join(tmpdir, "nonexistent.txt")
        
        # Should return False, not crash
        result = backup_manager.create_backup(nonexistent_path)
        assert result is False, "Should return False for nonexistent file"


def test_restore_with_no_backup():
    """
    Test restoration when no backup exists.
    
    Validates: Requirements 11.3
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        backup_root = os.path.join(tmpdir, "backup")
        backup_manager = BackupManager(backup_root)
        
        label_path = os.path.join(tmpdir, "labels", "train", "test.txt")
        
        # Should return False, not crash
        result = backup_manager.restore_backup(label_path)
        assert result is False, "Should return False when no backup exists"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
