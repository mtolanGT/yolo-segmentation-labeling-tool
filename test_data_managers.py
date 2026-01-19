"""
Tests for data management components.

This module contains:
- Property-based tests for BackupManager and UndoManager
- Unit tests for LabelManager
"""

import os
import tempfile
import shutil
import time
from hypothesis import given, strategies as st, settings
from data_managers import BackupManager, LabelManager, UndoManager


# ============================================================================
# Property-Based Tests for BackupManager
# ============================================================================

@settings(max_examples=100)
@given(
    content=st.text(min_size=1, max_size=1000),
    filename=st.text(min_size=1, max_size=50, alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=48, max_codepoint=122
    ))
)
def test_backup_creation_before_modification(content, filename):
    """
    Property 1: Backup Creation Before Modification
    
    Feature: ai-label-replacement, Property 1: For any label file that is about 
    to be modified by polygon replacement, a backup file with timestamp must be 
    created in the backup directory before any changes are written.
    
    Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup
        labels_dir = os.path.join(tmpdir, "labels", "train")
        os.makedirs(labels_dir, exist_ok=True)
        
        label_path = os.path.join(labels_dir, f"{filename}.txt")
        with open(label_path, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        
        backup_root = os.path.join(tmpdir, "labels_backup")
        backup_manager = BackupManager(backup_root)
        
        # Test: Create backup before modification
        backup_created = backup_manager.create_backup(label_path)
        
        # Verify backup was created
        assert backup_created, "Backup should be created"
        
        backup_path = backup_manager.get_backup_path(label_path)
        assert backup_path is not None, "Backup path should exist"
        assert os.path.exists(backup_path), "Backup file should exist"
        
        # Verify backup directory structure mirrors original
        assert "train" in backup_path, "Backup should mirror train/val structure"
        
        # Verify backup content matches original
        with open(backup_path, 'r', encoding='utf-8', newline='') as f:
            backup_content = f.read()
        assert backup_content == content, "Backup content should match original"


@settings(max_examples=100)
@given(
    content=st.text(min_size=1, max_size=1000),
    filename=st.text(min_size=1, max_size=50, alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=48, max_codepoint=122
    ))
)
def test_backup_non_overwrite(content, filename):
    """
    Property 7: Backup Non-Overwrite
    
    Feature: ai-label-replacement, Property 7: For any label file that already 
    has a backup file, subsequent replacement operations must not overwrite the 
    existing backup file.
    
    Validates: Requirements 5.4
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup
        labels_dir = os.path.join(tmpdir, "labels", "train")
        os.makedirs(labels_dir, exist_ok=True)
        
        label_path = os.path.join(labels_dir, f"{filename}.txt")
        with open(label_path, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        
        backup_root = os.path.join(tmpdir, "labels_backup")
        backup_manager = BackupManager(backup_root)
        
        # Create first backup
        first_backup = backup_manager.create_backup(label_path)
        assert first_backup, "First backup should be created"
        
        first_backup_path = backup_manager.get_backup_path(label_path)
        first_backup_mtime = os.path.getmtime(first_backup_path)
        
        # Wait a moment to ensure different timestamp if file were recreated
        time.sleep(0.01)
        
        # Modify original file
        with open(label_path, 'w', encoding='utf-8', newline='') as f:
            f.write(content + "\nmodified")
        
        # Attempt second backup
        second_backup = backup_manager.create_backup(label_path)
        assert not second_backup, "Second backup should not be created"
        
        # Verify original backup unchanged
        second_backup_path = backup_manager.get_backup_path(label_path)
        assert first_backup_path == second_backup_path, "Backup path should be same"
        
        second_backup_mtime = os.path.getmtime(second_backup_path)
        assert first_backup_mtime == second_backup_mtime, "Backup file should not be modified"
        
        # Verify backup still has original content
        with open(second_backup_path, 'r', encoding='utf-8', newline='') as f:
            backup_content = f.read()
        assert backup_content == content, "Backup should still have original content"


@settings(max_examples=100)
@given(
    original_content=st.text(min_size=1, max_size=1000),
    modified_content=st.text(min_size=1, max_size=1000),
    filename=st.text(min_size=1, max_size=50, alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=48, max_codepoint=122
    ))
)
def test_backup_restoration_round_trip(original_content, modified_content, filename):
    """
    Property 8: Backup Restoration Round-Trip
    
    Feature: ai-label-replacement, Property 8: For any label file that has been 
    backed up and then modified, restoring from backup must produce a file 
    identical to the original pre-modification state.
    
    Validates: Requirements 5.5
    """
    # Skip if contents are identical (no point in testing)
    if original_content == modified_content:
        return
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup
        labels_dir = os.path.join(tmpdir, "labels", "val")
        os.makedirs(labels_dir, exist_ok=True)
        
        label_path = os.path.join(labels_dir, f"{filename}.txt")
        with open(label_path, 'w', encoding='utf-8', newline='') as f:
            f.write(original_content)
        
        backup_root = os.path.join(tmpdir, "labels_backup")
        backup_manager = BackupManager(backup_root)
        
        # Create backup
        backup_manager.create_backup(label_path)
        
        # Modify file
        with open(label_path, 'w', encoding='utf-8', newline='') as f:
            f.write(modified_content)
        
        # Verify file was modified
        with open(label_path, 'r', encoding='utf-8', newline='') as f:
            assert f.read() == modified_content, "File should be modified"
        
        # Restore from backup
        restored = backup_manager.restore_backup(label_path)
        assert restored, "Restore should succeed"
        
        # Verify restoration matches original
        with open(label_path, 'r', encoding='utf-8', newline='') as f:
            restored_content = f.read()
        assert restored_content == original_content, "Restored content should match original"


# ============================================================================
# Property-Based Tests for UndoManager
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
    min_size=0,
    max_size=10
)


@settings(max_examples=100)
@given(
    image_path=st.text(min_size=1, max_size=100),
    polygons=polygon_list_strategy
)
def test_undo_stack_push_on_modification(image_path, polygons):
    """
    Property 9: Undo Stack Push on Modification
    
    Feature: ai-label-replacement, Property 9: For any polygon replacement 
    operation, the system must push the current polygon state to the undo stack 
    before applying the modification.
    
    Validates: Requirements 6.1
    """
    undo_manager = UndoManager()
    
    # Initially, undo should not be available
    assert not undo_manager.can_undo(image_path), "Undo should not be available initially"
    
    # Push state
    undo_manager.push_state(image_path, polygons)
    
    # After push, undo should be available
    assert undo_manager.can_undo(image_path), "Undo should be available after push"


@settings(max_examples=100)
@given(
    image_path=st.text(min_size=1, max_size=100),
    states=st.lists(polygon_list_strategy, min_size=1, max_size=10)
)
def test_undo_restoration_accuracy(image_path, states):
    """
    Property 10: Undo Restoration Accuracy
    
    Feature: ai-label-replacement, Property 10: For any sequence of N polygon 
    modifications followed by N undo operations, the final state must match the 
    initial state before any modifications.
    
    Validates: Requirements 6.2
    """
    undo_manager = UndoManager()
    
    # Push all states
    for state in states:
        undo_manager.push_state(image_path, state)
    
    # Undo all states in reverse order
    restored_states = []
    while undo_manager.can_undo(image_path):
        restored = undo_manager.undo(image_path)
        if restored is not None:
            restored_states.append(restored)
    
    # Verify we got all states back in reverse order
    assert len(restored_states) == len(states), "Should restore all states"
    
    for i, restored in enumerate(restored_states):
        original_index = len(states) - 1 - i
        assert restored == states[original_index], f"State {i} should match original"


@settings(max_examples=100)
@given(
    image_path1=st.text(min_size=1, max_size=100),
    image_path2=st.text(min_size=1, max_size=100),
    polygons=polygon_list_strategy
)
def test_undo_stack_clearing_on_navigation(image_path1, image_path2, polygons):
    """
    Property 11: Undo Stack Clearing on Navigation
    
    Feature: ai-label-replacement, Property 11: For any image navigation 
    operation, the undo stack for the previous image must be cleared.
    
    Validates: Requirements 6.4
    """
    # Skip if paths are the same
    if image_path1 == image_path2:
        return
    
    undo_manager = UndoManager()
    
    # Push state for first image
    undo_manager.push_state(image_path1, polygons)
    assert undo_manager.can_undo(image_path1), "Undo should be available for image 1"
    
    # Clear history (simulating navigation away)
    undo_manager.clear_history(image_path1)
    
    # Verify undo is no longer available
    assert not undo_manager.can_undo(image_path1), "Undo should not be available after clear"


# ============================================================================
# Unit Tests for LabelManager
# ============================================================================

def test_label_manager_load_valid_file():
    """
    Test label file parsing with valid format.
    
    Validates: Requirements 1.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        label_path = os.path.join(tmpdir, "test.txt")
        
        # Create valid label file
        with open(label_path, 'w') as f:
            f.write("14 0.5 0.3 0.6 0.3 0.6 0.4 0.5 0.4\n")
            f.write("5 0.1 0.1 0.2 0.1 0.15 0.2\n")
        
        label_manager = LabelManager()
        polygons = label_manager.load_labels(label_path)
        
        assert len(polygons) == 2, "Should load 2 polygons"
        
        # Check first polygon
        points1, class1 = polygons[0]
        assert class1 == 14, "First polygon should be class 14"
        assert len(points1) == 4, "First polygon should have 4 points"
        assert points1[0] == (0.5, 0.3), "First point should match"
        
        # Check second polygon
        points2, class2 = polygons[1]
        assert class2 == 5, "Second polygon should be class 5"
        assert len(points2) == 3, "Second polygon should have 3 points"


def test_label_manager_load_invalid_format():
    """
    Test label file parsing with invalid formats.
    
    Validates: Requirements 1.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        label_path = os.path.join(tmpdir, "test.txt")
        
        # Create file with invalid lines
        with open(label_path, 'w') as f:
            f.write("14 0.5 0.3\n")  # Too few coordinates
            f.write("invalid line\n")  # Invalid format
            f.write("5 0.1 0.1 0.2 0.1 0.15 0.2\n")  # Valid line
            f.write("\n")  # Empty line
        
        label_manager = LabelManager()
        polygons = label_manager.load_labels(label_path)
        
        # Should only load the valid polygon
        assert len(polygons) == 1, "Should load only 1 valid polygon"
        assert polygons[0][1] == 5, "Should be class 5"


def test_label_manager_save_preserves_format():
    """
    Test label file writing preserves YOLO format.
    
    Validates: Requirements 1.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        label_path = os.path.join(tmpdir, "test.txt")
        
        # Create polygons
        polygons = [
            ([(0.5, 0.3), (0.6, 0.3), (0.6, 0.4), (0.5, 0.4)], 14),
            ([(0.1, 0.1), (0.2, 0.1), (0.15, 0.2)], 5)
        ]
        
        label_manager = LabelManager()
        label_manager.save_labels(label_path, polygons)
        
        # Read back and verify format
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        assert len(lines) == 2, "Should have 2 lines"
        
        # Check first line format
        parts1 = lines[0].strip().split()
        assert parts1[0] == "14", "First line should start with class 14"
        assert len(parts1) == 9, "First line should have class + 8 coordinates"
        
        # Check second line format
        parts2 = lines[1].strip().split()
        assert parts2[0] == "5", "Second line should start with class 5"
        assert len(parts2) == 7, "Second line should have class + 6 coordinates"


def test_label_manager_empty_file():
    """
    Test handling of empty label files.
    
    Validates: Requirements 1.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        label_path = os.path.join(tmpdir, "empty.txt")
        
        # Create empty file
        with open(label_path, 'w') as f:
            pass
        
        label_manager = LabelManager()
        polygons = label_manager.load_labels(label_path)
        
        assert len(polygons) == 0, "Empty file should return empty list"


def test_label_manager_missing_file():
    """
    Test handling of missing label files.
    
    Validates: Requirements 1.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        label_path = os.path.join(tmpdir, "nonexistent.txt")
        
        label_manager = LabelManager()
        polygons = label_manager.load_labels(label_path)
        
        assert len(polygons) == 0, "Missing file should return empty list"


def test_label_manager_replace_polygon():
    """
    Test replacing a single polygon.
    
    Validates: Requirements 1.5
    """
    polygons = [
        ([(0.5, 0.3), (0.6, 0.3), (0.6, 0.4)], 14),
        ([(0.1, 0.1), (0.2, 0.1), (0.15, 0.2)], 5)
    ]
    
    new_polygon = ([(0.7, 0.7), (0.8, 0.7), (0.75, 0.8)], 10)
    
    label_manager = LabelManager()
    updated = label_manager.replace_polygon(polygons, 1, new_polygon)
    
    assert len(updated) == 2, "Should still have 2 polygons"
    assert updated[1] == new_polygon, "Second polygon should be replaced"
    assert updated[0] == polygons[0], "First polygon should be unchanged"


def test_label_manager_replace_all():
    """
    Test replacing all polygons.
    
    Validates: Requirements 1.5
    """
    original_polygons = [
        ([(0.5, 0.3), (0.6, 0.3), (0.6, 0.4)], 14),
        ([(0.1, 0.1), (0.2, 0.1), (0.15, 0.2)], 5)
    ]
    
    ai_predictions = [
        ([(0.7, 0.7), (0.8, 0.7), (0.75, 0.8)], 10),
        ([(0.2, 0.2), (0.3, 0.2), (0.25, 0.3)], 8),
        ([(0.4, 0.4), (0.5, 0.4), (0.45, 0.5)], 12)
    ]
    
    label_manager = LabelManager()
    updated = label_manager.replace_all_polygons(ai_predictions)
    
    assert len(updated) == 3, "Should have 3 polygons from AI"
    assert updated == ai_predictions, "Should match AI predictions exactly"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
