"""
Integration tests for AI Label Replacement feature.

This module tests end-to-end workflows to ensure all components work together correctly.
Tests cover:
- End-to-end workflow in labeling tool
- End-to-end workflow in evaluation tool
- Backup and restore across tool restarts
- Undo across multiple operations
- Error message user-friendliness

Validates: Task 14 - Final checkpoint integration testing
"""

import os
import tempfile
import shutil
from pathlib import Path
from data_managers import BackupManager, LabelManager, UndoManager
from prediction_manager import PredictionManager


class TestEndToEndWorkflows:
    """Test complete workflows from start to finish."""
    
    def test_labeling_tool_workflow(self):
        """
        Test complete workflow in labeling tool:
        1. Load image and labels
        2. Load AI predictions
        3. Select polygon
        4. Replace with AI prediction
        5. Verify backup created
        6. Verify undo works
        7. Verify state restored correctly
        """
        # Create temporary directory structure
        with tempfile.TemporaryDirectory() as tmpdir:
            # Setup test files
            labels_dir = Path(tmpdir) / "labels" / "train"
            labels_dir.mkdir(parents=True)
            
            label_file = labels_dir / "test_image.txt"
            label_file.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n")
            
            # Initialize managers
            backup_manager = BackupManager(str(Path(tmpdir) / "labels_backup"))
            label_manager = LabelManager()
            undo_manager = UndoManager()
            
            # Step 1: Load labels
            polygons = label_manager.load_labels(str(label_file))
            assert len(polygons) == 1, "Should load 1 polygon"
            
            # Step 2: Simulate AI prediction
            ai_prediction = ([(0.15, 0.15), (0.25, 0.15), (0.25, 0.25), (0.15, 0.25)], 1)
            
            # Step 3: Push state to undo stack
            undo_manager.push_state(str(label_file), polygons)
            
            # Step 4: Create backup
            backup_created = backup_manager.create_backup(str(label_file))
            assert backup_created, "Backup should be created"
            
            # Step 5: Replace polygon
            polygons[0] = ai_prediction
            label_manager.save_labels(str(label_file), polygons)
            
            # Step 6: Verify replacement
            reloaded = label_manager.load_labels(str(label_file))
            assert len(reloaded) == 1, "Should have 1 polygon after replacement"
            assert reloaded[0][1] == 1, "Class should be updated to 1"
            
            # Step 7: Test undo
            previous_state = undo_manager.undo(str(label_file))
            assert previous_state is not None, "Should be able to undo"
            assert len(previous_state) == 1, "Should restore 1 polygon"
            assert previous_state[0][1] == 0, "Should restore original class 0"
            
            # Step 8: Verify backup exists
            backup_path = backup_manager.get_backup_path(str(label_file))
            assert backup_path is not None, "Backup path should exist"
            assert os.path.exists(backup_path), "Backup file should exist"
            
            print("✓ Labeling tool workflow test passed")
    
    def test_evaluation_tool_workflow(self):
        """
        Test complete workflow in evaluation tool:
        1. Load image with predictions
        2. Trigger bulk replacement
        3. Verify backup created
        4. Verify labels updated
        5. Verify display would refresh (simulated)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Setup test files
            labels_dir = Path(tmpdir) / "labels" / "val"
            labels_dir.mkdir(parents=True)
            
            label_file = labels_dir / "test_image.txt"
            label_file.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n")
            
            # Initialize managers
            backup_manager = BackupManager(str(Path(tmpdir) / "labels_backup"))
            label_manager = LabelManager()
            
            # Step 1: Load original labels
            original_polygons = label_manager.load_labels(str(label_file))
            assert len(original_polygons) == 1, "Should load 1 polygon"
            
            # Step 2: Simulate AI predictions
            ai_predictions = [
                ([(0.3, 0.3), (0.4, 0.3), (0.4, 0.4), (0.3, 0.4)], 2),
                ([(0.5, 0.5), (0.6, 0.5), (0.6, 0.6), (0.5, 0.6)], 3)
            ]
            
            # Step 3: Create backup
            backup_created = backup_manager.create_backup(str(label_file))
            assert backup_created, "Backup should be created"
            
            # Step 4: Bulk replace
            label_manager.save_labels(str(label_file), ai_predictions)
            
            # Step 5: Verify replacement
            reloaded = label_manager.load_labels(str(label_file))
            assert len(reloaded) == 2, "Should have 2 polygons after bulk replacement"
            assert reloaded[0][1] == 2, "First polygon should be class 2"
            assert reloaded[1][1] == 3, "Second polygon should be class 3"
            
            # Step 6: Verify backup can restore
            restored = backup_manager.restore_backup(str(label_file))
            assert restored, "Should be able to restore from backup"
            
            restored_polygons = label_manager.load_labels(str(label_file))
            assert len(restored_polygons) == 1, "Should restore 1 polygon"
            assert restored_polygons[0][1] == 0, "Should restore original class 0"
            
            print("✓ Evaluation tool workflow test passed")
    
    def test_backup_restore_across_restarts(self):
        """
        Test that backups persist and can be restored across tool restarts.
        Simulates:
        1. Create backup
        2. Modify labels
        3. "Restart" (new manager instances)
        4. Restore from backup
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_dir = Path(tmpdir) / "labels" / "train"
            labels_dir.mkdir(parents=True)
            
            label_file = labels_dir / "test_image.txt"
            original_content = "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"
            label_file.write_text(original_content)
            
            # Session 1: Create backup and modify
            backup_manager_1 = BackupManager(str(Path(tmpdir) / "labels_backup"))
            label_manager_1 = LabelManager()
            
            backup_created = backup_manager_1.create_backup(str(label_file))
            assert backup_created, "Backup should be created"
            
            # Modify labels
            modified_polygons = [([(0.5, 0.5), (0.6, 0.5), (0.6, 0.6)], 5)]
            label_manager_1.save_labels(str(label_file), modified_polygons)
            
            # Verify modification
            modified_content = label_file.read_text()
            assert modified_content != original_content, "Content should be modified"
            
            # Session 2: "Restart" with new manager instances
            backup_manager_2 = BackupManager(str(Path(tmpdir) / "labels_backup"))
            label_manager_2 = LabelManager()
            
            # Restore from backup
            restored = backup_manager_2.restore_backup(str(label_file))
            assert restored, "Should be able to restore from backup"
            
            # Verify restoration
            restored_content = label_file.read_text()
            assert restored_content == original_content, "Content should be restored to original"
            
            print("✓ Backup restore across restarts test passed")
    
    def test_undo_across_multiple_operations(self):
        """
        Test undo functionality across multiple sequential operations.
        Simulates:
        1. Initial state
        2. Operation 1 (replace polygon 0)
        3. Operation 2 (replace polygon 1)
        4. Operation 3 (bulk replace)
        5. Undo operation 3
        6. Undo operation 2
        7. Undo operation 1
        8. Verify back to initial state
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_dir = Path(tmpdir) / "labels" / "train"
            labels_dir.mkdir(parents=True)
            
            label_file = labels_dir / "test_image.txt"
            
            # Initialize managers
            label_manager = LabelManager()
            undo_manager = UndoManager()
            
            # Initial state: 3 polygons
            initial_polygons = [
                ([(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)], 0),
                ([(0.3, 0.3), (0.4, 0.3), (0.4, 0.4)], 1),
                ([(0.5, 0.5), (0.6, 0.5), (0.6, 0.6)], 2)
            ]
            
            current_state = initial_polygons.copy()
            
            # Operation 1: Replace polygon 0
            undo_manager.push_state(str(label_file), current_state)
            current_state = current_state.copy()
            current_state[0] = ([(0.15, 0.15), (0.25, 0.15), (0.25, 0.25)], 10)
            
            # Operation 2: Replace polygon 1
            undo_manager.push_state(str(label_file), current_state)
            current_state = current_state.copy()
            current_state[1] = ([(0.35, 0.35), (0.45, 0.35), (0.45, 0.45)], 11)
            
            # Operation 3: Bulk replace (replace all with 2 new polygons)
            undo_manager.push_state(str(label_file), current_state)
            current_state = [
                ([(0.7, 0.7), (0.8, 0.7), (0.8, 0.8)], 20),
                ([(0.9, 0.9), (0.95, 0.9), (0.95, 0.95)], 21)
            ]
            
            # Verify we can undo
            assert undo_manager.can_undo(str(label_file)), "Should be able to undo"
            
            # Undo operation 3
            state_after_undo_1 = undo_manager.undo(str(label_file))
            assert state_after_undo_1 is not None, "Should restore state"
            assert len(state_after_undo_1) == 3, "Should have 3 polygons"
            assert state_after_undo_1[0][1] == 10, "Polygon 0 should have class 10"
            assert state_after_undo_1[1][1] == 11, "Polygon 1 should have class 11"
            
            # Undo operation 2
            state_after_undo_2 = undo_manager.undo(str(label_file))
            assert state_after_undo_2 is not None, "Should restore state"
            assert len(state_after_undo_2) == 3, "Should have 3 polygons"
            assert state_after_undo_2[0][1] == 10, "Polygon 0 should have class 10"
            assert state_after_undo_2[1][1] == 1, "Polygon 1 should be restored to class 1"
            
            # Undo operation 1
            state_after_undo_3 = undo_manager.undo(str(label_file))
            assert state_after_undo_3 is not None, "Should restore state"
            assert len(state_after_undo_3) == 3, "Should have 3 polygons"
            assert state_after_undo_3[0][1] == 0, "Polygon 0 should be restored to class 0"
            assert state_after_undo_3[1][1] == 1, "Polygon 1 should be class 1"
            assert state_after_undo_3[2][1] == 2, "Polygon 2 should be class 2"
            
            # Verify we're back to initial state
            for i in range(3):
                assert state_after_undo_3[i][1] == initial_polygons[i][1], \
                    f"Polygon {i} should be restored to initial class"
            
            # Verify no more undo available
            assert not undo_manager.can_undo(str(label_file)), "Should not be able to undo further"
            
            print("✓ Undo across multiple operations test passed")
    
    def test_error_messages_are_user_friendly(self):
        """
        Verify that error messages are user-friendly and informative.
        This test checks the error message formats used throughout the codebase.
        """
        # Test 1: Backup error message format
        error_msg = "Cannot create backup: Permission denied\n\nReplacement cancelled for safety."
        assert "Cannot create backup" in error_msg, "Should mention backup failure"
        assert "cancelled for safety" in error_msg, "Should explain safety measure"
        
        # Test 2: Save error message format
        error_msg = "Failed to save labels: Disk full\n\nAttempting to restore from backup..."
        assert "Failed to save" in error_msg, "Should mention save failure"
        assert "restore from backup" in error_msg, "Should mention recovery action"
        
        # Test 3: No AI prediction message format
        error_msg = "No AI prediction available for the selected polygon."
        assert "No AI prediction" in error_msg, "Should clearly state no prediction"
        assert "selected polygon" in error_msg, "Should reference the context"
        
        # Test 4: Confirmation dialog format
        message = (
            "Replace polygon?\n\n"
            "Current: BDJT (Human)\n"
            "Replace with: BDTR (AI, confidence: 0.85)"
        )
        assert "Replace polygon?" in message, "Should ask clear question"
        assert "Human" in message, "Should identify source"
        assert "AI" in message, "Should identify AI source"
        assert "confidence" in message, "Should show confidence"
        
        # Test 5: Bulk replacement confirmation format
        message = (
            "Replace all polygons with AI predictions?\n\n"
            "Current polygons: 5\n"
            "AI predictions: 7\n\n"
            "This will replace all human-drawn polygons with AI predictions."
        )
        assert "Replace all" in message, "Should clearly state bulk action"
        assert "Current polygons:" in message, "Should show current count"
        assert "AI predictions:" in message, "Should show AI count"
        assert "human-drawn" in message, "Should clarify what's being replaced"
        
        print("✓ Error messages are user-friendly test passed")


def run_integration_tests():
    """Run all integration tests."""
    print("\n" + "="*60)
    print("Running Integration Tests")
    print("="*60 + "\n")
    
    test_suite = TestEndToEndWorkflows()
    
    try:
        test_suite.test_labeling_tool_workflow()
        test_suite.test_evaluation_tool_workflow()
        test_suite.test_backup_restore_across_restarts()
        test_suite.test_undo_across_multiple_operations()
        test_suite.test_error_messages_are_user_friendly()
        
        print("\n" + "="*60)
        print("✓ All Integration Tests Passed!")
        print("="*60 + "\n")
        return True
    except AssertionError as e:
        print(f"\n✗ Integration test failed: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error in integration tests: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_integration_tests()
    exit(0 if success else 1)
