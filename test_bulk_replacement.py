"""
Property-based and unit tests for bulk replacement functionality.

Tests:
- Property 6: Bulk Replacement Completeness
- Unit tests for bulk replacement UI
"""

import unittest
import sys
from unittest.mock import Mock, MagicMock, patch
from hypothesis import given, strategies as st, settings
from hypothesis.strategies import composite

# Mock cv2 and PIL before importing main
sys.modules['cv2'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['PIL.Image'] = MagicMock()
sys.modules['PIL.ImageTk'] = MagicMock()

from main import PolygonApp


@composite
def polygon_strategy(draw):
    """Generate a valid polygon with 3-10 vertices."""
    num_vertices = draw(st.integers(min_value=3, max_value=10))
    center_x = draw(st.floats(min_value=50, max_value=200))
    center_y = draw(st.floats(min_value=50, max_value=200))
    radius = draw(st.floats(min_value=10, max_value=50))
    
    import math
    points = []
    for i in range(num_vertices):
        angle = 2 * math.pi * i / num_vertices
        x = center_x + radius * math.cos(angle)
        y = center_y + radius * math.sin(angle)
        points.append((x, y))
    
    return points


class TestBulkReplacement(unittest.TestCase):
    """Property-based tests for bulk replacement."""
    
    @given(
        num_human_polygons=st.integers(min_value=0, max_value=10),
        num_ai_predictions=st.integers(min_value=1, max_value=10)
    )
    @settings(max_examples=100)
    def test_property_bulk_replacement_completeness(self, num_human_polygons, num_ai_predictions):
        """
        Property 6: Bulk Replacement Completeness
        
        For any image with N human polygons and M AI predictions,
        after bulk replacement the label file must contain exactly M polygons
        matching the AI predictions.
        
        **Validates: Requirements 4.3**
        """
        import math
        
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Generate human polygons
        human_polygons = []
        for i in range(num_human_polygons):
            center_x = 100 + (i * 50)
            center_y = 100
            radius = 20
            num_vertices = 6
            
            points = []
            for j in range(num_vertices):
                angle = 2 * math.pi * j / num_vertices
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)
                points.append((x, y))
            
            human_polygons.append((points, i % 23))
        
        # Generate AI predictions
        ai_predictions = []
        ai_confidences = []
        for i in range(num_ai_predictions):
            center_x = 150 + (i * 50)
            center_y = 150
            radius = 25
            num_vertices = 8
            
            points = []
            for j in range(num_vertices):
                angle = 2 * math.pi * j / num_vertices
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)
                points.append((x, y))
            
            ai_predictions.append((points, (i + 5) % 23))
            ai_confidences.append(0.5 + (i * 0.05))
        
        # Set up app state
        app.polygons = list(human_polygons)  # Copy to avoid reference issues
        app.ai_predictions = ai_predictions
        app.ai_confidences = ai_confidences
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.clear_highlight = Mock()
        app.selection_manager.selected_index = None
        
        app.undo_manager = Mock()
        app.undo_manager.push_state = Mock()
        
        app.backup_manager = Mock()
        app.backup_manager.create_backup = Mock(return_value=True)
        
        app.current_image_path = "test_image.bmp"
        app.current_label_path = "test_label.txt"
        app.canvas = Mock()
        
        # Mock save and redraw
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Mock messagebox to auto-confirm
        with patch('tkinter.messagebox.askyesno', return_value=True), \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_all_with_ai method
            PolygonApp.replace_all_with_ai(app)
        
        # Verify polygon count matches AI predictions
        self.assertEqual(len(app.polygons), num_ai_predictions,
                        f"After bulk replacement, should have exactly {num_ai_predictions} polygons, "
                        f"got {len(app.polygons)}")
        
        # Verify all polygons match AI predictions
        for i, (polygon, ai_prediction) in enumerate(zip(app.polygons, ai_predictions)):
            points, class_id = polygon
            ai_points, ai_class = ai_prediction
            
            # Verify class ID matches
            self.assertEqual(class_id, ai_class,
                           f"Polygon {i} class should be {ai_class}, got {class_id}")
            
            # Verify points match
            self.assertEqual(len(points), len(ai_points),
                           f"Polygon {i} should have {len(ai_points)} points, got {len(points)}")
            
            # Check that points are equal (AI predictions are already in absolute coords)
            for j, ((px, py), (ax, ay)) in enumerate(zip(points, ai_points)):
                self.assertAlmostEqual(px, ax, delta=0.01,
                                     msg=f"Polygon {i} point {j} X should be {ax}, got {px}")
                self.assertAlmostEqual(py, ay, delta=0.01,
                                     msg=f"Polygon {i} point {j} Y should be {ay}, got {py}")
        
        # Verify backup was created
        app.backup_manager.create_backup.assert_called_once()
        
        # Verify undo state was pushed
        app.undo_manager.push_state.assert_called_once()
        
        # Verify save was called
        app.save_polygons.assert_called_once()
        
        # Verify redraw was called
        app.redraw_polygons.assert_called_once()


class TestBulkReplacementUI(unittest.TestCase):
    """Unit tests for bulk replacement UI."""
    
    def test_button_disabled_when_no_predictions_exist(self):
        """
        Test button is disabled when no AI predictions exist.
        
        **Validates: Requirements 4.5**
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.ai_predictions = []  # No AI predictions
        
        # Mock button
        app.replace_all_button = Mock()
        app.replace_all_button.config = Mock()
        
        # Call update method
        PolygonApp.update_replace_all_button_state(app)
        
        # Verify button was disabled
        app.replace_all_button.config.assert_called_once_with(state='disabled')
    
    def test_button_enabled_when_predictions_exist(self):
        """
        Test button is enabled when AI predictions exist.
        
        **Validates: Requirements 4.5**
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.ai_predictions = [
            ([(100, 100), (150, 100), (125, 150)], 0)
        ]  # Has AI predictions
        
        # Mock button
        app.replace_all_button = Mock()
        app.replace_all_button.config = Mock()
        
        # Call update method
        PolygonApp.update_replace_all_button_state(app)
        
        # Verify button was enabled
        app.replace_all_button.config.assert_called_once_with(state='normal')
    
    def test_confirmation_dialog_shows_correct_count(self):
        """
        Test confirmation dialog shows correct polygon count.
        
        **Validates: Requirements 4.2**
        """
        import math
        
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Create 3 human polygons
        human_polygons = []
        for i in range(3):
            center_x = 100 + (i * 50)
            center_y = 100
            radius = 20
            num_vertices = 6
            
            points = []
            for j in range(num_vertices):
                angle = 2 * math.pi * j / num_vertices
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)
                points.append((x, y))
            
            human_polygons.append((points, i))
        
        # Create 5 AI predictions
        ai_predictions = []
        for i in range(5):
            center_x = 150 + (i * 50)
            center_y = 150
            radius = 25
            num_vertices = 8
            
            points = []
            for j in range(num_vertices):
                angle = 2 * math.pi * j / num_vertices
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)
                points.append((x, y))
            
            ai_predictions.append((points, i))
        
        app.polygons = human_polygons
        app.ai_predictions = ai_predictions
        app.ai_confidences = [0.5] * 5
        
        # Mock managers
        app.selection_manager = Mock()
        app.undo_manager = Mock()
        app.backup_manager = Mock()
        app.current_image_path = "test_image.bmp"
        app.current_label_path = "test_label.txt"
        app.canvas = Mock()
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Mock messagebox to capture the confirmation dialog
        with patch('tkinter.messagebox.askyesno', return_value=False) as mock_askyesno, \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_all_with_ai method
            PolygonApp.replace_all_with_ai(app)
            
            # Verify askyesno was called with appropriate message
            mock_askyesno.assert_called_once()
            call_args = mock_askyesno.call_args
            
            # Check dialog title
            self.assertEqual(call_args[0][0], "Confirm Bulk Replacement")
            
            # Check dialog message contains counts
            message = call_args[0][1]
            self.assertIn("3", message, "Should show 3 current polygons")
            self.assertIn("5", message, "Should show 5 AI predictions")
            self.assertIn("Current polygons:", message, "Should label current count")
            self.assertIn("AI predictions:", message, "Should label AI count")
        
        # Verify polygons were NOT modified (user declined)
        self.assertEqual(len(app.polygons), 3, "Polygons should be unchanged")
    
    def test_no_ai_predictions_shows_info_message(self):
        """
        Test that attempting bulk replacement with no AI predictions shows info message.
        
        **Validates: Requirements 4.5**
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.ai_predictions = []  # No AI predictions
        app.polygons = [([(100, 100), (150, 100), (125, 150)], 0)]
        
        # Mock messagebox to capture the info message
        with patch('tkinter.messagebox.showinfo') as mock_showinfo, \
             patch('tkinter.messagebox.askyesno') as mock_askyesno, \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_all_with_ai method
            PolygonApp.replace_all_with_ai(app)
            
            # Verify showinfo was called with appropriate message
            mock_showinfo.assert_called_once()
            call_args = mock_showinfo.call_args
            self.assertEqual(call_args[0][0], "No AI Predictions")
            self.assertIn("No AI predictions available", call_args[0][1])
            
            # Verify askyesno was NOT called (no confirmation needed)
            mock_askyesno.assert_not_called()
        
        # Verify polygons were NOT modified
        self.assertEqual(len(app.polygons), 1, "Polygons should be unchanged")
    
    def test_user_cancels_bulk_replacement(self):
        """
        Test that canceling bulk replacement does not modify polygons.
        """
        import math
        
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Create human polygons
        human_polygons = [([(100, 100), (150, 100), (125, 150)], 0)]
        
        # Create AI predictions
        ai_predictions = [([(200, 200), (250, 200), (225, 250)], 1)]
        
        app.polygons = list(human_polygons)
        app.ai_predictions = ai_predictions
        app.ai_confidences = [0.85]
        
        # Mock managers
        app.selection_manager = Mock()
        app.undo_manager = Mock()
        app.backup_manager = Mock()
        app.current_image_path = "test_image.bmp"
        app.current_label_path = "test_label.txt"
        app.canvas = Mock()
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Mock messagebox - user cancels (returns False)
        with patch('tkinter.messagebox.askyesno', return_value=False), \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_all_with_ai method
            PolygonApp.replace_all_with_ai(app)
        
        # Verify polygons were NOT modified
        self.assertEqual(len(app.polygons), 1, "Should still have 1 polygon")
        self.assertEqual(app.polygons, human_polygons, "Polygons should be unchanged")
        
        # Verify backup was NOT created
        app.backup_manager.create_backup.assert_not_called()
        
        # Verify undo state was NOT pushed
        app.undo_manager.push_state.assert_not_called()
        
        # Verify save was NOT called
        app.save_polygons.assert_not_called()
    
    def test_backup_error_cancels_replacement(self):
        """
        Test that backup errors prevent replacement from proceeding.
        """
        import math
        
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Create human polygons
        human_polygons = [([(100, 100), (150, 100), (125, 150)], 0)]
        
        # Create AI predictions
        ai_predictions = [([(200, 200), (250, 200), (225, 250)], 1)]
        
        app.polygons = list(human_polygons)
        app.ai_predictions = ai_predictions
        app.ai_confidences = [0.85]
        
        # Mock managers
        app.selection_manager = Mock()
        app.undo_manager = Mock()
        app.undo_manager.push_state = Mock()
        
        # Mock backup manager to raise error
        app.backup_manager = Mock()
        app.backup_manager.create_backup = Mock(side_effect=OSError("Disk full"))
        
        app.current_image_path = "test_image.bmp"
        app.current_label_path = "test_label.txt"
        app.canvas = Mock()
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Mock messagebox
        with patch('tkinter.messagebox.askyesno', return_value=True), \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror') as mock_showerror:
            # Call the actual replace_all_with_ai method
            PolygonApp.replace_all_with_ai(app)
            
            # Verify error dialog was shown
            mock_showerror.assert_called_once()
            call_args = mock_showerror.call_args
            self.assertEqual(call_args[0][0], "Backup Error")
            self.assertIn("Cannot create backup", call_args[0][1])
        
        # Verify polygons were NOT modified
        self.assertEqual(len(app.polygons), 1, "Should still have 1 polygon")
        self.assertEqual(app.polygons, human_polygons, "Polygons should be unchanged")
        
        # Verify undo state was pushed (before backup attempt)
        app.undo_manager.push_state.assert_called_once()
        
        # Verify save was NOT called (replacement cancelled)
        app.save_polygons.assert_not_called()


if __name__ == '__main__':
    unittest.main()
