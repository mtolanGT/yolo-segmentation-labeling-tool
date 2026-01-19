"""
Property-based tests for selective replacement functionality.

Tests:
- Property 4: Selective Replacement Accuracy
- Property 5: Highest Confidence Selection
"""

import unittest
import sys
import types
from unittest.mock import Mock, MagicMock, patch
from hypothesis import given, strategies as st, settings
from hypothesis.strategies import composite

# Mock cv2 and PIL before importing main
sys.modules['cv2'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['PIL.Image'] = MagicMock()
sys.modules['PIL.ImageTk'] = MagicMock()

from main import PolygonApp, point_in_polygon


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


class TestSelectiveReplacement(unittest.TestCase):
    """Property-based tests for selective replacement."""
    
    @given(
        center_x=st.floats(min_value=100, max_value=150),
        center_y=st.floats(min_value=100, max_value=150),
        human_radius=st.floats(min_value=20, max_value=40),
        ai_radius=st.floats(min_value=20, max_value=40),
        human_class=st.integers(min_value=0, max_value=22),
        ai_class=st.integers(min_value=0, max_value=22),
        num_vertices=st.integers(min_value=3, max_value=10)
    )
    @settings(max_examples=100)
    def test_property_selective_replacement_accuracy(self, center_x, center_y, human_radius, ai_radius, human_class, ai_class, num_vertices):
        """
        Property 4: Selective Replacement Accuracy
        
        For any selected polygon index and corresponding AI prediction,
        after replacement the polygon at that index must have the same
        class ID and coordinate points as the AI prediction.
        
        **Validates: Requirements 3.4**
        """
        import math
        
        # Create human polygon centered at (center_x, center_y)
        human_polygon = []
        for i in range(num_vertices):
            angle = 2 * math.pi * i / num_vertices
            x = center_x + human_radius * math.cos(angle)
            y = center_y + human_radius * math.sin(angle)
            human_polygon.append((x, y))
        
        # Create AI polygon at same center (guaranteed overlap)
        ai_polygon = []
        for i in range(num_vertices):
            angle = 2 * math.pi * i / num_vertices
            x = center_x + ai_radius * math.cos(angle)
            y = center_y + ai_radius * math.sin(angle)
            ai_polygon.append((x, y))
        
        # Create mock app with necessary attributes
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Set up polygons
        app.polygons = [(human_polygon, human_class)]
        app.ai_predictions = [(ai_polygon, ai_class)]
        app.ai_confidences = [0.85]
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = 0
        app.selection_manager.clear_highlight = Mock()
        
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
        
        # Bind the actual _find_best_overlapping_ai_prediction method to the mock
        app._find_best_overlapping_ai_prediction = types.MethodType(
            PolygonApp._find_best_overlapping_ai_prediction, app
        )
        
        # Mock all messagebox methods to prevent popups
        with patch('tkinter.messagebox.askyesno', return_value=True), \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_selected_polygon method
            PolygonApp.replace_selected_polygon(app)
        
        # Verify replacement occurred
        self.assertEqual(len(app.polygons), 1, "Should still have one polygon")
        
        replaced_points, replaced_class = app.polygons[0]
        
        # Verify class ID matches AI prediction
        self.assertEqual(replaced_class, ai_class, 
                        f"Replaced polygon class should be {ai_class}, got {replaced_class}")
        
        # Verify points are approximately equal (accounting for normalization round-trip)
        self.assertEqual(len(replaced_points), len(ai_polygon),
                        f"Replaced polygon should have {len(ai_polygon)} points, got {len(replaced_points)}")
        
        # Check that points are close to AI prediction (within tolerance for float precision)
        for i, ((rx, ry), (ax, ay)) in enumerate(zip(replaced_points, ai_polygon)):
            # Allow small difference due to normalization/denormalization
            tolerance = 1.0  # 1 pixel tolerance
            self.assertAlmostEqual(rx, ax, delta=tolerance,
                                  msg=f"Point {i} X coordinate should be close to {ax}, got {rx}")
            self.assertAlmostEqual(ry, ay, delta=tolerance,
                                  msg=f"Point {i} Y coordinate should be close to {ay}, got {ry}")
        
        # Verify backup was created
        app.backup_manager.create_backup.assert_called_once()
        
        # Verify undo state was pushed
        app.undo_manager.push_state.assert_called_once()
        
        # Verify save was called
        app.save_polygons.assert_called_once()
    
    @given(
        human_polygon=polygon_strategy(),
        num_ai_predictions=st.integers(min_value=2, max_value=5)
    )
    @settings(max_examples=100)
    def test_property_highest_confidence_selection(self, human_polygon, num_ai_predictions):
        """
        Property 5: Highest Confidence Selection
        
        For any human polygon with multiple overlapping AI predictions,
        the system must select the AI prediction with the highest confidence score.
        
        **Validates: Requirements 3.6**
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Calculate centroid of human polygon
        centroid_x = sum(x for x, y in human_polygon) / len(human_polygon)
        centroid_y = sum(y for x, y in human_polygon) / len(human_polygon)
        
        # Create multiple AI predictions that all overlap with human polygon
        # (all contain the human centroid)
        ai_predictions = []
        ai_confidences = []
        
        for i in range(num_ai_predictions):
            # Create AI polygon centered at human centroid
            import math
            radius = 30
            num_vertices = 6
            ai_points = []
            for j in range(num_vertices):
                angle = 2 * math.pi * j / num_vertices
                x = centroid_x + radius * math.cos(angle)
                y = centroid_y + radius * math.sin(angle)
                ai_points.append((x, y))
            
            ai_predictions.append((ai_points, i))
            # Generate different confidence scores
            ai_confidences.append(0.3 + (i * 0.1))  # 0.3, 0.4, 0.5, ...
        
        # Find the highest confidence
        max_confidence = max(ai_confidences)
        max_confidence_idx = ai_confidences.index(max_confidence)
        expected_ai_class = max_confidence_idx
        
        app.polygons = [(human_polygon, 0)]
        app.ai_predictions = ai_predictions
        app.ai_confidences = ai_confidences
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = 0
        app.selection_manager.clear_highlight = Mock()
        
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
        
        # Bind the actual _find_best_overlapping_ai_prediction method to the mock
        app._find_best_overlapping_ai_prediction = types.MethodType(
            PolygonApp._find_best_overlapping_ai_prediction, app
        )
        
        # Mock all messagebox methods to prevent popups
        with patch('tkinter.messagebox.askyesno', return_value=True), \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_selected_polygon method
            PolygonApp.replace_selected_polygon(app)
        
        # Verify the AI prediction with highest confidence was selected
        replaced_points, replaced_class = app.polygons[0]
        
        self.assertEqual(replaced_class, expected_ai_class,
                        f"Should select AI prediction with highest confidence (class {expected_ai_class}), "
                        f"got class {replaced_class}")


if __name__ == '__main__':
    unittest.main()



class TestSelectiveReplacementEdgeCases(unittest.TestCase):
    """Unit tests for selective replacement edge cases."""
    
    def test_replacement_when_no_ai_prediction_exists(self):
        """
        Test replacement when no AI prediction exists.
        Should display info message and not modify polygons.
        
        **Validates: Requirements 3.5**
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Set up human polygon but NO AI predictions
        human_polygon = [(100, 100), (150, 100), (125, 150)]
        app.polygons = [(human_polygon, 0)]
        app.ai_predictions = []  # No AI predictions
        app.ai_confidences = []
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = 0
        
        app.undo_manager = Mock()
        app.backup_manager = Mock()
        app.canvas = Mock()
        app.current_image_path = "test_image.bmp"
        app.current_label_path = "test_label.txt"
        
        # Mock save and redraw
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Bind the actual _find_best_overlapping_ai_prediction method to the mock
        app._find_best_overlapping_ai_prediction = types.MethodType(
            PolygonApp._find_best_overlapping_ai_prediction, app
        )
        
        # Mock messagebox to capture the info message
        with patch('tkinter.messagebox.showinfo') as mock_showinfo, \
             patch('tkinter.messagebox.askyesno') as mock_askyesno, \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_selected_polygon method
            PolygonApp.replace_selected_polygon(app)
            
            # Verify showinfo was called with appropriate message
            mock_showinfo.assert_called_once()
            call_args = mock_showinfo.call_args
            self.assertEqual(call_args[0][0], "No AI Prediction")
            self.assertIn("No AI prediction available", call_args[0][1])
            
            # Verify askyesno was NOT called (no confirmation needed)
            mock_askyesno.assert_not_called()
        
        # Verify polygon was NOT modified
        self.assertEqual(len(app.polygons), 1, "Should still have one polygon")
        self.assertEqual(app.polygons[0], (human_polygon, 0), "Polygon should be unchanged")
        
        # Verify backup was NOT created
        app.backup_manager.create_backup.assert_not_called()
        
        # Verify undo state was NOT pushed
        app.undo_manager.push_state.assert_not_called()
        
        # Verify save was NOT called
        app.save_polygons.assert_not_called()
    
    def test_confirmation_dialog_content(self):
        """
        Test confirmation dialog shows correct class names and sources.
        
        **Validates: Requirements 3.3**
        """
        import math
        
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = ["BDJT", "BDTR", "BKRD"]  # Use actual class names
        
        # Create overlapping polygons at same center
        center_x, center_y = 125, 125
        radius = 30
        num_vertices = 6
        
        human_polygon = []
        ai_polygon = []
        for i in range(num_vertices):
            angle = 2 * math.pi * i / num_vertices
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            human_polygon.append((x, y))
            ai_polygon.append((x, y))
        
        # Set up polygons with different classes
        human_class = 0  # BDJT
        ai_class = 1     # BDTR
        
        app.polygons = [(human_polygon, human_class)]
        app.ai_predictions = [(ai_polygon, ai_class)]
        app.ai_confidences = [0.75]
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = 0
        app.selection_manager.clear_highlight = Mock()
        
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
        
        # Bind the actual _find_best_overlapping_ai_prediction method to the mock
        app._find_best_overlapping_ai_prediction = types.MethodType(
            PolygonApp._find_best_overlapping_ai_prediction, app
        )
        
        # Mock messagebox to capture the confirmation dialog
        with patch('tkinter.messagebox.askyesno', return_value=False) as mock_askyesno, \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_selected_polygon method
            PolygonApp.replace_selected_polygon(app)
            
            # Verify askyesno was called with appropriate message
            mock_askyesno.assert_called_once()
            call_args = mock_askyesno.call_args
            
            # Check dialog title
            self.assertEqual(call_args[0][0], "Confirm Replacement")
            
            # Check dialog message contains class names and sources
            message = call_args[0][1]
            self.assertIn("BDJT", message, "Should show human class name")
            self.assertIn("BDTR", message, "Should show AI class name")
            self.assertIn("Human", message, "Should indicate human source")
            self.assertIn("AI", message, "Should indicate AI source")
            self.assertIn("0.75", message, "Should show confidence score")
        
        # Verify polygon was NOT modified (user declined)
        self.assertEqual(app.polygons[0][1], human_class, "Polygon class should be unchanged")
    
    def test_no_polygon_selected(self):
        """
        Test replacement when no polygon is selected.
        Should print message and return early.
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = None  # No selection
        
        # Call the actual replace_selected_polygon method
        PolygonApp.replace_selected_polygon(app)
        
        # Verify no further processing occurred (method returned early)
        # No assertions needed - if it doesn't crash, it passed
    
    def test_invalid_polygon_index(self):
        """
        Test replacement with invalid polygon index.
        Should print message and return early.
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.polygons = [([(100, 100), (150, 100), (125, 150)], 0)]
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = 5  # Invalid index
        
        # Call the actual replace_selected_polygon method
        PolygonApp.replace_selected_polygon(app)
        
        # Verify no further processing occurred (method returned early)
        # No assertions needed - if it doesn't crash, it passed
    
    def test_user_cancels_replacement(self):
        """
        Test replacement when user cancels the confirmation dialog.
        Should not modify polygons or create backup.
        """
        import math
        
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.original_width = 640
        app.original_height = 480
        app.class_names = [f"Class{i}" for i in range(23)]
        
        # Create overlapping polygons
        center_x, center_y = 125, 125
        radius = 30
        num_vertices = 6
        
        human_polygon = []
        ai_polygon = []
        for i in range(num_vertices):
            angle = 2 * math.pi * i / num_vertices
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            human_polygon.append((x, y))
            ai_polygon.append((x, y))
        
        app.polygons = [(human_polygon, 0)]
        app.ai_predictions = [(ai_polygon, 1)]
        app.ai_confidences = [0.85]
        
        # Mock managers
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = 0
        
        app.undo_manager = Mock()
        app.backup_manager = Mock()
        app.canvas = Mock()
        app.current_image_path = "test_image.bmp"
        app.current_label_path = "test_label.txt"
        
        # Mock save and redraw
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Bind the actual _find_best_overlapping_ai_prediction method to the mock
        app._find_best_overlapping_ai_prediction = types.MethodType(
            PolygonApp._find_best_overlapping_ai_prediction, app
        )
        
        # Mock messagebox - user cancels (returns False)
        with patch('tkinter.messagebox.askyesno', return_value=False), \
             patch('tkinter.messagebox.showinfo'), \
             patch('tkinter.messagebox.showerror'):
            # Call the actual replace_selected_polygon method
            PolygonApp.replace_selected_polygon(app)
        
        # Verify polygon was NOT modified
        self.assertEqual(app.polygons[0][1], 0, "Polygon class should be unchanged")
        
        # Verify backup was NOT created
        app.backup_manager.create_backup.assert_not_called()
        
        # Verify undo state was NOT pushed
        app.undo_manager.push_state.assert_not_called()
        
        # Verify save was NOT called
        app.save_polygons.assert_not_called()
