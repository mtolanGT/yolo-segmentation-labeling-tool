"""
Unit tests for AI prediction rendering in the labeling tool.

Tests:
- AI predictions are rendered with distinct visual style (dashed outlines)
- Human polygons maintain original rendering (solid outlines)
- Polygon selection functionality
"""

import unittest
import sys
from unittest.mock import Mock, patch, MagicMock, call
from hypothesis import given, strategies as st, assume

# Mock cv2 and PIL before importing main
sys.modules['cv2'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['PIL.Image'] = MagicMock()
sys.modules['PIL.ImageTk'] = MagicMock()

from main import PolygonApp, PolygonSelectionManager, point_in_polygon


class TestAIPredictionRendering(unittest.TestCase):
    """Test AI prediction rendering functionality."""
    
    def test_draw_polygon_with_ai_flag_uses_dashed_outline(self):
        """Test that draw_polygon with is_ai=True uses dashed outline."""
        # Create a minimal mock app with just the necessary attributes
        app = Mock(spec=PolygonApp)
        app.colors = ['red', 'green', 'blue']
        app.class_names = ['Class0', 'Class1', 'Class2']
        app.scale = 1.0
        app.canvas = Mock()
        
        # Call the actual draw_polygon method
        points = [(10, 10), (20, 10), (15, 20)]
        cls = 0
        PolygonApp.draw_polygon(app, points, cls, is_ai=True)
        
        # Verify canvas.create_polygon was called with dash parameter
        app.canvas.create_polygon.assert_called()
        call_kwargs = app.canvas.create_polygon.call_args[1]
        self.assertIn('dash', call_kwargs, "AI predictions should have dash parameter")
        self.assertEqual(call_kwargs['dash'], (5, 3), "AI predictions should use dash=(5, 3)")
    
    def test_draw_polygon_without_ai_flag_uses_solid_outline(self):
        """Test that draw_polygon with is_ai=False uses solid outline."""
        # Create a minimal mock app with just the necessary attributes
        app = Mock(spec=PolygonApp)
        app.colors = ['red', 'green', 'blue']
        app.class_names = ['Class0', 'Class1', 'Class2']
        app.scale = 1.0
        app.canvas = Mock()
        
        # Call the actual draw_polygon method
        points = [(30, 30), (40, 30), (35, 40)]
        cls = 1
        PolygonApp.draw_polygon(app, points, cls, is_ai=False)
        
        # Verify canvas.create_polygon was called without dash parameter or with None
        app.canvas.create_polygon.assert_called()
        call_kwargs = app.canvas.create_polygon.call_args[1]
        # For human polygons, dash should not be present or should be None
        self.assertNotIn('dash', call_kwargs, "Human polygons should not have dash parameter")
    
    def test_draw_polygon_ai_label_has_suffix(self):
        """Test that AI predictions have '(AI)' suffix in their labels."""
        # Create a minimal mock app with just the necessary attributes
        app = Mock(spec=PolygonApp)
        app.colors = ['red', 'green', 'blue']
        app.class_names = ['Class0', 'Class1', 'Class2']
        app.scale = 1.0
        app.canvas = Mock()
        
        # Call the actual draw_polygon method
        points = [(10, 10), (20, 10), (15, 20)]
        cls = 0
        PolygonApp.draw_polygon(app, points, cls, is_ai=True)
        
        # Verify canvas.create_text was called with "(AI)" suffix
        app.canvas.create_text.assert_called()
        call_kwargs = app.canvas.create_text.call_args[1]
        self.assertIn('text', call_kwargs, "Text label should be present")
        self.assertIn('(AI)', call_kwargs['text'], "AI predictions should have '(AI)' suffix")
    
    def test_draw_polygon_human_label_no_suffix(self):
        """Test that human polygons do not have '(AI)' suffix in their labels."""
        # Create a minimal mock app with just the necessary attributes
        app = Mock(spec=PolygonApp)
        app.colors = ['red', 'green', 'blue']
        app.class_names = ['Class0', 'Class1', 'Class2']
        app.scale = 1.0
        app.canvas = Mock()
        
        # Call the actual draw_polygon method
        points = [(30, 30), (40, 30), (35, 40)]
        cls = 1
        PolygonApp.draw_polygon(app, points, cls, is_ai=False)
        
        # Verify canvas.create_text was called without "(AI)" suffix
        app.canvas.create_text.assert_called()
        call_kwargs = app.canvas.create_text.call_args[1]
        self.assertIn('text', call_kwargs, "Text label should be present")
        self.assertNotIn('(AI)', call_kwargs['text'], "Human polygons should not have '(AI)' suffix")
    
    def test_redraw_polygons_renders_both_ai_and_human(self):
        """Test that redraw_polygons renders both AI predictions and human polygons."""
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.canvas = Mock()
        app.photo = Mock()
        app.ai_predictions = [
            ([(10, 10), (20, 10), (15, 20)], 0)  # AI triangle
        ]
        app.polygons = [
            ([(30, 30), (40, 30), (35, 40)], 1)  # Human triangle
        ]
        app.draw_polygon = Mock()
        app.selection_manager = Mock()
        app.selection_manager.get_selected_index.return_value = None
        
        # Call the actual redraw_polygons method
        PolygonApp.redraw_polygons(app)
        
        # Verify draw_polygon was called twice (once for AI, once for human)
        self.assertEqual(app.draw_polygon.call_count, 2, "Should draw both AI and human polygons")
        
        # Verify first call was for AI prediction (is_ai=True)
        first_call = app.draw_polygon.call_args_list[0]
        # Check if is_ai was passed as keyword argument
        if len(first_call[0]) >= 3:
            # Positional argument
            self.assertEqual(first_call[0][2], True, "First polygon should be AI (is_ai=True)")
        else:
            # Keyword argument
            self.assertEqual(first_call[1].get('is_ai'), True, "First polygon should be AI (is_ai=True)")
        
        # Verify second call was for human polygon (is_ai=False)
        second_call = app.draw_polygon.call_args_list[1]
        if len(second_call[0]) >= 3:
            # Positional argument
            self.assertEqual(second_call[0][2], False, "Second polygon should be human (is_ai=False)")
        else:
            # Keyword argument
            self.assertEqual(second_call[1].get('is_ai'), False, "Second polygon should be human (is_ai=False)")
    
    def test_load_ai_predictions_converts_normalized_to_absolute(self):
        """Test that load_ai_predictions converts normalized coordinates to absolute pixels."""
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.original_width = 100
        app.original_height = 200
        app.prediction_manager = Mock()
        app.ai_predictions = []
        app.ai_confidences = []
        
        # Mock prediction manager to return normalized coordinates
        app.prediction_manager.get_predictions.return_value = [
            (0, [(0.5, 0.5), (0.6, 0.6), (0.55, 0.7)])  # Normalized coords
        ]
        app.prediction_manager.get_prediction_confidences.return_value = [0.85]
        
        # Call the actual load_ai_predictions method
        PolygonApp.load_ai_predictions(app)
        
        # Verify predictions were converted to absolute coordinates
        self.assertEqual(len(app.ai_predictions), 1, "Should have one AI prediction")
        points, cls = app.ai_predictions[0]
        
        # Check that coordinates were scaled by image dimensions (with tolerance for floating point)
        self.assertAlmostEqual(points[0][0], 50.0, places=5, msg="First point X should be 0.5*100")
        self.assertAlmostEqual(points[0][1], 100.0, places=5, msg="First point Y should be 0.5*200")
        self.assertAlmostEqual(points[1][0], 60.0, places=5, msg="Second point X should be 0.6*100")
        self.assertAlmostEqual(points[1][1], 120.0, places=5, msg="Second point Y should be 0.6*200")
        self.assertAlmostEqual(points[2][0], 55.0, places=5, msg="Third point X should be 0.55*100")
        self.assertAlmostEqual(points[2][1], 140.0, places=5, msg="Third point Y should be 0.7*200")
        
        # Verify confidence was stored
        self.assertEqual(len(app.ai_confidences), 1, "Should have one confidence score")
        self.assertEqual(app.ai_confidences[0], 0.85, "Confidence should match")


if __name__ == '__main__':
    unittest.main()



class TestPolygonSelection(unittest.TestCase):
    """Test polygon selection functionality."""
    
    @given(
        # Generate random polygon with 3-10 vertices
        num_vertices=st.integers(min_value=3, max_value=10),
        # Generate random scale factor
        scale=st.floats(min_value=0.1, max_value=2.0),
        # Generate random canvas size
        canvas_width=st.integers(min_value=100, max_value=1000),
        canvas_height=st.integers(min_value=100, max_value=1000)
    )
    def test_property_point_in_polygon_consistency(self, num_vertices, scale, canvas_width, canvas_height):
        """
        Property 13 (selection part): Manual Drawing Preservation
        
        For any polygon with valid vertices, clicking inside the polygon boundary
        should select that polygon, and clicking outside should not select it.
        
        **Validates: Requirements 3.1**
        """
        # Generate a random polygon centered in the canvas
        center_x = canvas_width / 2
        center_y = canvas_height / 2
        radius = min(canvas_width, canvas_height) / 4
        
        # Create polygon points in a circle pattern (guaranteed to be valid)
        import math
        points = []
        for i in range(num_vertices):
            angle = 2 * math.pi * i / num_vertices
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            points.append((x, y))
        
        # Create selection manager
        manager = PolygonSelectionManager()
        polygons = [(points, 0)]  # Single polygon with class 0
        
        # Test 1: Point at center should be inside polygon
        center_canvas_x = int(center_x * scale)
        center_canvas_y = int(center_y * scale)
        
        selected_idx = manager.select_polygon(center_canvas_x, center_canvas_y, polygons, scale)
        self.assertEqual(selected_idx, 0, 
                        f"Point at center ({center_canvas_x}, {center_canvas_y}) should select polygon")
        
        # Test 2: Point far outside should not be inside polygon
        outside_x = int((canvas_width + 100) * scale)
        outside_y = int((canvas_height + 100) * scale)
        
        selected_idx = manager.select_polygon(outside_x, outside_y, polygons, scale)
        self.assertIsNone(selected_idx, 
                         f"Point outside ({outside_x}, {outside_y}) should not select polygon")
    
    @given(
        # Generate multiple polygons
        num_polygons=st.integers(min_value=1, max_value=5),
        scale=st.floats(min_value=0.5, max_value=1.5)
    )
    def test_property_topmost_polygon_selected(self, num_polygons, scale):
        """
        Property: When multiple polygons overlap, clicking should select the topmost (last in list).
        
        For any set of overlapping polygons, clicking in the overlap region should
        select the polygon that was drawn last (highest index).
        
        **Validates: Requirements 3.1**
        """
        # Create overlapping polygons at the same location
        polygons = []
        for i in range(num_polygons):
            # All polygons at same location (100, 100) with size 50
            points = [
                (100.0, 100.0),
                (150.0, 100.0),
                (150.0, 150.0),
                (100.0, 150.0)
            ]
            polygons.append((points, i))
        
        manager = PolygonSelectionManager()
        
        # Click in the center of all overlapping polygons
        center_x = int(125 * scale)
        center_y = int(125 * scale)
        
        selected_idx = manager.select_polygon(center_x, center_y, polygons, scale)
        
        # Should select the last polygon (topmost)
        self.assertEqual(selected_idx, num_polygons - 1,
                        f"Should select topmost polygon (index {num_polygons - 1})")
    
    def test_highlight_clears_previous_selection(self):
        """Test that highlighting a new polygon clears the previous highlight."""
        manager = PolygonSelectionManager()
        canvas = Mock()
        
        polygons = [
            ([(10, 10), (20, 10), (15, 20)], 0),
            ([(30, 30), (40, 30), (35, 40)], 1)
        ]
        
        # Highlight first polygon
        manager.highlight_polygon(canvas, polygons, 0, 1.0)
        first_highlight_count = len(manager.highlight_items)
        self.assertGreater(first_highlight_count, 0, "Should have highlight items")
        
        # Highlight second polygon
        manager.highlight_polygon(canvas, polygons, 1, 1.0)
        
        # Should have deleted previous highlight
        self.assertEqual(canvas.delete.call_count, first_highlight_count,
                        "Should delete previous highlight items")
        
        # Should have new highlight
        self.assertGreater(len(manager.highlight_items), 0, "Should have new highlight items")
    
    def test_clear_highlight_removes_all_items(self):
        """Test that clear_highlight removes all highlight items from canvas."""
        manager = PolygonSelectionManager()
        canvas = Mock()
        
        polygons = [([(10, 10), (20, 10), (15, 20)], 0)]
        
        # Create highlight
        manager.highlight_polygon(canvas, polygons, 0, 1.0)
        highlight_count = len(manager.highlight_items)
        self.assertGreater(highlight_count, 0, "Should have highlight items")
        
        # Clear highlight
        manager.clear_highlight(canvas)
        
        # Should have deleted all items
        self.assertEqual(canvas.delete.call_count, highlight_count,
                        "Should delete all highlight items")
        self.assertEqual(len(manager.highlight_items), 0,
                        "Highlight items list should be empty")
    
    def test_get_selected_index_returns_current_selection(self):
        """Test that get_selected_index returns the currently selected polygon index."""
        manager = PolygonSelectionManager()
        
        # Initially no selection
        self.assertIsNone(manager.get_selected_index(), "Initially should have no selection")
        
        # Select a polygon
        polygons = [([(10, 10), (20, 10), (15, 20)], 0)]
        selected_idx = manager.select_polygon(15, 13, polygons, 1.0)
        
        # Should return the selected index
        self.assertEqual(manager.get_selected_index(), selected_idx,
                        "Should return selected index")
        
        # Clear selection
        manager.select_polygon(100, 100, polygons, 1.0)  # Click outside
        self.assertIsNone(manager.get_selected_index(),
                         "Should return None after clicking outside")


if __name__ == '__main__':
    unittest.main()



class TestUndoFunctionality(unittest.TestCase):
    """Test undo functionality in the labeling tool."""
    
    def test_undo_button_disabled_when_stack_empty(self):
        """
        Test that undo button is disabled when undo stack is empty.
        
        Requirements: 6.3
        """
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.undo_manager = Mock()
        app.undo_button = Mock()
        
        # Mock undo manager to indicate no undo available
        app.undo_manager.can_undo.return_value = False
        
        # Call update_undo_button_state
        PolygonApp.update_undo_button_state(app)
        
        # Verify button was disabled
        app.undo_button.config.assert_called_once_with(state='disabled')
    
    def test_undo_button_enabled_when_stack_has_items(self):
        """
        Test that undo button is enabled when undo stack has items.
        
        Requirements: 6.3
        """
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.undo_manager = Mock()
        app.undo_button = Mock()
        
        # Mock undo manager to indicate undo is available
        app.undo_manager.can_undo.return_value = True
        
        # Call update_undo_button_state
        PolygonApp.update_undo_button_state(app)
        
        # Verify button was enabled
        app.undo_button.config.assert_called_once_with(state='normal')
    
    def test_keyboard_shortcut_triggers_undo(self):
        """
        Test that Ctrl+Z keyboard shortcut triggers undo action.
        
        Requirements: 6.3
        """
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.undo_manager = Mock()
        app.polygons = [
            ([(10, 10), (20, 10), (15, 20)], 0),
            ([(30, 30), (40, 30), (35, 40)], 1)
        ]
        app.selection_manager = Mock()
        app.canvas = Mock()  # Add canvas mock
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        app.update_undo_button_state = Mock()
        
        # Mock undo manager to return previous state
        previous_state = [([(10, 10), (20, 10), (15, 20)], 0)]
        app.undo_manager.can_undo.return_value = True
        app.undo_manager.undo.return_value = previous_state
        
        # Call undo_action (simulating Ctrl+Z)
        PolygonApp.undo_action(app)
        
        # Verify undo was called
        app.undo_manager.undo.assert_called_once_with("test_image.bmp")
        
        # Verify polygons were updated
        self.assertEqual(app.polygons, previous_state)
        
        # Verify save and redraw were called
        app.save_polygons.assert_called_once()
        app.redraw_polygons.assert_called_once()
        
        # Verify undo button state was updated
        app.update_undo_button_state.assert_called_once()
    
    def test_undo_action_does_nothing_when_stack_empty(self):
        """
        Test that undo action does nothing when undo stack is empty.
        
        Requirements: 6.3
        """
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.undo_manager = Mock()
        app.polygons = [([(10, 10), (20, 10), (15, 20)], 0)]
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Mock undo manager to indicate no undo available
        app.undo_manager.can_undo.return_value = False
        
        # Call undo_action
        PolygonApp.undo_action(app)
        
        # Verify undo was not called
        app.undo_manager.undo.assert_not_called()
        
        # Verify save and redraw were not called
        app.save_polygons.assert_not_called()
        app.redraw_polygons.assert_not_called()
    
    def test_undo_clears_selection(self):
        """
        Test that undo action clears polygon selection.
        
        Requirements: 6.2
        """
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.undo_manager = Mock()
        app.polygons = [([(10, 10), (20, 10), (15, 20)], 0)]
        app.selection_manager = Mock()
        app.canvas = Mock()  # Add canvas mock
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        app.update_undo_button_state = Mock()
        
        # Mock undo manager to return previous state
        previous_state = []
        app.undo_manager.can_undo.return_value = True
        app.undo_manager.undo.return_value = previous_state
        
        # Call undo_action
        PolygonApp.undo_action(app)
        
        # Verify selection was cleared
        app.selection_manager.clear_highlight.assert_called_once()
        self.assertIsNone(app.selection_manager.selected_index)
    
    def test_undo_restores_previous_polygon_state(self):
        """
        Test that undo restores the exact previous polygon state.
        
        Requirements: 6.2
        """
        # Create a minimal mock app
        app = Mock(spec=PolygonApp)
        app.current_image_path = "test_image.bmp"
        app.undo_manager = Mock()
        app.polygons = [
            ([(10, 10), (20, 10), (15, 20)], 0),
            ([(30, 30), (40, 30), (35, 40)], 1)
        ]
        app.selection_manager = Mock()
        app.canvas = Mock()  # Add canvas mock
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        app.update_undo_button_state = Mock()
        
        # Mock undo manager to return previous state with only one polygon
        previous_state = [([(10, 10), (20, 10), (15, 20)], 0)]
        app.undo_manager.can_undo.return_value = True
        app.undo_manager.undo.return_value = previous_state
        
        # Call undo_action
        PolygonApp.undo_action(app)
        
        # Verify polygons were restored to previous state
        self.assertEqual(app.polygons, previous_state)
        self.assertEqual(len(app.polygons), 1)
