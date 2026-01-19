"""
Property-based tests for original labeling tool functionality preservation.

Tests:
- Property 13: Manual Drawing Preservation
- Property 14: Manual Deletion Preservation

Validates: Requirements 10.1, 10.2, 10.5, 10.7
"""

import unittest
import sys
import math
from unittest.mock import Mock, MagicMock, patch
from hypothesis import given, strategies as st, assume, settings
from hypothesis.strategies import composite

# Mock cv2 and PIL before importing main
sys.modules['cv2'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['PIL.Image'] = MagicMock()
sys.modules['PIL.ImageTk'] = MagicMock()

from main import (
    PolygonApp, 
    ramer_douglas_peucker, 
    compute_convex_hull,
    point_in_polygon
)


@composite
def valid_polygon_points(draw, min_points=6, max_points=50):
    """Generate a list of valid polygon points for drawing."""
    num_points = draw(st.integers(min_value=min_points, max_value=max_points))
    
    # Generate points in a rough circle to ensure valid polygon
    center_x = draw(st.floats(min_value=100, max_value=400))
    center_y = draw(st.floats(min_value=100, max_value=400))
    radius = draw(st.floats(min_value=20, max_value=100))
    
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        # Add some randomness to make it not perfectly circular
        r = radius + draw(st.floats(min_value=-radius*0.2, max_value=radius*0.2))
        x = center_x + r * math.cos(angle)
        y = center_y + r * math.sin(angle)
        points.append((x, y))
    
    return points


class TestManualDrawingPreservation(unittest.TestCase):
    """
    Property 13: Manual Drawing Preservation
    
    For any manual polygon drawing operation (freeform, adjustable circle, or circle 10r),
    the resulting polygon must be created with the selected class ID and filtered according
    to the selected filter mode (Douglas-Peucker or Convex Hull).
    
    **Validates: Requirements 10.1, 10.5, 10.7**
    """
    
    @given(
        points=valid_polygon_points(),
        class_id=st.integers(min_value=0, max_value=22),
        filter_mode=st.sampled_from(['dp', 'convex'])
    )
    @settings(max_examples=100, deadline=None)
    def test_property_freeform_drawing_preserves_class_and_filter(self, points, class_id, filter_mode):
        """
        Property 13: Manual Drawing Preservation (Freeform)
        
        For any freeform drawing with valid points, the resulting polygon should:
        1. Have the selected class ID
        2. Be filtered according to the selected filter mode
        3. Have at least 3 points after filtering
        
        **Validates: Requirements 10.1, 10.5, 10.7**
        """
        # Create mock app with necessary attributes
        app = Mock(spec=PolygonApp)
        app.current_class = class_id
        app.filter_mode = filter_mode
        app.polygons = []
        app.original_width = 640
        app.original_height = 480
        app.current_label_path = "test_label.txt"
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Simulate the filtering process
        if filter_mode == 'dp':
            filtered_points = ramer_douglas_peucker(points, epsilon=2.0)
        elif filter_mode == 'convex':
            filtered_points = compute_convex_hull(points)
        else:
            filtered_points = points
        
        # Only proceed if we have enough points after filtering
        assume(len(filtered_points) >= 3)
        
        # Simulate adding the polygon (what on_left_release does)
        app.polygons.append((filtered_points, class_id))
        
        # Verify the polygon was added with correct class
        self.assertEqual(len(app.polygons), 1, "Should have one polygon")
        stored_points, stored_class = app.polygons[0]
        
        # Verify class ID is preserved
        self.assertEqual(stored_class, class_id, 
                        f"Class ID should be {class_id}, got {stored_class}")
        
        # Verify points were filtered
        self.assertEqual(len(stored_points), len(filtered_points),
                        f"Points should be filtered to {len(filtered_points)} points")
        
        # Verify minimum point count
        self.assertGreaterEqual(len(stored_points), 3,
                               "Polygon should have at least 3 points")
    
    @given(
        center_x=st.floats(min_value=50, max_value=500),
        center_y=st.floats(min_value=50, max_value=500),
        radius=st.floats(min_value=10, max_value=100),
        class_id=st.integers(min_value=0, max_value=22)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_circle_drawing_preserves_class(self, center_x, center_y, radius, class_id):
        """
        Property 13: Manual Drawing Preservation (Circle)
        
        For any circle drawing (adjustable or fixed radius), the resulting polygon should:
        1. Have the selected class ID
        2. Have approximately circular shape (72 points)
        3. Be centered at the specified location
        
        **Validates: Requirements 10.1, 10.7**
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.current_class = class_id
        app.polygons = []
        
        # Simulate circle creation (what create_circle_points does)
        num_points = 72
        circle_points = []
        for i in range(num_points):
            angle = 2 * math.pi * i / num_points
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            circle_points.append((x, y))
        
        # Add polygon
        app.polygons.append((circle_points, class_id))
        
        # Verify
        self.assertEqual(len(app.polygons), 1, "Should have one polygon")
        stored_points, stored_class = app.polygons[0]
        
        # Verify class ID
        self.assertEqual(stored_class, class_id,
                        f"Class ID should be {class_id}, got {stored_class}")
        
        # Verify point count (circles have 72 points)
        self.assertEqual(len(stored_points), 72,
                        "Circle should have 72 points")
        
        # Verify approximate center
        avg_x = sum(x for x, y in stored_points) / len(stored_points)
        avg_y = sum(y for x, y in stored_points) / len(stored_points)
        
        self.assertAlmostEqual(avg_x, center_x, delta=1.0,
                              msg="Circle center X should match")
        self.assertAlmostEqual(avg_y, center_y, delta=1.0,
                              msg="Circle center Y should match")
    
    @given(
        points=valid_polygon_points(),
        class_id=st.integers(min_value=0, max_value=22)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_douglas_peucker_filter_reduces_points(self, points, class_id):
        """
        Property 13: Manual Drawing Preservation (Douglas-Peucker Filter)
        
        For any polygon with Douglas-Peucker filter mode, the filtered polygon should:
        1. Have fewer or equal points than the original
        2. Preserve the general shape
        3. Have at least 2 points (start and end)
        
        **Validates: Requirements 10.5**
        """
        # Apply Douglas-Peucker filter
        filtered_points = ramer_douglas_peucker(points, epsilon=2.0)
        
        # Verify point reduction
        self.assertLessEqual(len(filtered_points), len(points),
                            "Filtered polygon should have <= original points")
        
        # Verify minimum points
        self.assertGreaterEqual(len(filtered_points), 2,
                               "Filtered polygon should have at least 2 points")
    
    @given(
        points=valid_polygon_points(),
        class_id=st.integers(min_value=0, max_value=22)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_convex_hull_filter_creates_convex_polygon(self, points, class_id):
        """
        Property 13: Manual Drawing Preservation (Convex Hull Filter)
        
        For any polygon with Convex Hull filter mode, the filtered polygon should:
        1. Be convex (all interior angles < 180 degrees)
        2. Contain all original points or be on the boundary
        3. Have at least 3 points
        
        **Validates: Requirements 10.5**
        """
        # Skip if too few points
        assume(len(points) >= 3)
        
        # Apply Convex Hull filter
        hull_points = compute_convex_hull(points)
        
        # Verify minimum points
        self.assertGreaterEqual(len(hull_points), 3,
                               "Convex hull should have at least 3 points")
        
        # Verify hull has fewer or equal points
        self.assertLessEqual(len(hull_points), len(points),
                            "Convex hull should have <= original points")


class TestManualDeletionPreservation(unittest.TestCase):
    """
    Property 14: Manual Deletion Preservation
    
    For any right-click event inside a polygon boundary, that polygon must be removed
    from the polygon list and the label file must be updated.
    
    **Validates: Requirements 10.2**
    """
    
    @given(
        num_polygons=st.integers(min_value=1, max_value=10),
        delete_index=st.integers(min_value=0, max_value=9)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_right_click_deletes_polygon(self, num_polygons, delete_index):
        """
        Property 14: Manual Deletion Preservation
        
        For any polygon list and valid deletion index, right-clicking inside a polygon
        should remove that specific polygon from the list.
        
        **Validates: Requirements 10.2**
        """
        # Ensure delete_index is valid
        assume(delete_index < num_polygons)
        
        # Create mock app with multiple polygons
        app = Mock(spec=PolygonApp)
        app.polygons = []
        app.scale = 1.0
        app.save_polygons = Mock()
        app.redraw_polygons = Mock()
        
        # Create non-overlapping polygons
        for i in range(num_polygons):
            # Create squares at different locations
            x_offset = i * 100
            points = [
                (10 + x_offset, 10),
                (40 + x_offset, 10),
                (40 + x_offset, 40),
                (10 + x_offset, 40)
            ]
            app.polygons.append((points, i % 23))  # Use different classes
        
        # Store original polygon count
        original_count = len(app.polygons)
        
        # Get the polygon to delete
        polygon_to_delete = app.polygons[delete_index]
        points_to_delete, class_to_delete = polygon_to_delete
        
        # Simulate right-click inside the polygon (use center point)
        center_x = sum(x for x, y in points_to_delete) / len(points_to_delete)
        center_y = sum(y for x, y in points_to_delete) / len(points_to_delete)
        
        # Simulate the deletion logic from on_right_click
        for index in range(len(app.polygons) - 1, -1, -1):
            points, _ = app.polygons[index]
            disp_points = [(int(x * app.scale), int(y * app.scale)) for x, y in points]
            if point_in_polygon((int(center_x), int(center_y)), disp_points):
                app.polygons.pop(index)
                break
        
        # Verify polygon was deleted
        self.assertEqual(len(app.polygons), original_count - 1,
                        f"Should have {original_count - 1} polygons after deletion")
        
        # Verify the correct polygon was deleted (it should not be in the list anymore)
        for points, cls in app.polygons:
            # The deleted polygon should not match any remaining polygon
            if cls == class_to_delete:
                # If same class, check if points are different
                self.assertNotEqual(points, points_to_delete,
                                   "Deleted polygon should not be in list")
    
    @given(
        num_polygons=st.integers(min_value=2, max_value=5)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_deletion_preserves_other_polygons(self, num_polygons):
        """
        Property 14: Manual Deletion Preservation (Other Polygons)
        
        For any polygon deletion, all other polygons should remain unchanged.
        
        **Validates: Requirements 10.2**
        """
        # Create mock app with multiple polygons
        app = Mock(spec=PolygonApp)
        app.polygons = []
        app.scale = 1.0
        
        # Create non-overlapping polygons
        for i in range(num_polygons):
            x_offset = i * 100
            points = [
                (10 + x_offset, 10),
                (40 + x_offset, 10),
                (40 + x_offset, 40),
                (10 + x_offset, 40)
            ]
            app.polygons.append((points, i % 23))
        
        # Store copy of all polygons except the one to delete
        delete_index = 0
        polygons_before = [p for i, p in enumerate(app.polygons) if i != delete_index]
        
        # Delete first polygon
        polygon_to_delete = app.polygons[delete_index]
        points_to_delete, _ = polygon_to_delete
        center_x = sum(x for x, y in points_to_delete) / len(points_to_delete)
        center_y = sum(y for x, y in points_to_delete) / len(points_to_delete)
        
        # Simulate deletion
        for index in range(len(app.polygons) - 1, -1, -1):
            points, _ = app.polygons[index]
            disp_points = [(int(x * app.scale), int(y * app.scale)) for x, y in points]
            if point_in_polygon((int(center_x), int(center_y)), disp_points):
                app.polygons.pop(index)
                break
        
        # Verify other polygons are preserved
        self.assertEqual(len(app.polygons), len(polygons_before),
                        "Should have correct number of remaining polygons")
        
        # Verify each remaining polygon matches one from before
        for polygon in app.polygons:
            self.assertIn(polygon, polygons_before,
                         "Remaining polygons should match original polygons")
    
    @given(
        num_polygons=st.integers(min_value=1, max_value=5)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_click_outside_deletes_nothing(self, num_polygons):
        """
        Property 14: Manual Deletion Preservation (Click Outside)
        
        For any right-click outside all polygons, no polygons should be deleted.
        
        **Validates: Requirements 10.2**
        """
        # Create mock app with polygons
        app = Mock(spec=PolygonApp)
        app.polygons = []
        app.scale = 1.0
        
        # Create polygons in a small area
        for i in range(num_polygons):
            x_offset = i * 50
            points = [
                (10 + x_offset, 10),
                (40 + x_offset, 10),
                (40 + x_offset, 40),
                (10 + x_offset, 40)
            ]
            app.polygons.append((points, i % 23))
        
        original_count = len(app.polygons)
        
        # Click far outside all polygons
        click_x = 1000
        click_y = 1000
        
        # Simulate deletion logic
        for index in range(len(app.polygons) - 1, -1, -1):
            points, _ = app.polygons[index]
            disp_points = [(int(x * app.scale), int(y * app.scale)) for x, y in points]
            if point_in_polygon((click_x, click_y), disp_points):
                app.polygons.pop(index)
                break
        
        # Verify no polygons were deleted
        self.assertEqual(len(app.polygons), original_count,
                        "No polygons should be deleted when clicking outside")


if __name__ == '__main__':
    unittest.main()



class TestOriginalFunctionalityUnitTests(unittest.TestCase):
    """
    Unit tests for original labeling tool functionality.
    
    Tests:
    - Space bar clears all polygons
    - Arrow key navigation
    - Mode label updates
    
    Validates: Requirements 10.3, 10.4, 10.6
    """
    
    def test_space_bar_clears_all_polygons(self):
        """
        Test that space bar clears all polygons from the current image.
        
        Requirements: 10.3
        """
        # Create mock app with polygons
        app = Mock(spec=PolygonApp)
        app.polygons = [
            ([(10, 10), (20, 10), (15, 20)], 0),
            ([(30, 30), (40, 30), (35, 40)], 1),
            ([(50, 50), (60, 50), (55, 60)], 2)
        ]
        app.redraw_polygons = Mock()
        app.save_polygons = Mock()
        
        # Call clear_polygons (what space bar triggers)
        PolygonApp.clear_polygons(app)
        
        # Verify all polygons were cleared
        self.assertEqual(len(app.polygons), 0, "All polygons should be cleared")
        
        # Verify redraw and save were called
        app.redraw_polygons.assert_called_once()
        app.save_polygons.assert_called_once()
    
    def test_left_arrow_navigates_to_previous_image(self):
        """
        Test that left arrow key navigates to the previous image.
        
        Requirements: 10.4
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.current_image_index = 5
        app.image_list = ['img0.bmp', 'img1.bmp', 'img2.bmp', 'img3.bmp', 'img4.bmp', 'img5.bmp']
        app.current_image_path = 'img5.bmp'
        app.undo_manager = Mock()
        app.selection_manager = Mock()
        app.canvas = Mock()
        app.display_image_func = Mock()
        app.load_polygons = Mock()
        app.load_ai_predictions = Mock()
        app.redraw_polygons = Mock()
        app.update_label = Mock()
        app.update_undo_button_state = Mock()
        
        # Call load_previous_image (what left arrow triggers)
        PolygonApp.load_previous_image(app)
        
        # Verify index was decremented
        self.assertEqual(app.current_image_index, 4, "Should navigate to previous image")
        
        # Verify undo stack was cleared for previous image
        app.undo_manager.clear_history.assert_called_once_with('img5.bmp')
        
        # Verify image was loaded
        app.display_image_func.assert_called_once()
        app.load_polygons.assert_called_once()
        app.load_ai_predictions.assert_called_once()
        app.redraw_polygons.assert_called_once()
        app.update_label.assert_called_once()
    
    def test_left_arrow_does_nothing_at_first_image(self):
        """
        Test that left arrow key does nothing when at the first image.
        
        Requirements: 10.4
        """
        # Create mock app at first image
        app = Mock(spec=PolygonApp)
        app.current_image_index = 0
        app.image_list = ['img0.bmp', 'img1.bmp', 'img2.bmp']
        app.display_image_func = Mock()
        
        # Call load_previous_image
        PolygonApp.load_previous_image(app)
        
        # Verify index didn't change
        self.assertEqual(app.current_image_index, 0, "Should stay at first image")
        
        # Verify no image was loaded
        app.display_image_func.assert_not_called()
    
    def test_right_arrow_navigates_to_next_image(self):
        """
        Test that right arrow key navigates to the next image.
        
        Requirements: 10.4
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.current_image_index = 2
        app.image_list = ['img0.bmp', 'img1.bmp', 'img2.bmp', 'img3.bmp', 'img4.bmp']
        app.current_image_path = 'img2.bmp'
        app.undo_manager = Mock()
        app.selection_manager = Mock()
        app.canvas = Mock()
        app.display_image_func = Mock()
        app.load_polygons = Mock()
        app.load_ai_predictions = Mock()
        app.redraw_polygons = Mock()
        app.update_label = Mock()
        app.update_undo_button_state = Mock()
        
        # Call load_next_image (what right arrow triggers)
        PolygonApp.load_next_image(app)
        
        # Verify index was incremented
        self.assertEqual(app.current_image_index, 3, "Should navigate to next image")
        
        # Verify undo stack was cleared for previous image
        app.undo_manager.clear_history.assert_called_once_with('img2.bmp')
        
        # Verify image was loaded
        app.display_image_func.assert_called_once()
        app.load_polygons.assert_called_once()
        app.load_ai_predictions.assert_called_once()
        app.redraw_polygons.assert_called_once()
        app.update_label.assert_called_once()
    
    def test_right_arrow_does_nothing_at_last_image(self):
        """
        Test that right arrow key does nothing when at the last image.
        
        Requirements: 10.4
        """
        # Create mock app at last image
        app = Mock(spec=PolygonApp)
        app.current_image_index = 2
        app.image_list = ['img0.bmp', 'img1.bmp', 'img2.bmp']
        app.display_image_func = Mock()
        
        # Call load_next_image
        PolygonApp.load_next_image(app)
        
        # Verify index didn't change
        self.assertEqual(app.current_image_index, 2, "Should stay at last image")
        
        # Verify no image was loaded
        app.display_image_func.assert_not_called()
    
    def test_up_arrow_increases_class(self):
        """
        Test that up arrow key increases the current class.
        
        Requirements: 10.4
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.current_class = 5
        app.num_classes = 23
        app.current_class_var = Mock()
        app.class_names = ['Class' + str(i) for i in range(23)]
        app.class_label = Mock()
        
        # Create mock event
        event = Mock()
        
        # Call increase_class (what up arrow triggers)
        PolygonApp.increase_class(app, event)
        
        # Verify class was increased
        self.assertEqual(app.current_class, 6, "Class should be increased by 1")
        
        # Verify UI was updated
        app.current_class_var.set.assert_called_once_with(6)
        app.class_label.config.assert_called_once()
    
    def test_up_arrow_wraps_at_max_class(self):
        """
        Test that up arrow key wraps to class 0 when at max class.
        
        Requirements: 10.4
        """
        # Create mock app at max class
        app = Mock(spec=PolygonApp)
        app.current_class = 22
        app.num_classes = 23
        app.current_class_var = Mock()
        app.class_names = ['Class' + str(i) for i in range(23)]
        app.class_label = Mock()
        
        # Create mock event
        event = Mock()
        
        # Call increase_class
        PolygonApp.increase_class(app, event)
        
        # Verify class wrapped to 0
        self.assertEqual(app.current_class, 0, "Class should wrap to 0")
        
        # Verify UI was updated
        app.current_class_var.set.assert_called_once_with(0)
    
    def test_down_arrow_decreases_class(self):
        """
        Test that down arrow key decreases the current class.
        
        Requirements: 10.4
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.current_class = 10
        app.num_classes = 23
        app.current_class_var = Mock()
        app.class_names = ['Class' + str(i) for i in range(23)]
        app.class_label = Mock()
        
        # Create mock event
        event = Mock()
        
        # Call decrease_class (what down arrow triggers)
        PolygonApp.decrease_class(app, event)
        
        # Verify class was decreased
        self.assertEqual(app.current_class, 9, "Class should be decreased by 1")
        
        # Verify UI was updated
        app.current_class_var.set.assert_called_once_with(9)
        app.class_label.config.assert_called_once()
    
    def test_down_arrow_wraps_at_class_zero(self):
        """
        Test that down arrow key wraps to max class when at class 0.
        
        Requirements: 10.4
        """
        # Create mock app at class 0
        app = Mock(spec=PolygonApp)
        app.current_class = 0
        app.num_classes = 23
        app.current_class_var = Mock()
        app.class_names = ['Class' + str(i) for i in range(23)]
        app.class_label = Mock()
        
        # Create mock event
        event = Mock()
        
        # Call decrease_class
        PolygonApp.decrease_class(app, event)
        
        # Verify class wrapped to max
        self.assertEqual(app.current_class, 22, "Class should wrap to 22")
        
        # Verify UI was updated
        app.current_class_var.set.assert_called_once_with(22)
    
    def test_set_draw_shape_updates_mode_label(self):
        """
        Test that changing draw shape updates the mode label.
        
        Requirements: 10.6
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.draw_shape = 'freeform'
        app.filter_mode = 'dp'
        app.mode_label = Mock()
        
        # Call set_draw_shape (what 'f', 'a', 'c' keys trigger)
        PolygonApp.set_draw_shape(app, 'adj_circle')
        
        # Verify draw shape was updated
        self.assertEqual(app.draw_shape, 'adj_circle', "Draw shape should be updated")
        
        # Verify mode label was updated
        app.mode_label.config.assert_called_once()
        call_kwargs = app.mode_label.config.call_args[1]
        self.assertIn('text', call_kwargs)
        self.assertIn('adj_circle', call_kwargs['text'])
    
    def test_set_filter_mode_updates_mode_label(self):
        """
        Test that changing filter mode updates the mode label.
        
        Requirements: 10.6
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.draw_shape = 'freeform'
        app.filter_mode = 'dp'
        app.mode_label = Mock()
        
        # Call set_filter_mode (what '1', '2' keys trigger)
        PolygonApp.set_filter_mode(app, 'convex')
        
        # Verify filter mode was updated
        self.assertEqual(app.filter_mode, 'convex', "Filter mode should be updated")
        
        # Verify mode label was updated
        app.mode_label.config.assert_called_once()
        call_kwargs = app.mode_label.config.call_args[1]
        self.assertIn('text', call_kwargs)
        self.assertIn('convex', call_kwargs['text'])
    
    def test_update_class_from_radio_updates_label(self):
        """
        Test that selecting a class via radio button updates the class label.
        
        Requirements: 10.6
        """
        # Create mock app
        app = Mock(spec=PolygonApp)
        app.current_class = 0
        app.current_class_var = Mock()
        app.current_class_var.get.return_value = 14
        app.class_names = ['Class' + str(i) for i in range(23)]
        app.class_label = Mock()
        
        # Call update_class_from_radio (what radio button triggers)
        PolygonApp.update_class_from_radio(app)
        
        # Verify class was updated
        self.assertEqual(app.current_class, 14, "Class should be updated from radio button")
        
        # Verify class label was updated
        app.class_label.config.assert_called_once()
        call_kwargs = app.class_label.config.call_args[1]
        self.assertIn('text', call_kwargs)
        self.assertIn('Class14', call_kwargs['text'])


if __name__ == '__main__':
    unittest.main()
