import os
import cv2
import glob
import math
from tkinter import filedialog, Tk, Canvas, NW, Label, Frame, Radiobutton, IntVar
from PIL import Image, ImageTk
from data_managers import BackupManager, LabelManager, UndoManager
from prediction_manager import PredictionManager

def point_in_polygon(point, polygon):
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if min(p1y, p2y) < point[1] <= max(p1y, p2y) and point[0] <= max(p1x, p2x):
            if p1y != p2y:
                xinters = (point[1] - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or point[0] <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def ramer_douglas_peucker(points, epsilon):
    if len(points) < 3:
        return points
    dmax = 0
    index = 0
    end = len(points) - 1
    for i in range(1, end):
        d = perpendicular_distance(points[i], points[0], points[end])
        if d > dmax:
            index = i
            dmax = d
    if dmax > epsilon:
        rec1 = ramer_douglas_peucker(points[:index + 1], epsilon)
        rec2 = ramer_douglas_peucker(points[index:], epsilon)
        return rec1[:-1] + rec2
    else:
        return [points[0], points[-1]]

def perpendicular_distance(pt, line_start, line_end):
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    if dx == 0 and dy == 0:
        return 0
    mag = math.sqrt(dx**2 + dy**2)
    if mag > 0:
        dx /= mag
        dy /= mag
    pvx = pt[0] - line_start[0]
    pvy = pt[1] - line_start[1]
    pvdot = dx * pvx + dy * pvy
    dsx = pvdot * dx
    dsy = pvdot * dy
    ax = pvx - dsx
    ay = pvy - dsy
    return math.sqrt(ax**2 + ay**2)

def compute_convex_hull(points):
    if len(points) <= 2:
        return points
    points = sorted(points)
    hull = []
    for p in points:
        while len(hull) >= 2 and cross_product(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)
    lower_size = len(hull)
    for i in range(len(points) - 2, -1, -1):
        p = points[i]
        while len(hull) >= lower_size + 1 and cross_product(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)
    hull.pop()
    return hull

def cross_product(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

class PolygonSelectionManager:
    """Handles polygon selection and highlighting in the labeling tool."""
    
    def __init__(self):
        """Initialize the selection manager."""
        self.selected_index = None
        self.highlight_items = []
    
    def select_polygon(self, canvas_x: int, canvas_y: int, polygons: list, scale: float) -> int:
        """
        Select polygon at canvas coordinates using point-in-polygon test.
        
        Args:
            canvas_x: X coordinate on canvas
            canvas_y: Y coordinate on canvas
            polygons: List of (points, class_id) tuples
            scale: Current display scale factor
            
        Returns:
            Index of selected polygon or None if no polygon at coordinates
        """
        # Check polygons in reverse order (topmost first)
        for index in range(len(polygons) - 1, -1, -1):
            points, _ = polygons[index]
            # Convert points to display coordinates
            disp_points = [(int(x * scale), int(y * scale)) for x, y in points]
            
            if point_in_polygon((canvas_x, canvas_y), disp_points):
                self.selected_index = index
                return index
        
        # No polygon found at coordinates
        self.selected_index = None
        return None
    
    def highlight_polygon(self, canvas, polygons: list, index: int, scale: float, color: str = 'yellow'):
        """
        Draw highlight around selected polygon.
        
        Args:
            canvas: Tkinter Canvas object
            polygons: List of (points, class_id) tuples
            index: Index of polygon to highlight
            scale: Current display scale factor
            color: Highlight color (default: yellow)
        """
        # Clear previous highlight
        self.clear_highlight(canvas)
        
        if index is None or index < 0 or index >= len(polygons):
            return
        
        points, _ = polygons[index]
        disp_points = [(int(x * scale), int(y * scale)) for x, y in points]
        flat_disp = [coord for pt in disp_points for coord in pt]
        
        # Draw thicker outline for highlight
        highlight_id = canvas.create_polygon(*flat_disp, outline=color, width=4, fill='')
        self.highlight_items.append(highlight_id)
    
    def clear_highlight(self, canvas):
        """
        Remove polygon highlight.
        
        Args:
            canvas: Tkinter Canvas object
        """
        for item in self.highlight_items:
            canvas.delete(item)
        self.highlight_items = []
    
    def get_selected_index(self) -> int:
        """
        Get currently selected polygon index.
        
        Returns:
            Index of selected polygon or None if no selection
        """
        return self.selected_index

class PolygonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Polygon Drawer")
        self.current_label_path = ""

        self.original_image = None
        self.display_image = None
        self.photo = None
        self.polygons = []  # list of (list_of_points, class_id)
        self.ai_predictions = []  # list of (list_of_points, class_id) from AI
        self.ai_confidences = []  # list of confidence scores for AI predictions
        self.current_points = []
        self.preview_items = []
        self.image_list = []
        self.current_image_index = 0
        self.current_image_path = ""
        self.current_class = 0
        self.scale = 1.0
        self.original_width = 0
        self.original_height = 0
        self._is_drawing = False
        self.draw_start_pos = None
        self.current_mouse_orig = None
        self.circle_radius = 0
        self.draw_shape = 'freeform'  # 'freeform', 'adj_circle', 'circle_10'
        self.filter_mode = 'dp'  # 'dp', 'convex'
        
        # Initialize managers for AI predictions and data management
        self.prediction_manager = PredictionManager()
        self.backup_manager = BackupManager()
        self.undo_manager = UndoManager()
        self.selection_manager = PolygonSelectionManager()

        self.class_names = [
            "BDJT", "BDTR", "BKRD", "BLKS", "BLSP", "BLST", "BRSP", "CLSP",
            "DISC", "FLWS", "FRMT", "LDFL", "METL", "MLDD", "MRKR", "NONE",
            "NONF", "PLIN", "PLPR", "PLTO", "PNCH", "SETU", "UDCR"
        ]
        self.num_classes = len(self.class_names)
        self.colors = [
            'red', 'green', 'blue', 'yellow', 'magenta', 'cyan', 'orange',
            'purple', 'brown', 'pink', 'gray', 'olive', 'maroon', 'navy',
            'teal', 'lime', 'black', 'indigo', 'violet', 'gold', 'silver',
            'coral', 'turquoise'
        ]

        main_frame = Frame(root)
        main_frame.pack(fill='both', expand=True)

        canvas_frame = Frame(main_frame)
        canvas_frame.pack(side='top', fill='both', expand=True)

        self.canvas = Canvas(canvas_frame, cursor="cross")
        self.canvas.pack(fill='both', expand=True)

        self.loading_label = Label(canvas_frame, text="Images Loading...", font=('Arial', 16))
        self.loading_label.pack(expand=True)

        self.label = Label(canvas_frame, text="")

        controls_frame = Frame(main_frame)
        controls_frame.pack(side='top', fill='x')

        self.position_label = Label(controls_frame, text="")
        self.position_label.pack()

        self.class_label = Label(controls_frame, text=f"Current Class: {self.class_names[self.current_class]}")
        self.class_label.pack()

        self.mode_label = Label(controls_frame, text=f"Draw Shape: {self.draw_shape} | Filter Mode: {self.filter_mode}")
        self.mode_label.pack()
        
        # Add bulk replacement button
        from tkinter import Button
        self.replace_all_button = Button(
            controls_frame,
            text="Replace All with AI",
            command=self.replace_all_with_ai,
            state='disabled'  # Initially disabled
        )
        self.replace_all_button.pack(pady=5)
        
        # Add undo button
        self.undo_button = Button(
            controls_frame,
            text="Undo",
            command=self.undo_action,
            state='disabled'  # Initially disabled
        )
        self.undo_button.pack(pady=5)

        self.current_class_var = IntVar(value=self.current_class)
        class_selection_frame = Frame(controls_frame)
        class_selection_frame.pack(fill='x')
        for i, name in enumerate(self.class_names):
            Radiobutton(class_selection_frame, text=name, variable=self.current_class_var, value=i, command=self.update_class_from_radio).pack(side='left')

        instructions_frame = Frame(main_frame)
        instructions_frame.pack(side='bottom', fill='x')

        self.instructions_label = Label(
            instructions_frame,
            text="Instructions:\n"
                 "Navigation:\n"
                 "  • Left/Right arrow keys: Previous/Next image\n"
                 "  • Up/Down arrow keys: Cycle through classes\n"
                 "Drawing:\n"
                 "  • 'f'/'a'/'c': Freeform/Adjustable Circle/Circle 10r draw modes\n"
                 "  • '1'/'2': Douglas-Peucker/Convex Hull filter modes\n"
                 "  • Left mouse drag: Draw polygon (mode-dependent)\n"
                 "  • Right-click inside polygon: Delete polygon\n"
                 "  • Space: Clear all polygons\n"
                 "AI Replacement:\n"
                 "  • Left mouse click: Select polygon (highlights in yellow)\n"
                 "  • 'r' key: Replace selected polygon with AI prediction\n"
                 "  • 'Replace All with AI' button: Replace all polygons with AI predictions\n"
                 "  • Ctrl+Z or 'Undo' button: Undo last replacement action",
            justify='left'
        )
        self.instructions_label.pack()

        self.canvas.bind("<Button-1>", self.on_left_press)
        self.canvas.bind("<B1-Motion>", self.on_left_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_left_release)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Motion>", self.update_cursor_position)
        self.root.bind("<Left>", self.load_previous_image)
        self.root.bind("<Right>", self.load_next_image)
        self.root.bind("<Up>", self.increase_class)
        self.root.bind("<Down>", self.decrease_class)
        self.root.bind("f", lambda e: self.set_draw_shape('freeform'))
        self.root.bind("a", lambda e: self.set_draw_shape('adj_circle'))
        self.root.bind("c", lambda e: self.set_draw_shape('circle_10'))
        self.root.bind("1", lambda e: self.set_filter_mode('dp'))
        self.root.bind("2", lambda e: self.set_filter_mode('convex'))
        self.root.bind("<space>", lambda e: self.clear_polygons())
        self.root.bind("r", self.replace_selected_polygon)
        self.root.bind("<Control-z>", self.undo_action)

        self.build_image_list()

        self.loading_label.pack_forget()
        self.label.pack()

        if self.image_list:
            self.current_image_index = 0
            self.current_image_path = self.image_list[0]
            self.display_image_func(self.current_image_path)
            self.load_polygons()
            self.load_ai_predictions()
            self.redraw_polygons()
            self.update_label()
        else:
            error_label = Label(canvas_frame, text="No images found.", font=('Arial', 16), fg='red')
            error_label.pack(expand=True)

        self.v_line = None
        self.h_line = None

    def set_draw_shape(self, shape):
        self.draw_shape = shape
        print(f"Draw Shape: {shape}")
        self.mode_label.config(text=f"Draw Shape: {self.draw_shape} | Filter Mode: {self.filter_mode}")

    def set_filter_mode(self, mode):
        self.filter_mode = mode
        print(f"Filter Mode: {mode}")
        self.mode_label.config(text=f"Draw Shape: {self.draw_shape} | Filter Mode: {self.filter_mode}")

    def update_class_from_radio(self):
        self.current_class = self.current_class_var.get()
        class_name = self.class_names[self.current_class]
        print(f"Current class: {class_name} (index {self.current_class})")
        self.class_label.config(text=f"Current Class: {class_name}")

    def build_image_list(self):
        base_dirs = [
            r"D:\segmentation\images\train",
            r"D:\segmentation\images\val"
        ]
        self.image_list = []
        split_counts = {}
        for split_name, base_dir in [('train', base_dirs[0]), ('val', base_dirs[1])]:
            if not os.path.exists(base_dir):
                print(f"Directory does not exist: {base_dir}")
                continue
            split_images = sorted(glob.glob(os.path.join(base_dir, "*.bmp")))
            self.image_list.extend(split_images)
            split_counts[split_name] = len(split_images)
            print(f"Loaded {len(split_images)} images from {split_name}")
        print(f"Total images loaded: {len(self.image_list)} (train: {split_counts.get('train', 0)}, val: {split_counts.get('val', 0)})")

    def get_corresponding_label_path(self, image_path):
        base_name = os.path.splitext(os.path.basename(image_path))[0] + '.txt'
        if 'train' in image_path.lower():
            label_dir = r"D:\segmentation\labels\train"
        elif 'val' in image_path.lower():
            label_dir = r"D:\segmentation\labels\val"
        else:
            label_dir = r"D:\segmentation\labels\train"
        label_path = os.path.join(label_dir, base_name)
        return label_path

    def display_image_func(self, file_path):
        self.original_image = cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2RGB)
        orig_h, orig_w = self.original_image.shape[:2]
        self.original_height = orig_h
        self.original_width = orig_w

        target_h = 600
        self.scale = min(target_h / orig_h, 1.0)

        display_h = int(orig_h * self.scale)
        display_w = int(orig_w * self.scale)

        if self.scale < 1.0:
            self.display_image = cv2.resize(self.original_image, (display_w, display_h))
        else:
            self.display_image = self.original_image.copy()

        self.photo = ImageTk.PhotoImage(Image.fromarray(self.display_image))

        self.canvas.config(width=display_w, height=display_h)
        self.canvas.create_image(0, 0, image=self.photo, anchor=NW)
        self.canvas.bind("<Configure>", self.on_resize)

    def on_resize(self, event):
        self.redraw_polygons()

    def load_previous_image(self, event=None):
        if self.current_image_index > 0:
            # Clear undo stack when navigating away from image
            self.undo_manager.clear_history(self.current_image_path)
            
            self.selection_manager.clear_highlight(self.canvas)
            self.selection_manager.selected_index = None
            self.current_image_index -= 1
            file_path = self.image_list[self.current_image_index]
            self.current_image_path = file_path
            self.display_image_func(file_path)
            self.load_polygons()
            self.load_ai_predictions()
            self.redraw_polygons()
            self.update_label()
            self.update_undo_button_state()

    def load_next_image(self, event=None):
        if self.current_image_index < len(self.image_list) - 1:
            # Clear undo stack when navigating away from image
            self.undo_manager.clear_history(self.current_image_path)
            
            self.selection_manager.clear_highlight(self.canvas)
            self.selection_manager.selected_index = None
            self.current_image_index += 1
            file_path = self.image_list[self.current_image_index]
            self.current_image_path = file_path
            self.display_image_func(file_path)
            self.load_polygons()
            self.load_ai_predictions()
            self.redraw_polygons()
            self.update_label()
            self.update_undo_button_state()

    def on_left_press(self, event):
        print(f"Left press at ({event.x}, {event.y})")
        
        # First, check if clicking on an existing polygon for selection
        selected_idx = self.selection_manager.select_polygon(
            event.x, event.y, self.polygons, self.scale
        )
        
        if selected_idx is not None:
            # Polygon selected - highlight it
            self.selection_manager.highlight_polygon(
                self.canvas, self.polygons, selected_idx, self.scale
            )
            print(f"Selected polygon {selected_idx}")
            return
        
        # No polygon selected - start drawing
        self.selection_manager.clear_highlight(self.canvas)
        self._is_drawing = True
        self.current_points = []
        self.preview_items = []
        orig_x = event.x / self.scale
        orig_y = event.y / self.scale
        self.draw_start_pos = (orig_x, orig_y)
        if self.draw_shape in ['freeform', 'adj_circle']:
            self.current_points.append(self.draw_start_pos)

    def on_left_motion(self, event):
        if not self._is_drawing:
            return
        orig_x = event.x / self.scale
        orig_y = event.y / self.scale
        self.current_mouse_orig = (orig_x, orig_y)
        if self.draw_shape == 'freeform':
            self.current_points.append(self.current_mouse_orig)
        self.update_preview()

    def update_preview(self):
        for item in self.preview_items:
            self.canvas.delete(item)
        self.preview_items = []
        color = self.colors[self.current_class]
        if self.draw_shape == 'freeform':
            if len(self.current_points) < 2:
                return
            disp_points = [ (int(pt[0] * self.scale), int(pt[1] * self.scale)) for pt in self.current_points ]
            flat_disp = [coord for pt in disp_points for coord in pt]
            line_id = self.canvas.create_line(*flat_disp, fill=color, width=2)
            self.preview_items.append(line_id)
        elif self.draw_shape == 'adj_circle':
            center_x, center_y = self.draw_start_pos
            r = math.hypot(self.current_mouse_orig[0] - center_x, self.current_mouse_orig[1] - center_y)
            disp_cx = int(center_x * self.scale)
            disp_cy = int(center_y * self.scale)
            disp_r = r * self.scale
            oval_id = self.canvas.create_oval(disp_cx - disp_r, disp_cy - disp_r, disp_cx + disp_r, disp_cy + disp_r, outline=color, width=2)
            self.preview_items.append(oval_id)
        elif self.draw_shape == 'circle_10':
            center_x, center_y = self.current_mouse_orig
            r = 10
            disp_cx = int(center_x * self.scale)
            disp_cy = int(center_y * self.scale)
            disp_r = r * self.scale
            oval_id = self.canvas.create_oval(disp_cx - disp_r, disp_cy - disp_r, disp_cx + disp_r, disp_cy + disp_r, outline=color, width=2)
            self.preview_items.append(oval_id)

    def on_left_release(self, event):
        if not self._is_drawing:
            return
        self._is_drawing = False
        orig_x = event.x / self.scale
        orig_y = event.y / self.scale
        self.current_mouse_orig = (orig_x, orig_y)
        points = []
        if self.draw_shape == 'freeform':
            if len(self.current_points) > 5:
                points = self.get_filtered_points(self.current_points)
                if len(points) <= 5:
                    points = []
        elif self.draw_shape == 'adj_circle':
            self.circle_radius = math.hypot(self.current_mouse_orig[0] - self.draw_start_pos[0], self.current_mouse_orig[1] - self.draw_start_pos[1])
            points = self.create_circle_points(self.draw_start_pos, self.circle_radius)
        elif self.draw_shape == 'circle_10':
            points = self.create_circle_points(self.current_mouse_orig, 10)
        if points:
            self.polygons.append((points, self.current_class))
            self.save_polygons()
        self.current_points = []
        self.draw_start_pos = None
        self.current_mouse_orig = None
        for item in self.preview_items:
            self.canvas.delete(item)
        self.preview_items = []
        self.redraw_polygons()

    def create_circle_points(self, center, radius, num_points=72):
        points = []
        for i in range(num_points):
            angle = 2 * math.pi * i / num_points
            x = center[0] + radius * math.cos(angle)
            y = center[1] + radius * math.sin(angle)
            points.append((x, y))
        return points

    def get_filtered_points(self, points):
        if self.filter_mode == 'dp':
            return ramer_douglas_peucker(points, epsilon=2.0)
        elif self.filter_mode == 'convex':
            return compute_convex_hull(points)
        return points

    def draw_polygon(self, points, cls, is_ai=False):
        color = self.colors[cls]
        class_name = self.class_names[cls]
        disp_points = [(int(x * self.scale), int(y * self.scale)) for x, y in points]
        flat_disp = [coord for pt in disp_points for coord in pt]
        
        # Use dashed outline for AI predictions, solid for human labels
        if is_ai:
            self.canvas.create_polygon(*flat_disp, outline=color, width=2, fill='', dash=(5, 3))
        else:
            self.canvas.create_polygon(*flat_disp, outline=color, width=2, fill='')

        min_x = min(x for x, _ in points)
        max_x = max(x for x, _ in points)
        min_y = min(y for _, y in points)
        text_x = (min_x + max_x) / 2 * self.scale
        text_y = min_y * self.scale - 10
        
        # Add "(AI)" suffix to label for AI predictions
        label_text = f"{class_name} (AI)" if is_ai else class_name
        self.canvas.create_text(text_x, text_y, text=label_text, fill=color, font=('Arial', 8, 'bold'), anchor='s')

    def save_polygons(self):
        if not self.current_label_path:
            print("No label path available. Cannot save polygons.")
            return
        os.makedirs(os.path.dirname(self.current_label_path), exist_ok=True)
        with open(self.current_label_path, 'w') as f:
            for points, cls in self.polygons:
                flat_norm = []
                for x, y in points:
                    flat_norm.append(x / self.original_width)
                    flat_norm.append(y / self.original_height)
                f.write(f"{cls} {' '.join(f'{v:.6f}' for v in flat_norm)}\n")
                print(f"Saved polygon: {cls} with {len(points)} points")

    def load_polygons(self):
        self.current_label_path = self.get_corresponding_label_path(self.current_image_path)
        self.polygons = []
        if os.path.exists(self.current_label_path):
            with open(self.current_label_path, 'r') as f:
                for line in f.readlines():
                    parts = [float(p) for p in line.strip().split()]
                    if len(parts) < 3:
                        continue
                    cls = int(parts[0])
                    norm_coords = parts[1:]
                    points = []
                    for i in range(0, len(norm_coords), 2):
                        if i + 1 >= len(norm_coords):
                            break
                        x = norm_coords[i] * self.original_width
                        y = norm_coords[i + 1] * self.original_height
                        points.append((x, y))
                    if len(points) >= 3:
                        self.polygons.append((points, cls))
            print(f"Loaded {len(self.polygons)} polygons from {self.current_label_path}")
        else:
            print("No existing polygons found.")
            print(f"Saving to new label file: {self.current_label_path}")
    
    def load_ai_predictions(self):
        """
        Load AI predictions for the current image.
        
        Error Handling:
            - Returns empty predictions if no image path
            - Catches and logs prediction generation failures
            - Updates button state appropriately
            - Continues operation even if predictions fail
        
        Validates: Requirements 11.1
        """
        self.ai_predictions = []
        self.ai_confidences = []  # Store confidences
        
        if not self.current_image_path:
            self.update_replace_all_button_state()
            return
        
        try:
            # Get predictions in normalized coordinates
            predictions = self.prediction_manager.get_predictions(self.current_image_path)
            confidences = self.prediction_manager.get_prediction_confidences(self.current_image_path)
            
            # Convert normalized coordinates to absolute pixel coordinates
            for idx, (class_id, norm_points) in enumerate(predictions):
                abs_points = []
                for norm_x, norm_y in norm_points:
                    x = norm_x * self.original_width
                    y = norm_y * self.original_height
                    abs_points.append((x, y))
                
                if len(abs_points) >= 3:
                    self.ai_predictions.append((abs_points, class_id))
                    if idx < len(confidences):
                        self.ai_confidences.append(confidences[idx])
                    else:
                        self.ai_confidences.append(0.5)  # Default confidence
            
            if len(self.ai_predictions) > 0:
                print(f"Loaded {len(self.ai_predictions)} AI predictions for {os.path.basename(self.current_image_path)}")
            else:
                print(f"No AI predictions available for {os.path.basename(self.current_image_path)}")
        except Exception as e:
            error_msg = f"Error loading AI predictions: {str(e)}"
            print(f"ERROR: {error_msg}")
            self.ai_predictions = []
            self.ai_confidences = []
            # Don't show error dialog - just log and continue with empty predictions
        
        # Update button state after loading predictions
        self.update_replace_all_button_state()

    def on_right_click(self, event):
        print(f"Right click at ({event.x}, {event.y})")
        for index in range(len(self.polygons) - 1, -1, -1):  # reverse to delete topmost first
            points, _ = self.polygons[index]
            disp_points = [(int(x * self.scale), int(y * self.scale)) for x, y in points]
            if point_in_polygon((event.x, event.y), disp_points):
                self.polygons.pop(index)
                self.redraw_polygons()
                self.save_polygons()
                break

    def redraw_polygons(self):
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor=NW)
        
        # Draw AI predictions first (with dashed outlines)
        for points, cls in self.ai_predictions:
            self.draw_polygon(points, cls, is_ai=True)
        
        # Draw human polygons on top (with solid outlines)
        for points, cls in self.polygons:
            self.draw_polygon(points, cls, is_ai=False)
        
        # Redraw highlight if a polygon is selected
        selected_idx = self.selection_manager.get_selected_index()
        if selected_idx is not None:
            self.selection_manager.highlight_polygon(
                self.canvas, self.polygons, selected_idx, self.scale
            )

    def update_label(self):
        file_name = os.path.basename(self.current_image_path)
        split_name = "train" if "train" in self.current_image_path.lower() else "val"
        self.label.config(text=f"Image {self.current_image_index + 1} of {len(self.image_list)} ({split_name}) - {file_name}")

    def increase_class(self, event):
        self.current_class = (self.current_class + 1) % self.num_classes
        self.current_class_var.set(self.current_class)
        class_name = self.class_names[self.current_class]
        print(f"Current class: {class_name} (index {self.current_class})")
        self.class_label.config(text=f"Current Class: {class_name}")

    def decrease_class(self, event):
        self.current_class = (self.current_class - 1) % self.num_classes
        self.current_class_var.set(self.current_class)
        class_name = self.class_names[self.current_class]
        print(f"Current class: {class_name} (index {self.current_class})")
        self.class_label.config(text=f"Current Class: {class_name}")

    def update_cursor_position(self, event):
        self.position_label.config(text=f"Cursor Position: ({event.x}, {event.y})")
        if self.v_line:
            self.canvas.delete(self.v_line)
        if self.h_line:
            self.canvas.delete(self.h_line)
        self.v_line = self.canvas.create_line(event.x, 0, event.x, self.canvas.winfo_height(), fill='black')
        self.h_line = self.canvas.create_line(0, event.y, self.canvas.winfo_width(), event.y, fill='black')

    def clear_polygons(self):
        self.polygons = []
        self.redraw_polygons()
        self.save_polygons()
    
    def replace_selected_polygon(self, event=None):
        """
        Replace selected human polygon with corresponding AI prediction.
        Triggered by 'r' key press.
        
        Error Handling:
            - Checks if polygon is selected
            - Validates selection index
            - Shows user-friendly message if no AI prediction available
            - Handles backup creation failures gracefully
            - Catches and displays any unexpected errors
        
        Validates: Requirements 11.1, 11.2, 11.5
        """
        selected_idx = self.selection_manager.get_selected_index()
        
        if selected_idx is None:
            print("No polygon selected. Click on a polygon first.")
            return
        
        if selected_idx < 0 or selected_idx >= len(self.polygons):
            print("Invalid polygon selection.")
            return
        
        try:
            # Get the selected human polygon
            human_points, human_class = self.polygons[selected_idx]
            
            # Find corresponding AI prediction (overlapping with highest confidence)
            ai_candidate = self._find_best_overlapping_ai_prediction(human_points)
            
            if ai_candidate is None:
                # No AI prediction found
                from tkinter import messagebox
                messagebox.showinfo(
                    "No AI Prediction",
                    "No AI prediction available for the selected polygon."
                )
                return
            
            ai_points, ai_class, ai_confidence = ai_candidate
            
            # Show confirmation dialog
            from tkinter import messagebox
            human_class_name = self.class_names[human_class]
            ai_class_name = self.class_names[ai_class]
            
            message = (
                f"Replace polygon?\n\n"
                f"Current: {human_class_name} (Human)\n"
                f"Replace with: {ai_class_name} (AI, confidence: {ai_confidence:.2f})"
            )
            
            confirmed = messagebox.askyesno("Confirm Replacement", message)
            
            if not confirmed:
                return
            
            # Push current state to undo stack before replacement
            self.undo_manager.push_state(self.current_image_path, self.polygons)
            self.update_undo_button_state()
            
            # Create backup before replacement
            try:
                self.backup_manager.create_backup(self.current_label_path)
            except OSError as e:
                from tkinter import messagebox
                messagebox.showerror(
                    "Backup Error",
                    f"Cannot create backup: {str(e)}\n\nReplacement cancelled for safety."
                )
                # Undo the state push since we're not proceeding
                self.undo_manager.undo(self.current_image_path)
                self.update_undo_button_state()
                return
            
            # Perform replacement
            # Convert AI prediction from absolute to normalized coordinates for storage
            norm_points = []
            for x, y in ai_points:
                norm_x = x / self.original_width
                norm_y = y / self.original_height
                norm_points.append((norm_x, norm_y))
            
            # Convert back to absolute for display
            abs_points = []
            for norm_x, norm_y in norm_points:
                x = norm_x * self.original_width
                y = norm_y * self.original_height
                abs_points.append((x, y))
            
            self.polygons[selected_idx] = (abs_points, ai_class)
            
            # Clear selection
            self.selection_manager.clear_highlight(self.canvas)
            self.selection_manager.selected_index = None
            
            # Save and redraw
            try:
                self.save_polygons()
                self.redraw_polygons()
                print(f"Replaced polygon {selected_idx}: {human_class_name} -> {ai_class_name}")
            except OSError as e:
                # If save fails, try to restore from backup
                from tkinter import messagebox
                messagebox.showerror(
                    "Save Error",
                    f"Failed to save changes: {str(e)}\n\nAttempting to restore from backup..."
                )
                try:
                    if self.backup_manager.restore_backup(self.current_label_path):
                        # Reload polygons from restored file
                        self.load_polygons()
                        self.redraw_polygons()
                        messagebox.showinfo("Restored", "Successfully restored from backup.")
                    else:
                        messagebox.showwarning("Restore Failed", "Could not restore from backup.")
                except Exception as restore_error:
                    messagebox.showerror("Critical Error", f"Restore failed: {str(restore_error)}")
        
        except Exception as e:
            # Catch any unexpected errors and display user-friendly message
            from tkinter import messagebox
            error_msg = f"An unexpected error occurred during replacement: {str(e)}"
            print(f"ERROR: {error_msg}")
            messagebox.showerror("Error", error_msg)
            # State is preserved - no changes were made
    
    def _find_best_overlapping_ai_prediction(self, human_points):
        """
        Find the AI prediction with highest confidence that overlaps with human polygon.
        
        Args:
            human_points: List of (x, y) tuples for human polygon
            
        Returns:
            Tuple of (ai_points, ai_class, confidence) or None if no overlap found
        """
        if not self.ai_predictions:
            return None
        
        # Calculate centroid of human polygon
        human_centroid_x = sum(x for x, y in human_points) / len(human_points)
        human_centroid_y = sum(y for x, y in human_points) / len(human_points)
        
        # Find AI predictions that contain the human polygon's centroid
        overlapping_predictions = []
        
        for idx, (ai_points, ai_class) in enumerate(self.ai_predictions):
            # Check if human centroid is inside AI polygon
            disp_ai_points = [(int(x), int(y)) for x, y in ai_points]
            if point_in_polygon((int(human_centroid_x), int(human_centroid_y)), disp_ai_points):
                # Get confidence from stored confidences
                confidence = self.ai_confidences[idx] if idx < len(self.ai_confidences) else 0.5
                overlapping_predictions.append((ai_points, ai_class, confidence))
        
        if not overlapping_predictions:
            return None
        
        # Return prediction with highest confidence
        overlapping_predictions.sort(key=lambda x: x[2], reverse=True)
        return overlapping_predictions[0]
    
    def replace_all_with_ai(self):
        """
        Replace all human polygons with AI predictions for the current image.
        Triggered by "Replace All with AI" button.
        
        Error Handling:
            - Checks if AI predictions are available
            - Handles backup creation failures gracefully
            - Catches and displays any unexpected errors
            - Attempts automatic restoration from backup on save failure
        
        Validates: Requirements 11.1, 11.2, 11.3, 11.5
        """
        if not self.ai_predictions:
            from tkinter import messagebox
            messagebox.showinfo(
                "No AI Predictions",
                "No AI predictions available for this image."
            )
            return
        
        try:
            # Show confirmation dialog with polygon count
            from tkinter import messagebox
            message = (
                f"Replace all polygons with AI predictions?\n\n"
                f"Current polygons: {len(self.polygons)}\n"
                f"AI predictions: {len(self.ai_predictions)}\n\n"
                f"This will replace all human-drawn polygons with AI predictions."
            )
            
            confirmed = messagebox.askyesno("Confirm Bulk Replacement", message)
            
            if not confirmed:
                return
            
            # Push current state to undo stack before replacement
            self.undo_manager.push_state(self.current_image_path, self.polygons)
            self.update_undo_button_state()
            
            # Create backup before replacement
            try:
                self.backup_manager.create_backup(self.current_label_path)
            except OSError as e:
                from tkinter import messagebox
                messagebox.showerror(
                    "Backup Error",
                    f"Cannot create backup: {str(e)}\n\nReplacement cancelled for safety."
                )
                # Undo the state push since we're not proceeding
                self.undo_manager.undo(self.current_image_path)
                self.update_undo_button_state()
                return
            
            # Perform bulk replacement
            # Replace all polygons with AI predictions
            self.polygons = []
            
            for ai_points, ai_class in self.ai_predictions:
                # AI predictions are already in absolute coordinates
                # Just copy them to polygons list
                self.polygons.append((ai_points, ai_class))
            
            # Clear selection
            self.selection_manager.clear_highlight(self.canvas)
            self.selection_manager.selected_index = None
            
            # Save and redraw
            try:
                self.save_polygons()
                self.redraw_polygons()
                print(f"Replaced all polygons: {len(self.ai_predictions)} AI predictions applied")
            except OSError as e:
                # If save fails, try to restore from backup (Requirement 11.3)
                from tkinter import messagebox
                messagebox.showerror(
                    "Save Error",
                    f"Failed to save changes: {str(e)}\n\nAttempting to restore from backup..."
                )
                try:
                    if self.backup_manager.restore_backup(self.current_label_path):
                        # Reload polygons from restored file
                        self.load_polygons()
                        self.redraw_polygons()
                        messagebox.showinfo("Restored", "Successfully restored from backup.")
                    else:
                        messagebox.showwarning("Restore Failed", "Could not restore from backup.")
                except Exception as restore_error:
                    messagebox.showerror("Critical Error", f"Restore failed: {str(restore_error)}")
        
        except Exception as e:
            # Catch any unexpected errors and display user-friendly message (Requirement 11.5)
            from tkinter import messagebox
            error_msg = f"An unexpected error occurred during bulk replacement: {str(e)}"
            print(f"ERROR: {error_msg}")
            messagebox.showerror("Error", error_msg)
            # State is preserved - no changes were made
    
    def update_replace_all_button_state(self):
        """
        Update the state of the "Replace All with AI" button.
        Enable if AI predictions exist, disable otherwise.
        """
        if hasattr(self, 'replace_all_button'):
            if self.ai_predictions:
                self.replace_all_button.config(state='normal')
            else:
                self.replace_all_button.config(state='disabled')
    
    def undo_action(self, event=None):
        """
        Undo the last polygon modification action.
        Restores the previous polygon state from the undo stack.
        Triggered by Ctrl+Z keyboard shortcut or Undo button.
        
        Requirements: 6.2, 6.3, 6.4
        """
        if not self.undo_manager.can_undo(self.current_image_path):
            print("No actions to undo")
            return
        
        # Restore previous state from undo stack
        previous_state = self.undo_manager.undo(self.current_image_path)
        
        if previous_state is None:
            print("Failed to restore previous state")
            return
        
        # Update polygons with restored state
        self.polygons = previous_state
        
        # Clear selection
        self.selection_manager.clear_highlight(self.canvas)
        self.selection_manager.selected_index = None
        
        # Save and redraw
        self.save_polygons()
        self.redraw_polygons()
        
        # Update undo button state
        self.update_undo_button_state()
        
        print(f"Undo successful: restored {len(self.polygons)} polygons")
    
    def update_undo_button_state(self):
        """
        Update the state of the "Undo" button.
        Enable if undo is available, disable otherwise.
        
        Requirements: 6.3
        """
        if hasattr(self, 'undo_button'):
            if self.undo_manager.can_undo(self.current_image_path):
                self.undo_button.config(state='normal')
            else:
                self.undo_button.config(state='disabled')

if __name__ == "__main__":
    root = Tk()
    app = PolygonApp(root)
    root.mainloop()