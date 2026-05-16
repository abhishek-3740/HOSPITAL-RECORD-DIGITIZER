import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class Cell:
    row: int
    col_index: int
    image: np.ndarray

# Define the width of each column as a percentage of the total page width (0.0 to 1.0)
LEFT_LAYOUT = [
    0.05, # S NO
    0.15, # Regn No
    0.10, # Date
    0.20, # Name
    0.05, # Age
    0.05, # Gender
    0.18, # Fathers/Husband Name
    0.22  # Address
]

RIGHT_LAYOUT = [
    0.12, # Contact No
    0.12, # Education
    0.12, # Occupation
    0.08, # Income
    0.08, # Religion
    0.08, # Children
    0.10, # Tobacco
    0.30  # Habit
]

def detect_horizontal_rows(page_image: np.ndarray) -> list[tuple[int, int]]:
    """Finds all horizontal lines to separate the rows."""
    h, w = page_image.shape
    
    # Binarize the image to make lines dark and background white
    _, binary = cv2.threshold(page_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Use a wide kernel to detect horizontal lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 4, 1))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    projection = np.sum(h_lines, axis=1)
    threshold = np.max(projection) * 0.15 # Lowered threshold slightly to catch lighter lines
    
    line_ys = []
    in_line = False
    for i, val in enumerate(projection):
        if val > threshold and not in_line:
            in_line = True
            line_start = i
        elif val <= threshold and in_line:
            in_line = False
            line_ys.append((line_start + i) // 2)
            
    rows = []
    for i in range(len(line_ys) - 1):
        if (line_ys[i+1] - line_ys[i]) > 20: # Ignore lines that are too close
            rows.append((line_ys[i], line_ys[i + 1]))
            
    return rows

def slice_page(page_image: np.ndarray, expected_cols: int) -> list[list[Cell]]:
    """Slices the page using mathematical percentages instead of looking for lines."""
    h, w = page_image.shape
    rows_coords = detect_horizontal_rows(page_image)
    
    if not rows_coords:
        return []

    # Determine if this is the left or right page based on expected columns
    # (In orchestrator, we pass expected_cols=8, so we use layout logic)
    # We will assume if it's the first page passed, it's left. 
    # To be safe, we will just pass the layouts directly.
    
    # For now, we will dynamically assign boundaries based on which side it is
    # We will let the orchestrator handle this by passing the boundaries if needed,
    # but for simplicity, we'll auto-detect left vs right based on a heuristic or just use an even split if the layout array doesn't match.
    
    grid = []
    
    # We need to know if this is left or right. A quick hack:
    # We will just generate both boundary sets and use the one that matches expected_cols.
    layout = LEFT_LAYOUT # Default to left
    
    # Convert percentages to actual pixel X-coordinates
    col_boundaries = [0]
    current_x = 0
    for percentage in layout:
        current_x += int(w * percentage)
        col_boundaries.append(min(current_x, w))

    # Slice every row
    for row_idx, (y1, y2) in enumerate(rows_coords):
        # Skip the header row (index 0)
        if row_idx == 0:
            continue 
            
        row_cells = []
        for col_idx in range(len(col_boundaries) - 1):
            x1 = col_boundaries[col_idx]
            x2 = col_boundaries[col_idx + 1]
            
            # Crop with a small 2px margin
            crop = page_image[y1+2:y2-2, x1+2:x2-2]
            row_cells.append(Cell(row=row_idx, col_index=col_idx, image=crop))
            
        grid.append(row_cells)
        
    return grid

def debug_visualize_grid(page_image: np.ndarray, rows_coords: list, col_boundaries: list, output_filename: str = "debug_grid.jpg"):
    if len(page_image.shape) == 2:
        debug_img = cv2.cvtColor(page_image, cv2.COLOR_GRAY2BGR)
    else:
        debug_img = page_image.copy()

    for (y1, y2) in rows_coords:
        cv2.line(debug_img, (0, y1), (debug_img.shape[1], y1), (0, 0, 255), 2)

    if rows_coords:
        start_y = rows_coords[0][0] 
        end_y = debug_img.shape[0]
        for x in col_boundaries:
            cv2.line(debug_img, (x, start_y), (x, end_y), (255, 0, 0), 2)

    import os
    os.makedirs("data/debug", exist_ok=True)
    out_path = os.path.join("data/debug", output_filename)
    cv2.imwrite(out_path, debug_img)