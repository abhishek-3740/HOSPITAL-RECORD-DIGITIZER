from paddleocr import PaddleOCR
import numpy as np
import cv2
import logging

# Disable verbose PaddleOCR logging so it doesn't spam your terminal
logging.getLogger("ppocr").setLevel(logging.WARNING)

# Initialize PaddleOCR based on your working script
ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False, show_log=False)

# We map the visual column index (0, 1, 2...) to the actual data name.
LEFT_PAGE_COLUMNS = [
    "S NO", 
    "Regn No", 
    "Date (MM/DD/YYYY)", 
    "Name", 
    "Age", 
    "Gender", 
    "Fathers Name/ Husband Name", 
    "Address ( Ward No, Village, Panchayat, Block, District)"
]

# Adding the right page columns so the orchestrator can process both sides
RIGHT_PAGE_COLUMNS = [
    "Contact No.",
    "Education",
    "Occupation",
    "Income (Rs) Per Month",
    "Religion",
    "No. Of Children",
    "Tobacco Consumption",
    "Habit (Products/Frequency/Duration)"
]

def is_cell_empty(cell_image: np.ndarray) -> bool:
    """Checks if a cropped cell is just blank paper."""
    if np.mean(cell_image) > 240: # Mostly white
        return True
    _, binary = cv2.threshold(cell_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = np.sum(binary > 0) / binary.size
    return ink_ratio < 0.01 # Less than 1% ink

def extract_text_from_grid(sliced_grid: list, is_left_page: bool = True) -> list[dict]:
    """
    Takes the OpenCV grid of cell images, runs PaddleOCR, 
    and returns a list of dictionaries (one dictionary per row).
    """
    column_names = LEFT_PAGE_COLUMNS if is_left_page else RIGHT_PAGE_COLUMNS
    
    extracted_rows = []
    
    for row_cells in sliced_grid:
        row_data = {}
        
        for cell in row_cells:
            # 1. Skip completely blank cells to save time
            if is_cell_empty(cell.image):
                continue
                
            # 2. Run PaddleOCR on the small cell image
            result = ocr.ocr(cell.image, cls=True)
            
            # 3. Extract the text string using your nested loop logic
            full_text = []
            if result is not None: # Safeguard against PaddleOCR returning None for weird images
                for res in result:
                    if res is not None:
                        for line in res:
                            text = line[1][0]
                            full_text.append(text)
                            
            # Join multiple lines of text in a cell (if any) into a single string
            cell_text = " ".join(full_text).strip()
                
            # 4. Map the text to the correct column name based on its visual index
            if cell.col_index < len(column_names):
                col_name = column_names[cell.col_index]
                row_data[col_name] = cell_text
                
        # Only add the row if we actually found text (ignores blank rows at bottom of page)
        if any(row_data.values()):
            extracted_rows.append(row_data)
            
    return extracted_rows