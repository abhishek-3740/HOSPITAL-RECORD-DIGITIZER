import cv2
import os
from app.pipeline.table_detector import slice_page, detect_horizontal_rows, detect_header_columns, debug_visualize_grid

# 1. Path to one of your real register photos
# Replace this with the actual name of an image in your folder
TEST_IMAGE_PATH = "data/uploads/WhatsApp Image 2026-05-15 at 20.40.05.jpeg" 

def run_vision_test():
    print(f"🔍 Testing Vision Pipeline on: {TEST_IMAGE_PATH}")
    
    # Load the image
    img = cv2.imread(TEST_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("❌ Error: Could not load image. Check the path!")
        return

    print("📏 Calculating grid...")
    
    # Run the exact logic from our pipeline
    expected_columns = 8 # Left page layout has 8 columns. Change to 8 for right page if needed.
    
    # Get the row coordinates
    rows_coords = detect_horizontal_rows(img)
    
    if not rows_coords:
        print("❌ Error: Could not find any horizontal rows.")
        return
        
    # Get the column coordinates from the header (the first row)
    header_y1, header_y2 = rows_coords[0]
    header_image = img[header_y1:header_y2, :]
    col_boundaries = detect_header_columns(header_image, expected_columns)

    print(f"✅ Found {len(rows_coords)} rows and {len(col_boundaries)-1} columns.")
    
    # Run our visualization function
    debug_visualize_grid(img, rows_coords, col_boundaries, output_filename="vision_test_result.jpg")

if __name__ == "__main__":
    run_vision_test()