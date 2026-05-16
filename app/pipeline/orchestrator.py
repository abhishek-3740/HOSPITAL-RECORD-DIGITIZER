import cv2
import os
from .preprocess import auto_rotate, split_at_gutter, enhance_for_table
from .table_detector import slice_page
from .ocr_engine import extract_text_from_grid
from .structuring import structure_patient_data
from .excel_writer import write_excel

def process_document(image_path: str, output_excel_path: str) -> str:
    print(f"\n📄 Processing: {image_path}")

    # --- 1. PREPROCESSING ---
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image file at {image_path}")
    
    img = auto_rotate(img)

    print("✂️ Splitting book into left and right pages...")
    left_raw, right_raw = split_at_gutter(img)

    left_clean  = enhance_for_table(left_raw)
    right_clean = enhance_for_table(right_raw)

    # --- 2. COMPUTER VISION SLICING ---
    # Adjust expected_cols based on exactly how many columns the left and right pages have
    print("📏 Slicing grid based on header boundaries...")
    left_grid  = slice_page(left_clean, expected_cols=8)
    right_grid = slice_page(right_clean, expected_cols=8)

    # --- 3. PADDLE OCR EXTRACTION ---
    print("🔍 Extracting text with PaddleOCR (Left Page)...")
    left_raw_data = extract_text_from_grid(left_grid, is_left_page=True)
    
    print("🔍 Extracting text with PaddleOCR (Right Page)...")
    right_raw_data = extract_text_from_grid(right_grid, is_left_page=False)

    # --- 4. DATA MERGING & LLM STRUCTURING ---
    print("🧠 Cleaning and Structuring data with Groq (Llama 3 70B)...")
    structured_records = []
    
    # We zip the left and right pages together row by row
    max_rows = min(len(left_raw_data), len(right_raw_data))
    
    for i in range(max_rows):
        # Merge the left and right page dictionaries into one complete row
        combined_raw_data = {**left_raw_data[i], **right_raw_data[i]}
        
        # Feed the combined messy OCR data to the LLM
        structured_row = structure_patient_data(combined_raw_data)
        
        if structured_row:
            structured_records.append(structured_row)

    print(f"✅ Successfully structured {len(structured_records)} patient records.")
    
    # --- 5. EXCEL GENERATION ---
    write_excel(structured_records, output_excel_path)
    
    return output_excel_path