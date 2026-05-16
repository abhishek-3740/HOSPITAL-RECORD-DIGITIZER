import cv2
import numpy as np

def auto_rotate(image: np.ndarray) -> np.ndarray:
    """Rotates the image to portrait if it was taken in landscape."""
    h, w = image.shape[:2]
    if w > h:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image

def split_at_gutter(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Splits the two-page spread at the dark center fold."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Search for the darkest vertical band in the middle 20% of the page
    center_start = int(w * 0.40)
    center_end   = int(w * 0.60)
    center_strip = gray[:, center_start:center_end]
    
    col_means = np.mean(center_strip, axis=0)
    gutter_local = int(np.argmin(col_means))
    gutter_x = center_start + gutter_local
    
    # Add a small 10px margin so we don't cut into text
    left_page  = image[:, :gutter_x - 10]
    right_page = image[:, gutter_x + 10:]
    
    return left_page, right_page

def enhance_for_table(image: np.ndarray) -> np.ndarray:
    """Improves contrast for table line detection and OCR."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Upscale if the image is too small for good line detection
    if w < 1200:
        scale = 1200 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
    # Denoise and apply Adaptive Histogram Equalization
    denoised = cv2.fastNlMeansDenoising(gray, h=8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    return enhanced