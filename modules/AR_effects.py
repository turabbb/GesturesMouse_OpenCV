import cv2
import numpy as np

def load_ar_images(image_size=50):
    """
    Loads and resizes AR images from the assets folder.
    Returns (pinky_face, ring_face) or (None, None) if loading fails.
    """
    pinky_face, ring_face = None, None
    try:
        pinky_face_raw = cv2.imread('assets/arslan2.jpeg', cv2.IMREAD_UNCHANGED)
        ring_face_raw = cv2.imread('assets/bbn2.jpg', cv2.IMREAD_UNCHANGED)
        
        if pinky_face_raw is not None:
            pinky_face = cv2.resize(pinky_face_raw, (image_size, image_size))
        else:
            print("Warning: 'arslan2.jpeg' not found or could not be loaded.")

        if ring_face_raw is not None:
            ring_face = cv2.resize(ring_face_raw, (image_size, image_size))
        else:
            print("Warning: 'bbn2.jpg' not found or could not be loaded.")

    except Exception as e:
        print(f"Error loading AR images: {e}")
        print("Please ensure your image files are in the 'assets/' directory.")
    
    return pinky_face, ring_face

def overlay_image_alpha(img, img_overlay, pos, alpha_mask):
    """
    Overlays a transparent image (img_overlay) onto a background image (img).
    pos: (x, y) tuple for top-left corner of the overlay.
    alpha_mask: The alpha channel of img_overlay.
    """
    x, y = pos
    y1, y2 = max(0, y), min(img.shape[0], y + img_overlay.shape[0])
    x1, x2 = max(0, x), min(img.shape[1], x + img_overlay.shape[1])
    y1_overlay, y2_overlay = max(0, -y), min(img_overlay.shape[0], img.shape[0] - y)
    x1_overlay, x2_overlay = max(0, -x), min(img_overlay.shape[1], img.shape[1] - x)
    
    if y1 >= y2 or x1 >= x2 or y1_overlay >= y2_overlay or x1_overlay >= x2_overlay:
        return

    img_crop = img[y1:y2, x1:x2]
    img_overlay_crop = img_overlay[y1_overlay:y2_overlay, x1_overlay:x2_overlay]
    
    alpha = alpha_mask[y1_overlay:y2_overlay, x1_overlay:x2_overlay]
    
    alpha_uint8 = np.uint8(alpha * 255) 
    alpha = cv2.cvtColor(alpha_uint8, cv2.COLOR_GRAY2BGR) 
    
    alpha_float = alpha / 255.0
    alpha_inv = 1.0 - alpha_float

    img_crop[:] = img_crop * alpha_inv + img_overlay_crop * alpha_float