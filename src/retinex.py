import cv2
import numpy as np

def single_scale_retinex(img, sigma):
    """
    Apply Single-Scale Retinex (SSR) on an image.
    
    SSR(x, y) = log[I(x, y)] - log[I(x, y) * G(x, y)]
    where I is the image and G is the Gaussian surround function.
    
    Args:
        img: Input image (numpy array, BGR or Grayscale).
        sigma: Standard deviation for Gaussian blur.
        
    Returns:
        Retinex output image (float32 array).
    """
    # Convert image to float32 to prevent underflow/overflow during log
    img_float = np.float32(img) + 1.0  # Add 1 to avoid log(0)
    
    # Calculate Gaussian blur (the illumination map)
    # sigma value defines the scale of the surround
    blur = cv2.GaussianBlur(img_float, (0, 0), sigma)
    
    # Apply Retinex formula in log domain
    retinex = np.log10(img_float) - np.log10(blur)
    
    return retinex

def multi_scale_retinex(img, sigma_list):
    """
    Apply Multi-Scale Retinex (MSR) on an image.
    
    MSR is the weighted sum of several SSR outputs with different scales.
    
    Args:
        img: Input image.
        sigma_list: List of sigmas for Gaussian blur.
        
    Returns:
        MSR output image.
    """
    retinex = np.zeros_like(img, dtype=np.float32)
    
    for sigma in sigma_list:
        retinex += single_scale_retinex(img, sigma)
        
    retinex = retinex / len(sigma_list)
    return retinex

def apply_retinex_color(img, sigma_list=None):
    """
    Apply MSR to a color image and restore it to 8-bit format.
    
    Args:
        img: BGR image.
        sigma_list: Scales for MSR. If None, dynamically calculates based on image size.
        
    Returns:
        Enhanced BGR image (uint8).
    """
    if sigma_list is None:
        # Parameter Adaptivity: Dynamic calculation based on image size
        h, w = img.shape[:2]
        max_dim = max(h, w)
        # Low scale: fine details (approx 2% of max dim)
        # Mid scale: medium structures (approx 8% of max dim)
        # High scale: overall illumination (approx 25% of max dim)
        s1 = max(3, int(max_dim * 0.02) | 1) # Force odd
        s2 = max(5, int(max_dim * 0.08) | 1)
        s3 = max(11, int(max_dim * 0.25) | 1)
        sigma_list = [s1, s2, s3]

    # Split into B, G, R channels
    b, g, r = cv2.split(img)
    
    # Apply MSR on each channel independently
    b_retinex = multi_scale_retinex(b, sigma_list)
    g_retinex = multi_scale_retinex(g, sigma_list)
    r_retinex = multi_scale_retinex(r, sigma_list)
    
    # Merge channels back
    retinex = cv2.merge([b_retinex, g_retinex, r_retinex])
    
    # Normalize the output to [0, 255] range for display and saving
    # We use min-max normalization here to handle the dynamic range of log output
    retinex_normalized = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX)
    
    return np.uint8(retinex_normalized)
