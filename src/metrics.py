import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, mean_squared_error

def calculate_mse(original, processed):
    """
    Calculate Mean Squared Error between original and processed image.
    Lower MSE is better.
    """
    return mean_squared_error(original, processed)

def calculate_psnr(original, processed):
    """
    Calculate Peak Signal-to-Noise Ratio.
    Higher PSNR generally implies less noise/distortion introduced by processing.
    """
    return peak_signal_noise_ratio(original, processed, data_range=255)

def calculate_weighted_psnr(original, processed, alpha=0.8):
    """
    Weighted PSNR prioritizing structural similarity or edge regions.
    As a proxy, we use edge maps to weight the MSE calculation.
    """
    # Extract edges from original
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_orig, 100, 200)
    
    # Create weight mask: edge regions get weight 1.0, non-edge regions get weight 'alpha'
    weight_mask = np.where(edges > 0, 1.0, alpha)
    
    # Weighted MSE
    diff = np.float32(original) - np.float32(processed)
    # Average across color channels first
    diff_sq = np.mean(diff ** 2, axis=-1)
    
    weighted_sq_err = diff_sq * weight_mask
    wmse = np.mean(weighted_sq_err)
    
    if wmse == 0:
        return float('inf')
        
    # Weighted PSNR
    max_pixel = 255.0
    wpsnr = 10.0 * np.log10((max_pixel ** 2) / wmse)
    
    return wpsnr
