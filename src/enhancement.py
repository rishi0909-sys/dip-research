import cv2
import numpy as np

def apply_clahe(img):
    """
    Baseline Method: Contrast Limited Adaptive Histogram Equalization.
    """
    # Convert to LAB space to only equalize lightness
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def adaptive_enhancement(v_channel, base_layer, edges=None, use_adaptive=True):
    """
    Region-adaptive enhancement of details based on illumination and optionally edges.
    """
    v_float = np.float32(v_channel)
    base_float = np.float32(base_layer)
    
    # Retinex detail separation in log domain
    log_v = np.log1p(v_float)
    log_base = np.log1p(base_float)
    detail_layer = log_v - log_base
    
    total_weight = 1.0
    
    if use_adaptive:
        # Parameter Adaptivity: Adaptive weight based on global mean vs local
        global_mean = np.mean(base_float) / 255.0
        illumination_norm = base_float / 255.0
        # Adaptive weight: enhance details more in dark regions
        adaptive_weight = 1.0 + (1.0 - illumination_norm) * (1.0 + (1.0 - global_mean))
        total_weight = adaptive_weight
    
    if edges is not None:
        # Boost strong edges 
        edge_boost = (edges > 0).astype(np.float32) * 0.5
        total_weight += edge_boost
        
    # Enhance the detail layer
    enhanced_detail = detail_layer * total_weight
    
    # Recombine in log domain
    log_enhanced_v = log_base + enhanced_detail
    enhanced_v = np.expm1(log_enhanced_v)
    
    # Clip to valid range [0, 255]
    enhanced_v = np.clip(enhanced_v, 0, 255)
    
    return enhanced_v.astype(np.uint8)

def get_canny_thresholds(v_channel):
    """
    Parameter Adaptivity: dynamically compute Canny thresholds based on channel variance/mean.
    """
    v_mean = np.mean(v_channel)
    v_std = np.std(v_channel)
    lower = max(0, int(v_mean - v_std))
    upper = min(255, int(v_mean + v_std))
    return lower, upper

def proposed_enhanced_retinex(img, variant='full_model'):
    """
    Proposed method with variants for Ablation Study.
    
    Variants:
    - 'region_only': Basic Retinex + Region Adaptive (Gaussian Base, No Edges)
    - 'region_edge': Basic Retinex + Region Adaptive + Edges (Gaussian Base)
    - 'full_model': Region Adaptive + Edges + Bilateral filter (Noise Filtering)
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # 1. Base Layer Extraction
    if variant in ['region_only', 'region_edge']:
        # Use Gaussian filter instead of Bilateral for these variants (No noise-aware filtering)
        # Dynamically set sigma based on size
        h_img, w_img = v.shape
        sigma = max(11, int(max(h_img, w_img) * 0.05) | 1)
        base_layer = cv2.GaussianBlur(v, (0, 0), sigma)
    else:
        # 'full_model' uses Bilateral Filter
        # d=9 is standard. sigmaColor and sigmaSpace can be adaptive.
        v_var = np.var(v)
        sc = min(150, max(50, int(np.sqrt(v_var))))
        base_layer = cv2.bilateralFilter(v, d=9, sigmaColor=sc, sigmaSpace=sc)
    
    # 2. Edge Detection
    if variant in ['region_edge', 'full_model']:
        lower, upper = get_canny_thresholds(v)
        edges = cv2.Canny(v, threshold1=lower, threshold2=upper)
    else:
        edges = None
        
    # 3. Region-Adaptive Enhancement
    use_adaptive = variant in ['region_only', 'region_edge', 'full_model']
    v_enhanced = adaptive_enhancement(v, base_layer, edges, use_adaptive=use_adaptive)
    
    # 4. Gamma correction for global illumination adjustment
    v_mean = np.mean(v) / 255.0
    gamma = 0.85 if v_mean < 0.5 else 1.0 # Adaptive gamma
    
    v_enhanced_gamma = np.clip(((v_enhanced / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    
    # Recombine and convert to BGR
    s_float = np.float32(s)
    s_enhanced = np.clip(s_float * 1.15, 0, 255).astype(np.uint8)
    
    hsv_enhanced = cv2.merge([h, s_enhanced, v_enhanced_gamma])
    result_bgr = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)
    
    return result_bgr
