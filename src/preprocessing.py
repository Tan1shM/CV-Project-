"""
Image preprocessing and enhancement techniques.

Covers: Gaussian blur, median blur, bilateral filter,
histogram equalization, CLAHE, denoising.
"""

import cv2
import numpy as np
from src.utils import save_image, save_plot, create_comparison_figure, print_image_info


def apply_gaussian_blur(image, ksize=5):
    """Apply Gaussian blur to reduce noise."""
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def apply_median_blur(image, ksize=5):
    """Apply median blur — effective for salt-and-pepper noise."""
    return cv2.medianBlur(image, ksize)


def apply_bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """Apply bilateral filter — edge-preserving smoothing."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def equalize_histogram(image):
    """
    Apply histogram equalization to improve contrast.
    Works on grayscale images; for color, converts to YCrCb and
    equalizes the luminance channel.
    """
    if len(image.shape) == 2:
        return cv2.equalizeHist(image)

    # For color images, equalize the Y (luminance) channel in YCrCb space
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Provides better local contrast enhancement than global equalization.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if len(image.shape) == 2:
        return clahe.apply(image)

    # For color images, apply CLAHE to the L channel in LAB space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_denoising(image, h=10):
    """
    Apply Non-Local Means Denoising.
    h controls filter strength — higher removes more noise but loses detail.
    """
    if len(image.shape) == 2:
        return cv2.fastNlMeansDenoising(image, None, h)
    return cv2.fastNlMeansDenoisingColored(image, None, h, h)


def apply_sharpening(image):
    """Apply an unsharp mask to sharpen the image."""
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def adjust_brightness_contrast(image, alpha=1.2, beta=30):
    """
    Adjust brightness and contrast.
    alpha > 1 increases contrast, beta > 0 increases brightness.
    """
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def run_preprocessing_pipeline(image, output_prefix="preprocess"):
    """
    Run all preprocessing techniques on the input image and save results.

    Args:
        image: Input BGR image.
        output_prefix: Prefix for output filenames.

    Returns:
        dict: Dictionary of technique name -> processed image.
    """
    print("\n=== Image Preprocessing & Enhancement ===")
    print_image_info(image, "Input")

    results = {}

    # Blurring
    results['gaussian_blur'] = apply_gaussian_blur(image)
    results['median_blur'] = apply_median_blur(image)
    results['bilateral_filter'] = apply_bilateral_filter(image)

    # Contrast enhancement
    results['hist_equalization'] = equalize_histogram(image)
    results['clahe'] = apply_clahe(image)

    # Denoising
    results['denoised'] = apply_denoising(image)

    # Sharpening
    results['sharpened'] = apply_sharpening(image)

    # Brightness/Contrast
    results['bright_contrast'] = adjust_brightness_contrast(image)

    # Save individual results
    for name, img in results.items():
        save_image(img, f"{output_prefix}_{name}.jpg", subdir="preprocessing")

    # Save comparison figure
    all_images = [image] + list(results.values())
    all_titles = ['Original'] + [k.replace('_', ' ').title() for k in results.keys()]
    fig = create_comparison_figure(all_images, all_titles, cols=3)
    save_plot(fig, f"{output_prefix}_comparison.png", subdir="preprocessing")

    print(f"  Preprocessing complete — {len(results)} techniques applied.")
    return results
