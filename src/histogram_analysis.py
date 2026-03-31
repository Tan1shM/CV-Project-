"""
Histogram analysis and comparison.

Covers: Color histograms, grayscale histograms, histogram comparison,
back-projection.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.utils import save_plot, save_image, ensure_output_dir


def compute_color_histogram(image, bins=256):
    """Compute per-channel histogram for a BGR image."""
    histograms = {}
    colors = ('b', 'g', 'r')
    labels = ('Blue', 'Green', 'Red')
    for i, (color, label) in enumerate(zip(colors, labels)):
        hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
        histograms[label] = hist.flatten()
    return histograms


def compute_grayscale_histogram(image, bins=256):
    """Compute histogram for a grayscale image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256])
    return hist.flatten()


def plot_color_histogram(image, title="Color Histogram"):
    """Plot BGR channel histograms."""
    histograms = compute_color_histogram(image)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors_map = {'Blue': 'blue', 'Green': 'green', 'Red': 'red'}
    for label, hist in histograms.items():
        ax.plot(hist, color=colors_map[label], label=label, alpha=0.7)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Pixel Intensity')
    ax.set_ylabel('Frequency')
    ax.set_xlim([0, 256])
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_grayscale_histogram(image, title="Grayscale Histogram"):
    """Plot grayscale histogram."""
    hist = compute_grayscale_histogram(image)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hist, color='gray', linewidth=1.5)
    ax.fill_between(range(len(hist)), hist, alpha=0.3, color='gray')
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Pixel Intensity')
    ax.set_ylabel('Frequency')
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.3)
    return fig


def compare_histograms(image1, image2):
    """
    Compare histograms of two images using multiple methods.
    Returns similarity scores.
    """
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY) if len(image1.shape) == 3 else image1
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY) if len(image2.shape) == 3 else image2

    hist1 = cv2.calcHist([gray1], [0], None, [256], [0, 256])
    hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])
    cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)

    methods = {
        'Correlation': cv2.HISTCMP_CORREL,
        'Chi-Square': cv2.HISTCMP_CHISQR,
        'Intersection': cv2.HISTCMP_INTERSECT,
        'Bhattacharyya': cv2.HISTCMP_BHATTACHARYYA,
    }

    scores = {}
    for name, method in methods.items():
        score = cv2.compareHist(hist1, hist2, method)
        scores[name] = round(score, 4)
        print(f"    {name}: {score:.4f}")

    return scores


def compute_histogram_backprojection(image, target_roi):
    """
    Compute histogram back-projection to find similar regions.
    target_roi should be a BGR image patch.
    """
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_roi = cv2.cvtColor(target_roi, cv2.COLOR_BGR2HSV)

    roi_hist = cv2.calcHist([hsv_roi], [0, 1], None, [180, 256], [0, 180, 0, 256])
    cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

    backproj = cv2.calcBackProject([hsv_image], [0, 1], roi_hist, [0, 180, 0, 256], 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cv2.filter2D(backproj, -1, kernel, backproj)
    _, thresh = cv2.threshold(backproj, 50, 255, cv2.THRESH_BINARY)

    return backproj, thresh


def run_histogram_pipeline(image, image2=None, output_prefix="histogram"):
    """Run histogram analysis pipeline."""
    print("\n=== Histogram Analysis ===")

    # Color histogram
    fig = plot_color_histogram(image, "Color Channel Histograms")
    save_plot(fig, f"{output_prefix}_color.png", subdir="histograms")

    # Grayscale histogram
    fig = plot_grayscale_histogram(image, "Grayscale Histogram")
    save_plot(fig, f"{output_prefix}_grayscale.png", subdir="histograms")

    # Histogram equalization comparison
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')
    axes[0, 1].imshow(equalized, cmap='gray')
    axes[0, 1].set_title('Equalized')
    axes[0, 1].axis('off')
    axes[1, 0].hist(gray.ravel(), 256, [0, 256], color='gray')
    axes[1, 0].set_title('Original Histogram')
    axes[1, 1].hist(equalized.ravel(), 256, [0, 256], color='gray')
    axes[1, 1].set_title('Equalized Histogram')
    fig.tight_layout()
    save_plot(fig, f"{output_prefix}_equalization.png", subdir="histograms")

    # Compare with second image if provided
    if image2 is not None:
        print(f"  Histogram comparison:")
        scores = compare_histograms(image, image2)

    # Back-projection using a ROI from the image itself
    h, w = image.shape[:2]
    roi = image[h//4:h//2, w//4:w//2]
    backproj, thresh = compute_histogram_backprojection(image, roi)
    save_image(backproj, f"{output_prefix}_backprojection.jpg", subdir="histograms")
    save_image(thresh, f"{output_prefix}_backproj_thresh.jpg", subdir="histograms")

    print(f"  Histogram analysis complete.")
