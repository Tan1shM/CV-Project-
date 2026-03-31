"""
Morphological operations on images.

Covers: Erosion, Dilation, Opening, Closing, Gradient, Top Hat, Black Hat.
"""

import cv2
import numpy as np
from src.utils import save_image, save_plot, create_comparison_figure


def get_kernel(shape='rect', size=5):
    """
    Create a structuring element (kernel) for morphological operations.

    Args:
        shape: 'rect', 'ellipse', or 'cross'.
        size: Kernel size.

    Returns:
        numpy.ndarray: Structuring element.
    """
    shape_map = {
        'rect': cv2.MORPH_RECT,
        'ellipse': cv2.MORPH_ELLIPSE,
        'cross': cv2.MORPH_CROSS
    }
    morph_shape = shape_map.get(shape, cv2.MORPH_RECT)
    return cv2.getStructuringElement(morph_shape, (size, size))


def apply_erosion(image, kernel_size=5, iterations=1):
    """
    Apply erosion — shrinks bright regions, removes small white noise.
    Useful for separating connected objects.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.erode(image, kernel, iterations=iterations)


def apply_dilation(image, kernel_size=5, iterations=1):
    """
    Apply dilation — expands bright regions, fills small holes.
    Useful for joining broken parts of an object.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.dilate(image, kernel, iterations=iterations)


def apply_opening(image, kernel_size=5):
    """
    Apply opening (erosion followed by dilation).
    Removes small noise while preserving object shape and size.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


def apply_closing(image, kernel_size=5):
    """
    Apply closing (dilation followed by erosion).
    Fills small holes inside objects.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


def apply_gradient(image, kernel_size=5):
    """
    Apply morphological gradient (dilation - erosion).
    Produces an outline of the object.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)


def apply_tophat(image, kernel_size=9):
    """
    Apply top hat (original - opening).
    Extracts small bright elements on a dark background.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)


def apply_blackhat(image, kernel_size=9):
    """
    Apply black hat (closing - original).
    Extracts small dark elements on a bright background.
    """
    kernel = get_kernel('rect', kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)


def run_morphological_pipeline(image, output_prefix="morph"):
    """
    Run all morphological operations and save comparison results.

    Args:
        image: Input BGR image.
        output_prefix: Prefix for output filenames.

    Returns:
        dict: Dictionary of operation name -> result image.
    """
    print("\n=== Morphological Operations ===")

    # Convert to grayscale and threshold for clear morphological demo
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    results = {}
    results['erosion'] = apply_erosion(binary)
    results['dilation'] = apply_dilation(binary)
    results['opening'] = apply_opening(binary)
    results['closing'] = apply_closing(binary)
    results['gradient'] = apply_gradient(binary)
    results['tophat'] = apply_tophat(gray)
    results['blackhat'] = apply_blackhat(gray)

    # Save individual results
    for name, img in results.items():
        save_image(img, f"{output_prefix}_{name}.jpg", subdir="morphological")

    # Save comparison figure
    all_images = [binary] + list(results.values())
    all_titles = ['Binary Input'] + [k.replace('_', ' ').title() for k in results.keys()]
    fig = create_comparison_figure(all_images, all_titles, cols=4)
    save_plot(fig, f"{output_prefix}_comparison.png", subdir="morphological")

    print(f"  Morphological operations complete — {len(results)} operations applied.")
    return results
