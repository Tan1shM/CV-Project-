"""
Utility functions for image I/O, display, and common operations.
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for CLI usage
import matplotlib.pyplot as plt


# Default output directory
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def ensure_output_dir(subdir=None):
    """Create the output directory if it doesn't exist."""
    path = OUTPUT_DIR if subdir is None else os.path.join(OUTPUT_DIR, subdir)
    os.makedirs(path, exist_ok=True)
    return path


def load_image(path, color=True):
    """
    Load an image from disk.

    Args:
        path: Path to the image file.
        color: If True, load as color (BGR). If False, load as grayscale.

    Returns:
        numpy.ndarray: The loaded image.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the image cannot be read.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(path, flag)

    if img is None:
        raise ValueError(f"Failed to read image: {path}")

    return img


def save_image(image, filename, subdir=None):
    """
    Save an image to the output directory.

    Args:
        image: numpy.ndarray image to save.
        filename: Output filename.
        subdir: Optional subdirectory within the output folder.

    Returns:
        str: Full path to the saved image.
    """
    out_dir = ensure_output_dir(subdir)
    filepath = os.path.join(out_dir, filename)
    cv2.imwrite(filepath, image)
    print(f"  [SAVED] {filepath}")
    return filepath


def save_plot(fig, filename, subdir=None):
    """
    Save a matplotlib figure to the output directory.

    Args:
        fig: matplotlib Figure object.
        filename: Output filename.
        subdir: Optional subdirectory within the output folder.

    Returns:
        str: Full path to the saved figure.
    """
    out_dir = ensure_output_dir(subdir)
    filepath = os.path.join(out_dir, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [SAVED] {filepath}")
    return filepath


def bgr_to_rgb(image):
    """Convert BGR image to RGB for matplotlib display."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def create_comparison_figure(images, titles, cols=3, figsize=None):
    """
    Create a matplotlib figure comparing multiple images side-by-side.

    Args:
        images: List of images (BGR or grayscale numpy arrays).
        titles: List of titles for each image.
        cols: Number of columns in the grid.
        figsize: Optional figure size tuple.

    Returns:
        matplotlib.figure.Figure: The comparison figure.
    """
    n = len(images)
    rows = (n + cols - 1) // cols

    if figsize is None:
        figsize = (5 * cols, 4 * rows)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (img, title) in enumerate(zip(images, titles)):
        if len(img.shape) == 3:
            axes[i].imshow(bgr_to_rgb(img))
        else:
            axes[i].imshow(img, cmap='gray')
        axes[i].set_title(title, fontsize=10)
        axes[i].axis('off')

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].axis('off')

    fig.tight_layout()
    return fig


def get_image_info(image):
    """
    Get basic information about an image.

    Args:
        image: numpy.ndarray image.

    Returns:
        dict: Image properties (height, width, channels, dtype, size).
    """
    info = {
        'height': image.shape[0],
        'width': image.shape[1],
        'channels': image.shape[2] if len(image.shape) == 3 else 1,
        'dtype': str(image.dtype),
        'size_bytes': image.nbytes,
    }
    return info


def print_image_info(image, label="Image"):
    """Print image information to the console."""
    info = get_image_info(image)
    print(f"  [{label}] {info['width']}x{info['height']}, "
          f"{info['channels']}ch, dtype={info['dtype']}, "
          f"size={info['size_bytes'] / 1024:.1f} KB")


def resize_if_large(image, max_dim=1024):
    """
    Resize image if either dimension exceeds max_dim, preserving aspect ratio.

    Args:
        image: Input image.
        max_dim: Maximum dimension (width or height).

    Returns:
        numpy.ndarray: Resized image (or original if already small enough).
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image

    scale = max_dim / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
