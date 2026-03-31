"""
Image stitching (panorama creation).

Covers: Feature-based image alignment, homography estimation,
image warping and blending.
"""

import cv2
import numpy as np
from src.utils import save_image, save_plot, create_comparison_figure


def stitch_images(images):
    """
    Stitch multiple images into a panorama using OpenCV's Stitcher.

    Args:
        images: List of BGR images to stitch.

    Returns:
        tuple: (status, panorama_image)
    """
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(images)

    status_messages = {
        cv2.Stitcher_OK: "Success",
        cv2.Stitcher_ERR_NEED_MORE_IMGS: "Need more images",
        cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "Homography estimation failed",
        cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "Camera params adjustment failed",
    }

    msg = status_messages.get(status, "Unknown error")
    print(f"  Stitching status: {msg}")
    return status, panorama


def stitch_manual(image1, image2):
    """
    Manual image stitching using ORB features and homography.

    Steps:
    1. Detect ORB features in both images
    2. Match features using BFMatcher
    3. Estimate homography using RANSAC
    4. Warp and blend images
    """
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1000)
    kp1, desc1 = orb.detectAndCompute(gray1, None)
    kp2, desc2 = orb.detectAndCompute(gray2, None)

    if desc1 is None or desc2 is None:
        print("  Error: Could not compute descriptors.")
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(desc1, desc2, k=2)

    # Lowe's ratio test
    good = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < 0.75 * n.distance:
                good.append(m)

    print(f"  Manual stitch: {len(good)} good matches")

    if len(good) < 10:
        print("  Error: Not enough matches for stitching.")
        return None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        print("  Error: Homography estimation failed.")
        return None

    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    result = cv2.warpPerspective(image1, H, (w1 + w2, max(h1, h2)))
    result[0:h2, 0:w2] = image2

    # Crop black borders
    gray_result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_result, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        result = result[y:y+h, x:x+w]

    return result


def run_panorama_pipeline(images, output_prefix="panorama"):
    """
    Run panorama stitching pipeline.

    Args:
        images: List of BGR images.
        output_prefix: Prefix for output filenames.
    """
    print("\n=== Image Stitching (Panorama) ===")

    if len(images) < 2:
        print("  Need at least 2 images for stitching. Skipping.")
        return

    # Try OpenCV Stitcher
    status, panorama = stitch_images(images)
    if status == cv2.Stitcher_OK and panorama is not None:
        save_image(panorama, f"{output_prefix}_stitcher.jpg", subdir="panorama")

    # Try manual stitching with first two images
    manual_result = stitch_manual(images[0], images[1])
    if manual_result is not None:
        save_image(manual_result, f"{output_prefix}_manual.jpg", subdir="panorama")

    # Save input images for reference
    for i, img in enumerate(images):
        save_image(img, f"{output_prefix}_input_{i}.jpg", subdir="panorama")

    print(f"  Panorama pipeline complete.")
