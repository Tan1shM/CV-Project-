"""
Feature detection and matching using ORB.

Covers: ORB keypoint detection, descriptor computation,
Brute-Force matching, good match filtering.
"""

import cv2
import numpy as np
from src.utils import save_image, save_plot, create_comparison_figure


def detect_orb_features(image, n_features=500):
    """
    Detect ORB (Oriented FAST and Rotated BRIEF) keypoints and descriptors.

    ORB is a fast, efficient alternative to SIFT/SURF that is free to use.

    Args:
        image: Input image (BGR or grayscale).
        n_features: Maximum number of features to detect.

    Returns:
        tuple: (keypoints, descriptors, visualization_image)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Create ORB detector
    orb = cv2.ORB_create(nfeatures=n_features)

    # Detect keypoints and compute descriptors
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    # Draw keypoints on image
    vis = cv2.drawKeypoints(image, keypoints, None,
                            color=(0, 255, 0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    print(f"  ORB: {len(keypoints)} keypoints detected")
    return keypoints, descriptors, vis


def match_features_bf(desc1, desc2, match_type='hamming'):
    """
    Match features using Brute-Force matcher.

    Args:
        desc1: Descriptors from image 1.
        desc2: Descriptors from image 2.
        match_type: 'hamming' for binary descriptors (ORB),
                    'l2' for float descriptors (SIFT).

    Returns:
        list: Sorted list of DMatch objects.
    """
    if desc1 is None or desc2 is None:
        print("  Warning: No descriptors available for matching.")
        return []

    norm_type = cv2.NORM_HAMMING if match_type == 'hamming' else cv2.NORM_L2
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(desc1, desc2)

    # Sort by distance (lower = better match)
    matches = sorted(matches, key=lambda x: x.distance)
    print(f"  Brute-Force: {len(matches)} matches found")
    return matches


def match_features_knn(desc1, desc2, match_type='hamming', ratio_thresh=0.75):
    """
    Match features using KNN matching with Lowe's ratio test.

    Lowe's ratio test keeps only matches where the best match is
    significantly better than the second-best match, reducing false positives.

    Args:
        desc1: Descriptors from image 1.
        desc2: Descriptors from image 2.
        match_type: 'hamming' or 'l2'.
        ratio_thresh: Ratio threshold for Lowe's test.

    Returns:
        list: Good matches after ratio test.
    """
    if desc1 is None or desc2 is None:
        print("  Warning: No descriptors available for matching.")
        return []

    norm_type = cv2.NORM_HAMMING if match_type == 'hamming' else cv2.NORM_L2
    bf = cv2.BFMatcher(norm_type)
    knn_matches = bf.knnMatch(desc1, desc2, k=2)

    # Apply Lowe's ratio test
    good_matches = []
    for m_n in knn_matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    print(f"  KNN + Ratio Test: {len(good_matches)} good matches "
          f"(from {len(knn_matches)} total)")
    return good_matches


def draw_matches(image1, kp1, image2, kp2, matches, max_display=50):
    """
    Draw feature matches between two images.

    Args:
        image1: First image.
        kp1: Keypoints of first image.
        image2: Second image.
        kp2: Keypoints of second image.
        matches: List of DMatch objects.
        max_display: Maximum number of matches to draw.

    Returns:
        numpy.ndarray: Visualization of matches.
    """
    result = cv2.drawMatches(
        image1, kp1, image2, kp2,
        matches[:max_display], None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    return result


def run_feature_pipeline(image1, image2=None, output_prefix="features"):
    """
    Run feature detection and matching pipeline.

    If two images are provided, performs matching between them.
    Otherwise, detects and visualizes features on the single image.

    Args:
        image1: First input image.
        image2: Optional second image for matching.
        output_prefix: Prefix for output filenames.

    Returns:
        dict: Results including keypoints, descriptors, and visualizations.
    """
    print("\n=== Feature Detection & Matching ===")

    results = {}

    # Detect features in image 1
    kp1, desc1, vis1 = detect_orb_features(image1)
    results['keypoints_1'] = vis1
    save_image(vis1, f"{output_prefix}_keypoints_1.jpg", subdir="features")

    if image2 is not None:
        # Detect features in image 2
        kp2, desc2, vis2 = detect_orb_features(image2)
        results['keypoints_2'] = vis2
        save_image(vis2, f"{output_prefix}_keypoints_2.jpg", subdir="features")

        # Brute-Force matching
        bf_matches = match_features_bf(desc1, desc2)
        if bf_matches:
            match_vis = draw_matches(image1, kp1, image2, kp2, bf_matches)
            results['bf_matches'] = match_vis
            save_image(match_vis, f"{output_prefix}_bf_matches.jpg", subdir="features")

        # KNN matching with ratio test
        knn_matches = match_features_knn(desc1, desc2)
        if knn_matches:
            knn_vis = draw_matches(image1, kp1, image2, kp2, knn_matches)
            results['knn_matches'] = knn_vis
            save_image(knn_vis, f"{output_prefix}_knn_matches.jpg", subdir="features")
    else:
        # For single image, also detect with different feature counts
        _, _, vis_200 = detect_orb_features(image1, 200)
        _, _, vis_1000 = detect_orb_features(image1, 1000)
        results['keypoints_200'] = vis_200
        results['keypoints_1000'] = vis_1000

        fig = create_comparison_figure(
            [vis_200, vis1, vis_1000],
            ['200 Features', '500 Features', '1000 Features'],
            cols=3
        )
        save_plot(fig, f"{output_prefix}_comparison.png", subdir="features")

    print(f"  Feature detection complete.")
    return results
