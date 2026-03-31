"""
Face detection using Haar Cascade classifiers.

Covers: Face detection, eye detection, multi-scale detection.
"""

import cv2
import os
import numpy as np
from src.utils import save_image, save_plot, create_comparison_figure


def get_cascade_path(cascade_name):
    """Get the full path to an OpenCV Haar cascade XML file."""
    cascade_dir = os.path.join(os.path.dirname(cv2.__file__), 'data')
    cascade_file = os.path.join(cascade_dir, cascade_name)
    if not os.path.exists(cascade_file):
        raise FileNotFoundError(
            f"Cascade file not found: {cascade_file}\n"
            f"Make sure opencv-python is installed correctly."
        )
    return cascade_file


def detect_faces(image, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
    """
    Detect faces in an image using Haar Cascade classifier.

    The Haar cascade approach uses a trained classifier with Haar-like features
    to detect face patterns at multiple scales.

    Args:
        image: Input BGR image.
        scale_factor: Scale reduction factor at each level.
        min_neighbors: Minimum neighbor detections to keep a candidate.
        min_size: Minimum face size to detect.

    Returns:
        tuple: (result_image, face_rectangles)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # Improve contrast for detection

    cascade_path = get_cascade_path('haarcascade_frontalface_default.xml')
    face_cascade = cv2.CascadeClassifier(cascade_path)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    result = image.copy()
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # Add label
        cv2.putText(result, 'Face', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    print(f"  Detected {len(faces)} face(s)")
    return result, faces


def detect_eyes(image, faces=None):
    """
    Detect eyes within detected face regions.

    Restricts eye detection to face ROIs for better accuracy and speed.

    Args:
        image: Input BGR image.
        faces: Optional pre-detected face rectangles.

    Returns:
        tuple: (result_image, eye_rectangles)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result = image.copy()

    eye_cascade = cv2.CascadeClassifier(
        get_cascade_path('haarcascade_eye.xml')
    )

    if faces is None:
        _, faces = detect_faces(image)

    all_eyes = []
    for (x, y, w, h) in faces:
        # Only search for eyes within the face region
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = result[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )

        for (ex, ey, ew, eh) in eyes:
            center = (ex + ew // 2, ey + eh // 2)
            radius = max(ew, eh) // 2
            cv2.circle(roi_color, center, radius, (255, 0, 0), 2)
            all_eyes.append((x + ex, y + ey, ew, eh))

        # Draw face rectangle too
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

    print(f"  Detected {len(all_eyes)} eye(s)")
    return result, all_eyes


def detect_faces_with_parameters(image):
    """
    Demonstrate face detection with different parameter settings.

    Returns:
        dict: Parameter combination -> result image.
    """
    results = {}
    params = [
        {'scale_factor': 1.05, 'min_neighbors': 3, 'label': 'Sensitive (1.05, 3)'},
        {'scale_factor': 1.1, 'min_neighbors': 5, 'label': 'Default (1.1, 5)'},
        {'scale_factor': 1.3, 'min_neighbors': 7, 'label': 'Strict (1.3, 7)'},
    ]

    for p in params:
        result, faces = detect_faces(
            image,
            scale_factor=p['scale_factor'],
            min_neighbors=p['min_neighbors']
        )
        results[p['label']] = result
        print(f"    {p['label']}: {len(faces)} detections")

    return results


def run_face_detection_pipeline(image, output_prefix="face"):
    """
    Run face and eye detection pipeline.

    Args:
        image: Input BGR image.
        output_prefix: Prefix for output filenames.

    Returns:
        dict: Detection results.
    """
    print("\n=== Face Detection (Haar Cascade) ===")

    results = {}

    # Basic face detection
    face_result, faces = detect_faces(image)
    results['faces'] = face_result
    save_image(face_result, f"{output_prefix}_faces.jpg", subdir="face_detection")

    # Eye detection
    eyes_result, eyes = detect_eyes(image, faces)
    results['faces_and_eyes'] = eyes_result
    save_image(eyes_result, f"{output_prefix}_eyes.jpg", subdir="face_detection")

    # Parameter comparison
    param_results = detect_faces_with_parameters(image)
    for label, img in param_results.items():
        safe_label = label.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '').replace('.', '')
        save_image(img, f"{output_prefix}_{safe_label}.jpg", subdir="face_detection")
    results.update(param_results)

    # Comparison figure
    fig = create_comparison_figure(
        [image, face_result, eyes_result],
        ['Original', 'Face Detection', 'Face + Eye Detection'],
        cols=3
    )
    save_plot(fig, f"{output_prefix}_comparison.png", subdir="face_detection")

    print(f"  Face detection pipeline complete.")
    return results
