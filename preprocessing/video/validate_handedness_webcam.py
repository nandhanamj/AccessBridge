"""Compare Holistic hand-side outputs for original and mirrored webcam frames.

Run from the AccessBridge repository root:
    .venv\Scripts\python.exe preprocessing\video\validate_handedness_webcam.py

This is a live visual diagnostic. It does not save webcam frames or video.
"""

from __future__ import annotations

import sys
from typing import Any

import cv2
import mediapipe as mp

from handedness import normalize_holistic_hands


CAMERA_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
WINDOWS = {
    "original": "AccessBridge - Original Unmirrored Inference",
    "mirrored": "AccessBridge - Mirrored Inference",
}


def status_text(landmarks: Any | None) -> str:
    return "DETECTED" if landmarks is not None else "NOT DETECTED"


def draw_text_panel(image: Any, lines: list[str]) -> Any:
    """Draw a high-contrast diagnostic panel on the displayed image."""
    panel_height = min(176, 24 + len(lines) * 23)
    cv2.rectangle(image, (0, 0), (image.shape[1], panel_height), (20, 20, 20), -1)
    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line[:105],
            (10, 23 + index * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return image


def draw_detections(image: Any, results: Any, holistic_api: Any, drawing: Any, styles: Any) -> Any:
    """Draw pose plus raw Holistic hand outputs with distinct colors."""
    if results is None:
        return image
    if results.pose_landmarks:
        drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            holistic_api.POSE_CONNECTIONS,
            landmark_drawing_spec=styles.get_default_pose_landmarks_style(),
        )

    hands_api = mp.solutions.hands
    for landmarks, color in (
        (results.left_hand_landmarks, (0, 220, 80)),
        (results.right_hand_landmarks, (255, 100, 220)),
    ):
        if landmarks:
            landmark_style = drawing.DrawingSpec(color=color, thickness=2, circle_radius=2)
            connection_style = drawing.DrawingSpec(color=color, thickness=2)
            drawing.draw_landmarks(
                image,
                landmarks,
                hands_api.HAND_CONNECTIONS,
                landmark_drawing_spec=landmark_style,
                connection_drawing_spec=connection_style,
            )
    return image


def display_lines(path_name: str, mirrored: bool, results: Any, test_hand: str, error: str | None) -> list[str]:
    raw_left = results.left_hand_landmarks if results is not None else None
    raw_right = results.right_hand_landmarks if results is not None else None
    anatomical = normalize_holistic_hands(raw_left, raw_right, mirrored_input=mirrored)
    path_description = "MIRRORED INPUT" if mirrored else "ORIGINAL / UNMIRRORED INPUT"
    instruction = {
        "left": "RAISE ONLY YOUR ANATOMICAL LEFT HAND",
        "right": "RAISE ONLY YOUR ANATOMICAL RIGHT HAND",
        "idle": "LOWER BOTH HANDS (idle)",
    }[test_hand]
    lines = [
        f"PATH: {path_name} | {path_description}",
        f"TEST: {instruction}  [L=left, R=right, 0=idle]",
        f"Raw Holistic left: {status_text(raw_left)}",
        f"Raw Holistic right: {status_text(raw_right)}",
        f"Normalized anatomical LEFT: {status_text(anatomical.anatomical_left_hand)}",
        f"Normalized anatomical RIGHT: {status_text(anatomical.anatomical_right_hand)}",
        "If paths disagree, repeat: detection/tracking can be intermittent.",
    ]
    if error:
        lines.append(f"INFERENCE ERROR: {error}")
    return lines


def infer(holistic: Any, frame_bgr: Any) -> tuple[Any | None, str | None]:
    """Run one independent Holistic instance on a BGR frame."""
    try:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        return holistic.process(frame_rgb), None
    except Exception as exc:  # Keep the second inference path available for comparison.
        return None, f"{type(exc).__name__}: {exc}"


def main() -> int:
    if mp.__version__ != "0.10.21":
        print(
            f"Expected MediaPipe 0.10.21; found {mp.__version__}. "
            "The legacy Solutions API is required for this diagnostic.",
            file=sys.stderr,
        )

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print(
            "Could not open webcam 0. Check that it is connected, not in use, "
            "and permitted in Windows camera privacy settings.",
            file=sys.stderr,
        )
        camera.release()
        return 1

    holistic_api = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    test_hand = "left"
    exit_code = 0

    try:
        # Independent instances prevent temporal state from one orientation
        # influencing tracking in the other orientation.
        with holistic_api.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        ) as original_holistic, holistic_api.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        ) as mirrored_holistic:
            cv2.namedWindow(WINDOWS["original"], cv2.WINDOW_NORMAL)
            cv2.namedWindow(WINDOWS["mirrored"], cv2.WINDOW_NORMAL)
            print(f"MediaPipe {mp.__version__}; press L, R, or 0 to select a one-hand test; Q/Esc exits.")

            while True:
                ok, raw_bgr = camera.read()
                if not ok or raw_bgr is None:
                    print("Webcam frame could not be read; stopping validation.", file=sys.stderr)
                    exit_code = 1
                    break

                mirrored_bgr = cv2.flip(raw_bgr, 1)
                original_results, original_error = infer(original_holistic, raw_bgr)
                mirrored_results, mirrored_error = infer(mirrored_holistic, mirrored_bgr)

                original_view = draw_detections(raw_bgr.copy(), original_results, holistic_api, drawing, styles)
                mirrored_view = draw_detections(mirrored_bgr.copy(), mirrored_results, holistic_api, drawing, styles)
                draw_text_panel(
                    original_view,
                    display_lines("A", False, original_results, test_hand, original_error),
                )
                draw_text_panel(
                    mirrored_view,
                    display_lines("B", True, mirrored_results, test_hand, mirrored_error),
                )

                cv2.imshow(WINDOWS["original"], original_view)
                cv2.imshow(WINDOWS["mirrored"], mirrored_view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("l"), ord("L")):
                    test_hand = "left"
                elif key in (ord("r"), ord("R")):
                    test_hand = "right"
                elif key == ord("0"):
                    test_hand = "idle"
    except Exception as exc:
        print(f"Handedness validation stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(
        "Compare repeated one-hand trials in both windows. If the two paths "
        "disagree or detections flicker, treat the mapping as inconclusive; "
        "Holistic detection can fail, and mirrored input changes image orientation."
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
