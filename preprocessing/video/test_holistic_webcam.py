"""Live MediaPipe Holistic webcam preview (does not save frames or video).

Usage, from the AccessBridge repository root:
    .venv\\Scripts\\python.exe preprocessing\\video\\test_holistic_webcam.py

The webcam image is mirrored before inference and display for a selfie-style
preview. Holistic outputs are normalized back to the person's anatomical
left/right sides before drawing and displaying detection status.
Press Q or Esc in the preview window to quit.
"""

from __future__ import annotations

import sys
import time

import cv2
import mediapipe as mp

from handedness import normalize_holistic_hands


CAMERA_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
WINDOW_TITLE = "AccessBridge - MediaPipe Holistic Webcam Test"


def draw_status(frame, label: str, detected: bool, y: int) -> None:
    """Draw one readable detection indicator on the preview frame."""
    state = "DETECTED" if detected else "NOT DETECTED"
    color = (40, 190, 40) if detected else (30, 30, 220)
    cv2.putText(
        frame,
        f"{label}: {state}",
        (16, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> int:
    # Use the default camera requested for this standalone local preview.
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print(
            "Could not open webcam 0. Check that a camera is connected, not in use, "
            "and permitted in Windows camera privacy settings.",
            file=sys.stderr,
        )
        camera.release()
        return 1

    holistic_api = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    last_frame_time = 0.0
    smoothed_fps = 0.0

    try:
        with holistic_api.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        ) as holistic:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            last_frame_time = time.perf_counter()

            while True:
                success, frame_bgr = camera.read()
                if not success or frame_bgr is None:
                    print("Webcam frame could not be read; stopping preview.", file=sys.stderr)
                    break

                # Mirror before inference for the natural selfie-style preview.
                frame_bgr = cv2.flip(frame_bgr, 1)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = holistic.process(frame_rgb)
                frame_rgb.flags.writeable = True
                anatomical_hands = normalize_holistic_hands(
                    results.left_hand_landmarks,
                    results.right_hand_landmarks,
                    mirrored_input=True,
                )

                # Draw all Holistic pose connections and the two hand skeletons.
                if results.pose_landmarks:
                    drawing.draw_landmarks(
                        frame_bgr,
                        results.pose_landmarks,
                        holistic_api.POSE_CONNECTIONS,
                        landmark_drawing_spec=styles.get_default_pose_landmarks_style(),
                    )
                if anatomical_hands.anatomical_left_hand:
                    drawing.draw_landmarks(
                        frame_bgr,
                        anatomical_hands.anatomical_left_hand,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        styles.get_default_hand_landmarks_style(),
                        styles.get_default_hand_connections_style(),
                    )
                if anatomical_hands.anatomical_right_hand:
                    drawing.draw_landmarks(
                        frame_bgr,
                        anatomical_hands.anatomical_right_hand,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        styles.get_default_hand_landmarks_style(),
                        styles.get_default_hand_connections_style(),
                    )

                now = time.perf_counter()
                elapsed = now - last_frame_time
                last_frame_time = now
                if elapsed > 0:
                    instant_fps = 1.0 / elapsed
                    smoothed_fps = instant_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant_fps

                draw_status(frame_bgr, "Pose", results.pose_landmarks is not None, 32)
                draw_status(frame_bgr, "Anatomical left hand", anatomical_hands.anatomical_left_hand is not None, 62)
                draw_status(frame_bgr, "Anatomical right hand", anatomical_hands.anatomical_right_hand is not None, 92)
                cv2.putText(
                    frame_bgr,
                    f"FPS: {smoothed_fps:.1f}",
                    (16, 126),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame_bgr,
                    "Mirrored preview | Q / Esc to quit",
                    (16, frame_bgr.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(WINDOW_TITLE, frame_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
    except Exception as exc:
        print(f"Webcam/MediaPipe preview stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
