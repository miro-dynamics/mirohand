"""Decode video and run MiroHand on consecutive eight-frame windows."""

import cv2
import numpy as np


def predict_video(engine, video, *, K=None, distortion=None, camera_model="pinhole",
                  max_angle=None, max_frames=None, presence_threshold=None):
    """Return concatenated predictions and per-window metadata."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError('Cannot open input video')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    chunks, windows = [], []
    decoded = 0
    try:
        while True:
            images = []
            for _ in range(8):
                if max_frames is not None and decoded + len(images) >= max_frames:
                    break
                ok, bgr = capture.read()
                if not ok:
                    break
                images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if not images:
                break
            window_K = K[decoded:decoded + len(images)] if K is not None and K.ndim == 3 else K
            end = decoded + len(images)
            window_distortion = distortion[decoded:end] if np.ndim(distortion) == 2 else distortion
            window_angle = max_angle[decoded:end] if np.ndim(max_angle) == 1 else max_angle
            prediction, provenance = engine.predict_clip(np.stack(images), K=window_K,
                distortion=window_distortion, camera_model=camera_model, max_angle=window_angle,
                presence_threshold=presence_threshold)
            windows.append(dict(first_frame=decoded, frame_count=len(images), **provenance))
            decoded += len(images)
            chunks.append(prediction)
    finally:
        capture.release()
    if not decoded:
        raise ValueError('Video contained no decodable frames')
    result = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
    result['frame_index'] = np.arange(decoded)
    provenance = dict(video=str(video), frames=decoded,
        fps=fps if np.isfinite(fps) and fps > 0 else None, windows=windows,
        shape_scope='per_T8_window_per_hand; no cross-window identity or shape aggregation')
    return result, provenance
