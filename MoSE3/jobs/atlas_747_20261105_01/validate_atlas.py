"""核验 Atlas 视频的完整帧、预测数值和导出视频，不修改预测结果。"""
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np

job = Path("/home/em/szy/MoSE3/jobs/atlas_747_20261105_01")
sys.path.insert(0, "/home/em/szy/MoSE3/repo")
from mose3.utils.video_io import load_video_clip

clip = job / "outputs"
checks = []
metadata = json.loads((job / "input_metadata.json").read_text())
expected_t = metadata["frames"]
expected_fps = metadata["fps"]
source_hash = "d60b766c7811f9d4dcc00cf85414f38f9f7b35ca56ab8a334e1f6a7812b515e2"
with (job / "Atlas-747.mp4").open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == source_hash
checks.append("unchanged_input")
cfg = json.loads((clip / "config.json").read_text())
assert cfg["frame_indices"] == list(range(expected_t))
assert cfg["num_frames"] == expected_t and cfg["fps"] == expected_fps
checks.append("complete_frames_and_original_fps")

with np.load(clip / "predictions.npz", allow_pickle=False) as data:
    images = data["images"]
    t, h, w, channels = images.shape
    assert t == expected_t and channels == 3
    checks.append("prediction_frame_count")
    expected_images, actual_indices, _ = load_video_clip(
        str(job / "Atlas-747.mp4"), num_frames=expected_t,
        start_frame=0, frame_interval=1, frame_indices=list(range(expected_t)),
        max_w=cfg["max_w"], max_h=cfg["max_h"], central_crop=False)
    assert list(actual_indices) == list(range(expected_t))
    assert np.array_equal(images, expected_images)
    assert int(data["query_idx"]) == 0
    del expected_images, images
    checks.append("source_frame_correspondence")
    expected_shapes = {"tracks": (t,h,w,3), "visibility": (t,h,w),
        "rigidity_emb": (t,h,w,16), "se3_quat": (t,h,w,4),
        "se3_trans": (t,h,w,3), "se3_valid": (t,h,w),
        "camera_poses": (t,4,4), "intrinsics": (3,3)}
    for name, shape in expected_shapes.items():
        assert data[name].shape == shape, name
    checks.append("prediction_shapes")
    for name in data.files:
        value = data[name]
        if np.issubdtype(value.dtype, np.floating):
            assert np.isfinite(value).all(), name
        del value
    checks.append("finite_predictions")
    tracks = data["tracks"]
    motion = np.linalg.norm(tracks[-1] - tracks[0], axis=-1)
    assert float(motion.max()) > 0
    visible_counts = np.count_nonzero(data["visibility"] > 0, axis=(1,2))
    valid_se3_counts = np.count_nonzero(data["se3_valid"], axis=(1,2))
    assert np.all(visible_counts > 0)
    assert np.all(valid_se3_counts > 0)
    checks.append("nonempty_motion_and_visibility")
    del tracks

videos = {}
preview_frames = []
for name in ("tracks.mp4", "se3.mp4", "rigidity.mp4"):
    path = clip / name
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), name
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (h, 2*w, 3), name
        if name == "tracks.mp4" and count in (0, t//3, 2*t//3, t-1):
            preview_frames.append(frame)
        count += 1
    cap.release()
    assert count == expected_t and abs(fps-expected_fps) < 0.001, name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    videos[name] = {"frames": count, "fps": fps, "width": 2*w, "height": h,
                   "bytes": path.stat().st_size, "sha256": digest}
    checks.append("decode_" + name)

assert len(preview_frames) == 4
first = preview_frames[0].astype(np.float32)
assert float(np.abs(first[:, :w] - first[:, w:]).mean()) > 0.1
checks.append("tracking_overlay")
preview = np.concatenate((np.concatenate(preview_frames[:2], axis=1),
                          np.concatenate(preview_frames[2:], axis=1)), axis=0)
assert cv2.imwrite(str(clip / "preview.jpg"), preview)
report = {"passed": len(checks), "failed": 0, "checks": checks,
          "input_sha256": source_hash, "source_shape": [expected_t, metadata["height"], metadata["width"], 3],
          "prediction_shape": [t,h,w,channels], "videos": videos,
          "visible_points_per_frame": visible_counts.tolist(),
          "valid_se3_points_per_frame": valid_se3_counts.tolist(),
          "source_commit": "bfd2ab3dbda6b2808473855567137d37cd6413d4",
          "model_revision": "5280ca2ea4c8cf41ac174645fd3aada430af7f40"}
with (clip / "validation.json").open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(report, indent=2))
