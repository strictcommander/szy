"""验证官方示例的数值结果和导出视频，不改动预测值。"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

root = Path("/home/em/szy/MoSE3")
clip = root / "outputs" / "spin"
checks = []

with np.load(clip / "predictions.npz", allow_pickle=False) as data:
    images = data["images"]
    t, h, w, channels = images.shape
    assert t == 40 and channels == 3
    checks.append("official_frame_count")
    assert data["tracks"].shape == (t, h, w, 3)
    assert data["visibility"].shape == (t, h, w)
    checks.append("dense_track_shapes")
    for name in data.files:
        value = data[name]
        if np.issubdtype(value.dtype, np.floating):
            assert np.isfinite(value).all(), f"预测出现非有限值: {name}"
    checks.append("finite_predictions")
    tracks = data["tracks"]
    motion = np.linalg.norm(tracks[-1] - tracks[0], axis=-1)
    assert float(motion.max()) > 0
    assert np.count_nonzero(data["visibility"] > 0) > 0
    checks.append("nonempty_motion_and_visibility")
    del tracks

videos = {}
preview_frames = []
for name in ("tracks.mp4", "se3.mp4", "rigidity.mp4"):
    path = clip / name
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"视频无法打开: {name}"
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (h, 2 * w, 3), f"视频尺寸不正确: {name}"
        if name == "tracks.mp4" and count in (0, 13, 26, 39):
            preview_frames.append(frame)
        count += 1
    cap.release()
    assert count == t and abs(fps - 8) < 0.01, f"视频帧数或帧率不正确: {name}"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    videos[name] = {"frames": count, "fps": fps, "width": 2 * w, "height": h,
                    "bytes": path.stat().st_size, "sha256": digest}
    checks.append("decode_" + name)

assert len(preview_frames) == 4
first = preview_frames[0].astype(np.float32)
assert float(np.abs(first[:, :w] - first[:, w:]).mean()) > 0.1
checks.append("visible_tracking_overlay")
preview = np.concatenate((np.concatenate(preview_frames[:2], axis=1),
                          np.concatenate(preview_frames[2:], axis=1)), axis=0)
assert cv2.imwrite(str(clip / "preview.jpg"), preview)
report = {"passed": len(checks), "failed": 0, "checks": checks,
          "input_shape": [t, h, w, channels], "videos": videos,
          "source_commit": (root / "logs" / "source_commit.txt").read_text().strip(),
          "model_revision": "5280ca2ea4c8cf41ac174645fd3aada430af7f40"}
(clip / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
