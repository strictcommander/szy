"""保留原音轨，核验最终可播放视频；只创建新的交付文件。"""
import hashlib
import json
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg

job = Path("/home/em/szy/MoSE3/jobs/atlas_747_20261105_01")
clip = job / "outputs"
source = job / "Atlas-747.mp4"
target = clip / "Atlas-747_tracks.mp4"
assert not target.exists()
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
                "-i", str(clip / "tracks.mp4"), "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                "-movflags", "+faststart", str(target)], check=True)

def packet_hash(path, stream):
    result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", stream, "-c", "copy",
        "-f", "hash", "-hash", "sha256", "-"], capture_output=True, text=True, check=True)
    return result.stdout.strip()

def audio_timeline(path):
    # 同时比对解码音频的时间戳、时长和采样内容。
    result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", "0:a:0", "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True)
    lines = [line for line in result.stdout.splitlines()
             if line.startswith("#tb") or (line and not line.startswith("#"))]
    assert len(lines) > 1
    return lines

assert packet_hash(source, "0:a:0") == packet_hash(target, "0:a:0")
assert packet_hash(clip / "tracks.mp4", "0:v:0") == packet_hash(target, "0:v:0")
assert audio_timeline(source) == audio_timeline(target)
validation = json.loads((clip / "validation.json").read_text())
expected = validation["videos"]["tracks.mp4"]
cap = cv2.VideoCapture(str(target))
assert cap.isOpened()
fps = cap.get(cv2.CAP_PROP_FPS)
count = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    assert frame.shape == (expected["height"], expected["width"], 3)
    count += 1
cap.release()
assert count == expected["frames"] and abs(fps - expected["fps"]) < 0.001
with target.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
report = {"file": target.name, "bytes": target.stat().st_size, "sha256": digest,
          "frames": count, "fps": fps, "original_audio_preserved": True,
          "visualization": {"stride": 16, "edge_rtol": 0, "trail": 12},
          "passed": validation["passed"] + 4, "failed": 0,
          "additional_checks": ["original_audio_packets", "unchanged_visualization_packets", "audio_timeline", "decode_delivery"]}
with (clip / "delivery.json").open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(report, indent=2))
