"""复查现有 MoSE3 环境，所有输出保存在本次检查目录。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import time

root = Path("/home/em/szy/MoSE3")
job = Path(__file__).resolve().parent
repo = root / "repo"
checks = []
details = {}
started = time.time()

def passed(name):
    checks.append(name)
    print("[通过] " + name, flush=True)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def run_step(name, command):
    with (job / (name + ".log")).open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=repo, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
        if code:
            raise RuntimeError(f"{name} 失败，退出码 {code}")

try:
    assert root.resolve() == root and job.is_relative_to(root)
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        mount = fields[4]
        if "rw" in fields[5].split(","):
            mounts.append(mount)
            assert mount == str(root) or mount.startswith(str(root) + "/") or mount == "/proc" or mount.startswith("/proc/") or mount == "/dev" or mount.startswith("/dev/"), mount
    assert os.statvfs("/").f_flag & os.ST_RDONLY
    assert not os.statvfs(root).f_flag & os.ST_RDONLY
    for key in ("TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR"):
        assert Path(os.environ[key]).resolve().is_relative_to(root), key
    details["writable_mounts"] = mounts
    passed("filesystem_isolation")

    git_env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, env=git_env, text=True)
    assert not status, status
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=git_env, text=True).strip()
    assert commit == "bfd2ab3dbda6b2808473855567137d37cd6413d4"
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo, env=git_env).decode().split("\0")
    source_hashes = {name: sha(repo / name) for name in tracked if name and (repo / name).is_file()}
    details["source_commit"] = commit
    passed("source_integrity")

    weight_hash = sha(root / "weights/model.safetensors")
    assert weight_hash == "fcbd51ff01c2bc2f76ca9db3037e0a4055f6bc5ea202a5e1a9f57a91107d183c"
    details["weight_sha256"] = weight_hash
    passed("weight_integrity")

    gpu_probe = """import json,sys,pathlib,torch
from torch.nn.attention import SDPBackend,sdpa_kernel
assert pathlib.Path(torch.__file__).resolve().is_relative_to(pathlib.Path('/home/em/szy/MoSE3/.venv'))
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
q=torch.randn(1,2,128,64,device='cuda',dtype=torch.bfloat16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    y=torch.nn.functional.scaled_dot_product_attention(q,q,q)
torch.cuda.synchronize()
assert torch.isfinite(y).all()
print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,'torch_file':torch.__file__,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda}))"""
    run_step("gpu_probe", [sys.executable, "-B", "-u", "-c", gpu_probe])
    passed("gpu_bfloat16_flash_attention")

    raw = json.loads((repo / "examples/demo.json").read_text())[0]
    assert raw["video_path"] == "examples/spin.mp4" and raw["num_frames"] == 40
    cfg = dict(raw, video_path=str(repo / raw["video_path"]), output_dir=str(job / "outputs"))
    with (job / "demo.json").open("x", encoding="utf-8") as stream:
        json.dump([cfg], stream, indent=2)
    run_step("inference", [sys.executable, "-B", "-u", "inference.py",
             "--ckpt", str(root / "weights"), "--json", str(job / "demo.json")])
    passed("official_demo_inference")

    import numpy as np
    import cv2
    sys.path.insert(0, str(repo))
    from mose3.utils.video_io import load_video_clip
    clip = job / "outputs"
    resolved = json.loads((clip / "config.json").read_text())
    with np.load(clip / "predictions.npz", allow_pickle=False) as data:
        images = data["images"]
        t,h,w,c = images.shape
        assert t == 40 and c == 3 and data["tracks"].shape == (t,h,w,3)
        assert data["visibility"].shape == (t,h,w) and data["se3_valid"].shape == (t,h,w)
        assert data["camera_poses"].shape == (t,4,4) and data["intrinsics"].shape == (3,3)
        passed("prediction_shapes")
        for name in data.files:
            value = data[name]
            if np.issubdtype(value.dtype, np.floating):
                assert np.isfinite(value).all(), name
            del value
        passed("finite_predictions")
        visibility = np.count_nonzero(data["visibility"] > 0, axis=(1,2))
        valid = np.count_nonzero(data["se3_valid"], axis=(1,2))
        tracks = data["tracks"]
        assert np.all(visibility > 0) and np.all(valid > 0)
        assert np.max(np.linalg.norm(tracks[-1] - tracks[0], axis=-1)) > 0
        details["minimum_visible_points"] = int(visibility.min())
        details["minimum_valid_se3_points"] = int(valid.min())
        passed("valid_motion_and_visibility")
        source_frames, indices, _ = load_video_clip(
            cfg["video_path"], num_frames=40, start_frame=0, frame_interval=0,
            max_w=resolved["max_w"], max_h=resolved["max_h"], central_crop=False)
        assert np.array_equal(images, source_frames)
        assert resolved["frame_indices"] == [int(i) for i in indices]
        passed("source_frame_correspondence")
        del source_frames, images, tracks

    run_step("visualization", [sys.executable, "-B", "-u", "visualize.py", "--clip", str(clip)])
    passed("official_visualization")
    samples = []
    videos = {}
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
            assert frame.shape == (h,2*w,3), name
            if name == "tracks.mp4" and count in (0,13,26,39):
                samples.append(frame)
            count += 1
        cap.release()
        assert count == 40 and abs(fps-resolved["fps"]) < 0.001, name
        videos[name] = {"frames":count,"fps":fps,"bytes":path.stat().st_size,"sha256":sha(path)}
        passed("decode_" + name)
    assert len(samples) == 4
    assert np.abs(samples[0][:,:w].astype(float)-samples[0][:,w:].astype(float)).mean() > 0.1
    preview = np.concatenate([np.concatenate(samples[:2],axis=1), np.concatenate(samples[2:],axis=1)],axis=0)
    assert cv2.imwrite(str(job / "preview.jpg"), preview)
    passed("tracking_overlay")

    assert {name:sha(repo/name) for name in source_hashes} == source_hashes
    assert not subprocess.check_output(["git","status","--porcelain"],cwd=repo,env=git_env,text=True)
    passed("source_unchanged")
    details["videos"] = videos
    report = {"passed":len(checks),"failed":0,"checks":checks,"details":details,
              "elapsed_seconds":round(time.time()-started,2),"job":str(job)}
    with (job / "validation.json").open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps({"passed":len(checks),"failed":0,"job":str(job),"videos":videos}),flush=True)
except Exception:
    report = {"passed":len(checks),"failed":1,"checks":checks,"error":traceback.format_exc()}
    with (job / "failure.json").open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2)
    raise
