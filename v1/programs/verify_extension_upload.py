#!/usr/bin/env python3
"""并行上传期间逐条独立核验正式BMP；不修改图像或上传日志。"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("BC-PC01-C0", "BC-PC01-C1", "BC-PC08-C0", "BC-PC08-C1")
FIRST_FRAME, LAST_FRAME = 201, 870
EXPECTED = {(camera, frame) for camera in CAMERAS for frame in range(FIRST_FRAME, LAST_FRAME + 1)}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON对象包含重复字段：{key}")
        result[key] = value
    return result


def split_complete_records(pending, incoming, start_line):
    """没有换行的尾部只等待；完整行存在解析错误则立即失败。"""
    parts = (pending + incoming).split(b"\n")
    result = []
    for offset, line in enumerate(parts[:-1], 1):
        line_number = start_line + offset
        try:
            row = json.loads(line, object_pairs_hook=unique_object)
        except Exception as error:
            raise ValueError(f"第{line_number}条完整日志行解析失败：{error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"第{line_number}条日志不是JSON对象")
        result.append((line_number, row, line + b"\n"))
    return result, parts[-1]


class AppendOnlyLog:
    def __init__(self, path):
        self.path = path
        self.stream = None
        self.identity = None
        self.pending = b""
        self.line_count = 0
        self.digest = hashlib.sha256()

    def read_records(self):
        if self.stream is None:
            if not self.path.exists():
                return []
            self.stream = self.path.open("rb")
            stat = os.fstat(self.stream.fileno())
            self.identity = stat.st_dev, stat.st_ino
        current = self.path.stat()
        if (current.st_dev, current.st_ino) != self.identity:
            raise RuntimeError(f"上传日志被替换：{self.path}")
        if current.st_size < self.stream.tell():
            raise RuntimeError(f"上传日志被截断：{self.path}")
        incoming = self.stream.read(1024 * 1024)
        records, self.pending = split_complete_records(self.pending, incoming, self.line_count)
        self.line_count += len(records)
        for _, _, raw in records:
            self.digest.update(raw)
        return records

    def settled(self):
        return self.stream is not None and not self.pending and self.stream.tell() == self.path.stat().st_size

    def close(self):
        if self.stream is not None:
            self.stream.close()


def validate_record(row, camera, seen):
    if row.get("camera") != camera:
        raise ValueError(f"日志相机与记录不一致：{camera}")
    frame = row.get("frame")
    if isinstance(frame, bool) or not isinstance(frame, int) or not FIRST_FRAME <= frame <= LAST_FRAME:
        raise ValueError(f"帧号不在{FIRST_FRAME}..{LAST_FRAME}：{frame}")
    key = camera, frame
    if key in seen:
        raise ValueError(f"重复上传记录：{key}")
    filename = f"frame_{frame:06d}.bmp"
    if row.get("filename") != filename:
        raise ValueError(f"原文件名与帧号不一致：{key}")
    size = row.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"源文件大小无效：{key}")
    digest = row.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
        raise ValueError(f"源SHA256格式无效：{key}")
    return key, filename, size, digest.lower()


def verify_file(row, camera, seen):
    key, filename, expected_size, expected_digest = validate_record(row, camera, seen)
    path = ROOT / "inputs" / camera / filename
    started = time.perf_counter()
    if not path.is_file():
        raise FileNotFoundError(f"已发布记录对应的正式BMP不存在：{path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != expected_size:
            raise ValueError(f"文件大小不一致：{path}，源{expected_size}，服务器{before.st_size}")
        while True:
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
        actual_digest = digest.hexdigest()
        if actual_digest != expected_digest:
            raise ValueError(f"SHA256不一致：{path}")
        with Image.open(path) as image:
            image.load()
            image_size, image_mode, image_format = image.size, image.mode, image.format
        if image_size != (4096, 3000) or image_mode != "L" or image_format != "BMP":
            raise ValueError(f"图像格式或尺寸异常：{path}，{image_format}/{image_mode}/{image_size}")
        after = os.fstat(stream.fileno())
        current = path.stat()
        fingerprint = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        if fingerprint(before) != fingerprint(after) or fingerprint(before) != fingerprint(current):
            raise RuntimeError(f"核验期间文件被改动或替换：{path}")
    return {
        "camera": camera, "frame": key[1], "filename": filename,
        "source_bytes": expected_size, "server_bytes": before.st_size,
        "source_sha256": expected_digest, "server_sha256": actual_digest,
        "width": image_size[0], "height": image_size[1], "mode": image_mode,
        "verified_utc": utc_now(), "verify_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds必须大于0")
    journal_path = ROOT / "tmp/extension_input_verified.jsonl"
    summary_path = ROOT / "tmp/extension_input_verified_summary.json"
    if summary_path.exists() or summary_path.is_symlink():
        raise FileExistsError(summary_path)
    logs = {camera: AppendOnlyLog(ROOT / "tmp/upload_201_870" / f"{camera}.jsonl") for camera in CAMERAS}
    started, started_utc = time.perf_counter(), utc_now()
    seen = set()
    counts = Counter()
    total_bytes = 0
    active_seconds = 0.0
    last_progress = started
    print(json.dumps({"event": "started", "pid": os.getpid(), "expected": len(EXPECTED), "started_utc": started_utc}, ensure_ascii=False), flush=True)
    try:
        with journal_path.open("x", encoding="utf-8", buffering=1) as journal:
            while True:
                added = 0
                for camera, log in logs.items():
                    for line_number, row, _ in log.read_records():
                        verified = verify_file(row, camera, seen)
                        verified["upload_log"] = str(log.path)
                        verified["upload_log_line"] = line_number
                        journal.write(json.dumps(verified, ensure_ascii=False, separators=(",", ":")) + "\n")
                        journal.flush()
                        key = camera, verified["frame"]
                        seen.add(key)
                        counts[camera] += 1
                        total_bytes += verified["server_bytes"]
                        active_seconds += verified["verify_seconds"]
                        added += 1
                        if len(seen) % 50 == 0:
                            os.fsync(journal.fileno())
                now = time.perf_counter()
                if added or now - last_progress >= 60:
                    print(json.dumps({
                        "event": "progress", "verified": len(seen), "expected": len(EXPECTED),
                        "by_camera": dict(counts), "wall_seconds": now - started,
                        "pending_tail_bytes": {c: len(log.pending) for c, log in logs.items()},
                    }, ensure_ascii=False), flush=True)
                    last_progress = now
                if seen == EXPECTED and all(log.settled() for log in logs.values()):
                    # 再读取一轮，发现完整的重复行或异常行必须失败，不能忽略尾部。
                    extra = False
                    for camera, log in logs.items():
                        rows = log.read_records()
                        if rows:
                            for _, row, _ in rows:
                                validate_record(row, camera, seen)
                            extra = True
                    if not extra and all(log.settled() for log in logs.values()):
                        break
                if not added:
                    time.sleep(args.poll_seconds)
            journal.flush()
            os.fsync(journal.fileno())
        summary = {
            "complete": True, "verified_count": len(seen), "expected_count": len(EXPECTED),
            "frame_first": FIRST_FRAME, "frame_last": LAST_FRAME,
            "by_camera": {camera: counts[camera] for camera in CAMERAS},
            "verified_bytes": total_bytes, "started_utc": started_utc, "finished_utc": utc_now(),
            "wall_seconds": time.perf_counter() - started,
            "wall_seconds_scope": "含等待上传记录发布的时间",
            "active_verification_seconds": active_seconds,
            "verification_scope": "源日志SHA256/字节数与服务器正式BMP独立比对，解码并核对4096×3000灰度图",
            "journal": str(journal_path),
            "upload_logs": {
                camera: {"path": str(log.path), "complete_lines": log.line_count,
                         "consumed_bytes": log.stream.tell(), "sha256_consumed_complete_bytes": log.digest.hexdigest()}
                for camera, log in logs.items()
            },
        }
        with summary_path.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps({"event": "complete", "summary": str(summary_path), "verified": len(seen)}, ensure_ascii=False), flush=True)
    except Exception as error:
        print(json.dumps({
            "event": "failed", "verified": len(seen), "expected": len(EXPECTED),
            "by_camera": dict(counts), "error_type": type(error).__name__, "error": str(error),
            "wall_seconds": time.perf_counter() - started,
        }, ensure_ascii=False), flush=True)
        raise
    finally:
        for log in logs.values():
            log.close()


if __name__ == "__main__":
    main()
