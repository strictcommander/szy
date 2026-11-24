"""用 MoSE3 预测的整块标记区域关联独立白点测量，不吸附最近圆心。"""
from __future__ import annotations

import math
import cv2
import numpy as np


CONFIG = {
    "query_boundary_points": 16,
    "minimum_mutual_area_overlap": 0.25,
    "maximum_boundary_affine_residual": 0.35,
    "minimum_visible_boundary_fraction": 0.5,
    "maximum_competitor_overlap_ratio": 0.80,
    "seed_minimum_mutual_area_overlap": 0.50,
    "calibration_status": "统一的实验参数；尚未由独立真实标注校准",
}


def ellipse_polygon(marker, count=64):
    """轴的顺序与 OpenCV 椭圆角度配套，禁止先对两根轴排序。"""
    center = np.asarray(marker["center_top"], dtype=np.float64)
    axes = np.asarray(marker["ellipse_axes_px"], dtype=np.float64)
    angle = math.radians(float(marker["ellipse_angle_degrees"]))
    if center.shape != (2,) or axes.shape != (2,):
        raise ValueError("椭圆参数维数错误")
    if not np.isfinite(np.r_[center, axes, angle]).all() or np.min(axes) <= 0:
        raise ValueError("椭圆参数非有限或退化")
    theta = np.arange(count, dtype=np.float64) * (2 * math.pi / count)
    points = np.column_stack([np.cos(theta), np.sin(theta)]) * (axes / 2)
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    return points @ rotation.T + center


def reference_queries(marker):
    return np.vstack([marker["center_top"], ellipse_polygon(marker, CONFIG["query_boundary_points"])])


def _hull(points):
    array = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(array) < 3 or not np.isfinite(array).all():
        return None, 0.0
    polygon = cv2.convexHull(array)
    return polygon, float(abs(cv2.contourArea(polygon)))


def mutual_overlap(left, right):
    """交集占两个区域中较大者的比例，避免一个很大区域包住小亮斑便通过。"""
    a, area_a = _hull(left)
    b, area_b = _hull(right)
    if min(area_a, area_b) <= 1e-8:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    return float(np.clip(intersection / max(area_a, area_b), 0.0, 1.0))


def boundary_self_intersects(points):
    """椭圆的投影边界不应自交；不能先取凸包而掩盖模型的折叠对应。"""
    points = np.asarray(points, dtype=np.float64)
    count = len(points)

    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue
            c, d = points[j], points[(j + 1) % count]
            if cross(b - a, c - a) * cross(b - a, d - a) < 0 and cross(d - c, a - c) * cross(d - c, b - c) < 0:
                return True
    return False


def seed_marker(detection):
    """只把本帧独立几何身份映射到本帧新候选，不导入历史坐标。"""
    identity = detection["identity"]
    if not identity.get("ok"):
        return None
    measured = identity.get("marker")
    if measured is None:
        raise ValueError("独立身份记录缺少其原图标记测量")
    region = ellipse_polygon(measured)
    choices = [item for item in detection["markers"]
               if mutual_overlap(region, ellipse_polygon(item)) >= CONFIG["seed_minimum_mutual_area_overlap"]]
    return choices[0] if len(choices) == 1 else None


def associate(detection, prediction):
    """一块预测标记只允许关联一个独立白点；所有合格解释都参与歧义判断。"""
    points = np.asarray(prediction["point_tracks_top"], dtype=np.float64)
    scores = np.asarray(prediction["point_visibility_logits"], dtype=np.float64)
    expected_count = CONFIG["query_boundary_points"] + 1
    if points.shape != (expected_count, 2) or scores.shape != (expected_count,):
        raise ValueError("MoSE3 标记区域采样格式不符")
    if not np.isfinite(points).all() or not np.isfinite(scores).all():
        raise ValueError("MoSE3 标记区域输出非有限")
    ring = points[1:]
    theta = np.arange(len(ring)) * (2 * math.pi / len(ring))
    design = np.column_stack([np.ones(len(ring)), np.cos(theta), np.sin(theta)])
    affine, _, rank, _ = np.linalg.lstsq(design, ring, rcond=None)
    size = float(np.sqrt(np.mean(np.sum((ring - ring.mean(axis=0)) ** 2, axis=1))))
    residual = float(np.sqrt(np.mean(np.sum((ring - design @ affine) ** 2, axis=1))))
    _, area = _hull(ring)
    diagnostic = dict(candidate_id=None, candidates=[], predicted_area_px2=area,
                      boundary_affine_residual=residual / size if size > 0 else None,
                      visible_boundary_fraction=float(np.mean(scores[1:] > 0)),
                      model_center_top=points[0].tolist(),
                      parameter_status=CONFIG["calibration_status"])
    if rank != 3 or area <= 1e-8 or size <= 1e-8:
        return None, "模型预测标记区域退化", diagnostic
    if boundary_self_intersects(ring):
        return None, "模型预测标记边界发生自交", diagnostic
    if residual / size > CONFIG["maximum_boundary_affine_residual"]:
        return None, "模型预测的标记边界形变不一致", diagnostic
    # logit 的正负仅沿用模型的可见分类，不解释为正确概率。
    if diagnostic["visible_boundary_fraction"] < CONFIG["minimum_visible_boundary_fraction"]:
        return None, "模型没有提供足够可见的标记对应", diagnostic
    matches = []
    for item in detection["markers"]:
        overlap = mutual_overlap(ring, ellipse_polygon(item))
        if overlap > 0:
            diagnostic["candidates"].append(dict(candidate_id=item["id"], mutual_area_overlap=overlap))
        if overlap >= CONFIG["minimum_mutual_area_overlap"]:
            matches.append(item)
    if not matches:
        return None, "模型预测区域没有对应的独立白点测量", diagnostic
    if len(matches) != 1:
        return None, "多个白点与模型预测区域相容，身份不唯一", diagnostic
    marker = matches[0]
    score = next(item["mutual_area_overlap"] for item in diagnostic["candidates"] if item["candidate_id"] == marker["id"])
    if any(item["candidate_id"] != marker["id"] and
           item["mutual_area_overlap"] >= CONFIG["maximum_competitor_overlap_ratio"] * score
           for item in diagnostic["candidates"]):
        return None, "另一个白点具有近似关联得分，身份不唯一", diagnostic
    if detection["identity"].get("ok"):
        own = seed_marker(detection)
        if own is None:
            return None, "当前独立身份无法唯一对应新白点测量", diagnostic
        if own["id"] != marker["id"]:
            return None, "MoSE3 关联与当前独立右翼身份冲突", diagnostic
    diagnostic["candidate_id"] = marker["id"]
    return marker, "MoSE3 标记区域唯一关联当前原图白点", diagnostic


def reliable_for_reference(marker):
    return bool(marker.get("center_reliable", False))
