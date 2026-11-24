"""四点区域证据、参考映射和双向关联；不吸附最近点，不补缺失坐标。"""
import cv2
import numpy as np

from common_v5 import IDENTITIES, FULL, crop, unique_matching
from association_v4 import ellipse_polygon, reference_queries, reliable_for_reference

CONFIG = dict(query_boundary_points=16, minimum_mutual_area_overlap=.25,
              minimum_visible_boundary_fraction=.5, seed_minimum_mutual_area_overlap=.5,
              ordered_boundary_must_be_simple_and_convex=True,
              parameter_status="区域重叠和可见性阈值沿用v4.2；尚无独立真值校准")


def query_fits(marker, box):
    points = reference_queries(marker)
    size = np.array(box[2:]) - box[:2]
    low = np.asarray(box[:2]) - .5 + .5 * size / 518
    high = np.asarray(box[:2]) - .5 + 517.5 * size / 518
    return bool(np.all(points >= low) and np.all(points <= high))


def overlap(a, b):
    """输入须为有效凸区域，直接求交集，不取凸包修补模型边界。"""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    area_a, area_b = abs(cv2.contourArea(a)), abs(cv2.contourArea(b))
    if min(area_a, area_b) <= 0:
        return 0.
    area, _ = cv2.intersectConvexConvex(a, b)
    return float(np.clip(area / max(area_a, area_b), 0, 1))


def seed_markers(detection):
    identity = detection["identity"]
    if not identity.get("ok"):
        return None
    strict = identity["markers_by_identity"]
    if set(strict) != set(IDENTITIES):
        raise ValueError("几何身份没有包含全部四点")
    edges = {name: [m["id"] for m in detection["markers"]
                    if overlap(ellipse_polygon(strict[name]), ellipse_polygon(m)) >= CONFIG["seed_minimum_mutual_area_overlap"]]
             for name in IDENTITIES}
    solution = unique_matching(edges)
    indexed = {m["id"]: m for m in detection["markers"]}
    return {name: indexed[index] for name, index in solution["fixed"].items()}


def build_reference(detection):
    markers = seed_markers(detection)
    if markers is None:
        return None
    eligible = [name for name in IDENTITIES if name in markers and reliable_for_reference(markers[name])
                and query_fits(markers[name], FULL) and query_fits(markers[name], crop(markers[name]["center_top"]))]
    if not eligible:
        return None
    return dict(detection=detection, markers_by_identity=markers, eligible_identities=eligible,
                kind="independent_four_point_geometry")


def slice_prediction(row, index):
    start = index * 17
    points = row["point_tracks_top"][start:start + 17]
    scores = row["point_visibility_logits"][start:start + 17]
    if len(points) != 17 or len(scores) != 17:
        raise ValueError("模型四点查询切片长度错误")
    return dict(x_top=points[0][0], y_top=points[0][1], visibility_logit=scores[0],
                point_tracks_top=points, point_visibility_logits=scores)


def simple_convex(ring):
    """检查有序边界，包括重复点、共线重叠、接触和严格交叉。"""
    ring = np.asarray(ring, dtype=np.float64)
    if len({tuple(p) for p in ring}) != len(ring):
        return False

    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    def on(a, b, p):
        return cross(b-a, p-a) == 0 and np.all(p >= np.minimum(a, b)) and np.all(p <= np.maximum(a, b))

    for i in range(len(ring)):
        a, b = ring[i], ring[(i+1) % len(ring)]
        for j in range(i+1, len(ring)):
            if j == i+1 or (i == 0 and j == len(ring)-1):
                continue
            c, d = ring[j], ring[(j+1) % len(ring)]
            if (cross(b-a, c-a) * cross(b-a, d-a) < 0 and cross(d-c, a-c) * cross(d-c, b-c) < 0
                    or on(a, b, c) or on(a, b, d) or on(c, d, a) or on(c, d, b)):
                return False
    return bool(cv2.isContourConvex(ring.astype(np.float32)))


def region_candidates(markers, prediction):
    points = np.asarray(prediction["point_tracks_top"], np.float64)
    scores = np.asarray(prediction["point_visibility_logits"], np.float64)
    if points.shape != (17, 2) or scores.shape != (17,) or not np.isfinite(points).all() or not np.isfinite(scores).all():
        raise ValueError("模型区域数据维数错误或含非有限数值")
    ring = points[1:]
    diagnostic = dict(model_center_top=points[0].tolist(),
                      visible_boundary_fraction=float(np.mean(scores[1:] > 0)), overlaps=[])
    if not simple_convex(ring):
        return [], "预测边界退化、自交、接触或非凸", diagnostic
    area = float(abs(cv2.contourArea(ring.astype(np.float32))))
    diagnostic["predicted_area_px2"] = area
    if area <= 0:
        return [], "预测区域面积为零", diagnostic
    if diagnostic["visible_boundary_fraction"] < CONFIG["minimum_visible_boundary_fraction"]:
        return [], "可见的边界对应不足", diagnostic
    candidates = []
    for marker in markers:
        score = overlap(ring, ellipse_polygon(marker))
        if score > 0:
            diagnostic["overlaps"].append(dict(candidate_id=marker["id"], overlap=score))
        if score >= CONFIG["minimum_mutual_area_overlap"]:
            candidates.append(marker)
    return candidates, "区域证据已生成" if candidates else "预测区域没有相容的白点测量", diagnostic


def combine_references(evidence_sets):
    """两侧参考都给出有效候选时取共同解释；没有共同解释就保留冲突。"""
    adjacency, conflicts = {}, []
    for identity in IDENTITIES:
        nonempty = [set(item[identity]) for item in evidence_sets if item[identity]]
        if nonempty:
            common = set.intersection(*nonempty)
            if not common:
                conflicts.append(identity)
            adjacency[identity] = sorted(common)
        else:
            adjacency[identity] = []
    result = unique_matching(adjacency)
    result["reference_conflicts"] = conflicts
    return result
