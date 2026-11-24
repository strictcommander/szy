"""从原始灰度图检测黑底白圆，用共面圆度量约束识别常规飞机右翼。"""
from __future__ import annotations
import itertools
import math
import cv2
import numpy as np

# 全序列使用同一组阈值；禁止使用帧号、相机名称或历史坐标作判定条件。
CONFIG = {
    'thresholds': list(range(16, 241, 16)),
    'minimum_outer_area': 36.0,
    'maximum_outer_area_fraction': 0.01,
    'minimum_white_axis_px': 3.0,
    'maximum_ellipse_residual': 0.12,
    'maximum_quad_area_error': 0.24,
    'maximum_rectified_circle_axis_ratio': 1.45,
    'maximum_circle_center_offset': 0.24,
    'minimum_threshold_support': 2,
    'maximum_joint_circle_axis_ratio': 1.20,
    'maximum_metric_condition_number': 1e8,
    'maximum_wing_parallel_sine': 0.18,
    'maximum_axis_perpendicular_cosine': 0.20,
    'minimum_main_tail_span_ratio': 1.35,
    'minimum_longitudinal_separation_in_marker_diameters': 2.0,
    'minimum_body_bright_fraction': 0.60,
    'maximum_identity_markers': 48,
}


def _points(a):
    return np.asarray(a, dtype=np.float64).reshape(-1, 2)


def _transform(points, homography):
    return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2), homography).reshape(-1, 2)


def _quad(contour):
    perimeter = cv2.arcLength(contour, True)
    for fraction in (0.01, 0.015, 0.02, 0.03, 0.04):
        q = cv2.approxPolyDP(contour, fraction * perimeter, True)
        if len(q) == 4 and cv2.isContourConvex(q):
            q = _points(q)
            # 图像坐标中正有向面积与目标单位方形的顶点次序一致。
            if cv2.contourArea(q.astype(np.float32), oriented=True) < 0:
                q = q[::-1].copy()
            area = abs(cv2.contourArea(q.astype(np.float32)))
            error = abs(abs(cv2.contourArea(contour)) / area - 1.0)
            if error <= CONFIG['maximum_quad_area_error']:
                return q, error
    return None


def _ellipse(contour):
    if len(contour) < 5:
        return None
    fit = cv2.fitEllipseAMS(np.asarray(contour, np.float32).reshape(-1, 1, 2))
    center = np.asarray(fit[0], np.float64)
    axes = np.asarray(fit[1], np.float64)
    if not np.isfinite(np.r_[center, axes, fit[2]]).all() or min(axes) <= 0:
        return None
    radians = math.radians(fit[2])
    rotation = np.array([[math.cos(radians), math.sin(radians)], [-math.sin(radians), math.cos(radians)]])
    normalized = ((_points(contour) - center) @ rotation.T) / (axes / 2)
    residual = float(np.sqrt(np.mean((np.linalg.norm(normalized, axis=1) - 1) ** 2)))
    return center, axes, float(fit[2]), residual


def _contains(contour, point):
    return cv2.pointPolygonTest(np.asarray(contour, np.float32).reshape(-1, 1, 2), tuple(map(float, point)), False) >= 0


def _serial_marker(item):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in item.items()}


def detect_markers(gray):
    """全图枚举嵌套黑方形白孔；返回原图左上原点坐标，绝不读取旧结果。"""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('输入必须为uint8原始灰度图')
    h, w = gray.shape
    raw = []
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    for threshold in CONFIG['thresholds']:
        binary = (gray < threshold).astype(np.uint8) * 255
        contours, tree = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if tree is None:
            continue
        tree = tree[0]
        for index, outer in enumerate(contours):
            area = abs(cv2.contourArea(outer))
            if not CONFIG['minimum_outer_area'] <= area <= h * w * CONFIG['maximum_outer_area_fraction']:
                continue
            # 黑区域在轮廓树中深度为偶数；其白色子孔必须为唯一子轮廓。
            depth = 0
            parent = int(tree[index, 3])
            ancestor = parent
            while ancestor >= 0:
                depth += 1
                ancestor = int(tree[ancestor, 3])
            child = int(tree[index, 2])
            if depth % 2 or child < 0 or int(tree[child, 0]) >= 0:
                continue
            square = _quad(outer)
            ellipse = _ellipse(contours[child])
            if square is None or ellipse is None:
                continue
            quad, quad_error = square
            center, axes, angle, residual = ellipse
            if min(axes) < CONFIG['minimum_white_axis_px'] or residual > CONFIG['maximum_ellipse_residual']:
                continue
            homography = cv2.getPerspectiveTransform(quad.astype(np.float32), unit)
            white = _points(contours[child])
            rectified = _ellipse(_transform(white, homography))
            if rectified is None:
                continue
            rc, ra, _, rr = rectified
            ratio = float(max(ra) / min(ra))
            offset = float(np.linalg.norm(rc - .5))
            if ratio > CONFIG['maximum_rectified_circle_axis_ratio'] or offset > CONFIG['maximum_circle_center_offset']:
                continue
            if min(ra) < .12 or max(ra) > .95 or not _contains(quad, center) or not _contains(white, center):
                continue
            # 同一阈值下的共同白色父区域，为四标记属于同一机体提供连接证据。
            parent_token = [int(threshold), int(parent)] if parent >= 0 else None
            raw.append(dict(center_top=center, quad_top=quad, white_contour_top=white,
                            ellipse_axes_px=axes, ellipse_angle_degrees=angle, ellipse_residual=residual,
                            square_area_error=quad_error, rectified_circle_axis_ratio=ratio,
                            rectified_circle_residual=rr, circle_center_offset=offset,
                            threshold=int(threshold), parent_token=parent_token,
                            quality=float(residual + quad_error + abs(math.log(ratio)) + offset)))
    # 不以距离吸附：两个检测互相包含对方白孔中心才视为同一连通白孔。
    groups = []
    for item in raw:
        compatible = [i for i, group in enumerate(groups)
                      if all(_contains(old['white_contour_top'], item['center_top']) and
                             _contains(item['white_contour_top'], old['center_top']) for old in group)]
        if len(compatible) > 1:
            raise RuntimeError('同一白孔的轮廓分组出现非唯一关系')
        if compatible:
            groups[compatible[0]].append(item)
        else:
            groups.append([item])
    result = []
    for group in groups:
        support = sorted(set(item['threshold'] for item in group))
        if len(support) < CONFIG['minimum_threshold_support']:
            continue
        selected = min(group, key=lambda item: (item['quality'], item['threshold']))
        selected = dict(selected)
        selected['threshold_support'] = support
        selected['parent_tokens'] = [item['parent_token'] for item in group if item['parent_token'] is not None]
        selected['center_threshold_spread_px'] = float(max(np.linalg.norm(item['center_top'] - selected['center_top']) for item in group))
        selected.pop('parent_token')
        result.append(_serial_marker(selected))
    result.sort(key=lambda item: (item['center_top'][1], item['center_top'][0]))
    for index, item in enumerate(result):
        item['id'] = index
    return result


def _square_errors(quad):
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) <= 0:
        return math.inf, math.inf
    length_error = float(np.max(np.abs(lengths / np.mean(lengths) - 1)))
    angle_error = float(np.max(np.abs(np.sum(edges * np.roll(edges, -1, axis=0), axis=1) / (lengths * np.roll(lengths, -1)))))
    return length_error, angle_error


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _bright_connection(gray, points, threshold):
    # 四个标记中心之间的机身和翼面应有亮色表面。采样时排除端点黑贴纸。
    fractions = np.linspace(.18, .82, 33)
    values = []
    for start, end in points:
        xy = start[None] + fractions[:, None] * (end - start)[None]
        xy = np.rint(xy).astype(int)
        valid = (xy[:, 0] >= 0) & (xy[:, 0] < gray.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < gray.shape[0])
        if not valid.all():
            return 0.0
        values.extend((gray[xy[:, 1], xy[:, 0]] >= threshold).tolist())
    return float(np.mean(values))


def identify_aircraft(markers, gray):
    """只在唯一四标记机体满足共面圆约束时返回右翼，歧义与缺失均拒绝。"""
    if len(markers) < 4:
        return dict(ok=False, reason='完整方形白孔标记少于四个', diagnostics={'marker_count': len(markers)}, aircraft_marker_ids=[])
    if len(markers) > CONFIG['maximum_identity_markers']:
        return dict(ok=False, reason='候选过多无法形成唯一身份', diagnostics={'marker_count': len(markers)}, aircraft_marker_ids=[])
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    planes = {}
    statistics = dict(marker_count=len(markers), groups_tested=0, metric_groups=0, geometric_hypotheses=0)
    for ids in itertools.combinations(range(len(markers)), 4):
        group = [markers[index] for index in ids]
        statistics['groups_tested'] += 1
        source_centers = np.array([item['center_top'] for item in group], np.float64)
        outcomes = []
        homography, joint_diagnostics = _joint_rectification(group)
        if homography is None:
            continue
        quads = [_transform(item['quad_top'], homography) for item in group]
        errors = [_square_errors(q) for q in quads]
        circle_fits = [_ellipse(_transform(item['white_contour_top'], homography)) for item in group]
        if any(fit is None for fit in circle_fits):
            continue
        circle_ratios = [float(max(fit[1])/min(fit[1])) for fit in circle_fits]
        if max(circle_ratios) > CONFIG['maximum_joint_circle_axis_ratio']:
            continue
        statistics['metric_groups'] += 1
        centers = np.array([fit[0] for fit in circle_fits])
        marker_diameter = float(np.median([np.mean(fit[1]) for fit in circle_fits]))
        for pairing in [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]:
            a, b = pairing
            va, vb = centers[a[1]] - centers[a[0]], centers[b[1]] - centers[b[0]]
            la, lb = np.linalg.norm(va), np.linalg.norm(vb)
            if min(la, lb) <= 0:
                continue
            if la < lb:
                a, b, va, vb, la, lb = b, a, vb, va, lb, la
            ratio = float(la / lb)
            parallel = abs(_cross(va, vb)) / (la * lb)
            main_mid = (centers[a[0]] + centers[a[1]]) / 2
            tail_mid = (centers[b[0]] + centers[b[1]]) / 2
            forward = main_mid - tail_mid
            separation = float(np.linalg.norm(forward))
            if separation <= 0:
                continue
            perpendicular = float(abs(np.dot(forward, va)) / (separation * la))
            if ratio < CONFIG['minimum_main_tail_span_ratio'] or parallel > CONFIG['maximum_wing_parallel_sine'] or perpendicular > CONFIG['maximum_axis_perpendicular_cosine'] or separation / marker_diameter < CONFIG['minimum_longitudinal_separation_in_marker_diameters']:
                continue
            statistics['geometric_hypotheses'] += 1
            # 用逆投影的度量中点；投影图上的算术中点并不是物理中点。
            inverse = np.linalg.inv(homography)
            main_source_mid, tail_source_mid = _transform([main_mid, tail_mid], inverse)
            forward_source = main_source_mid - tail_source_mid
            right_local = a[0] if _cross(forward_source, source_centers[a[0]] - main_source_mid) > 0 else a[1]
            body_threshold = float(np.median([item['threshold'] for item in group]))
            brightness = _bright_connection(gray, [(source_centers[a[0]], source_centers[a[1]]), (source_centers[b[0]], source_centers[b[1]]), (main_source_mid, tail_source_mid)], body_threshold)
            if brightness < CONFIG['minimum_body_bright_fraction']:
                continue
            outcomes.append(dict(right_marker_id=ids[right_local], main_marker_ids=[ids[x] for x in a], tail_marker_ids=[ids[x] for x in b],
                                 span_ratio=ratio, parallel_sine=float(parallel), axis_perpendicular_cosine=perpendicular,
                                 marker_square_errors_diagnostic_only=[list(e) for e in errors], rectified_circle_axis_ratios=circle_ratios, body_bright_fraction=brightness, base_marker_id=None, joint_rectification=joint_diagnostics,
                                 score=float(joint_diagnostics['objective'] + parallel + perpendicular)))
        if outcomes:
            labels = {(o['right_marker_id'], tuple(sorted(o['main_marker_ids']))) for o in outcomes}
            if len(labels) != 1:
                planes[ids] = dict(ambiguous=True, hypotheses=outcomes)
            else:
                planes[ids] = dict(ambiguous=False, hypotheses=outcomes, selected=min(outcomes, key=lambda x:x['score']))
    statistics['accepted_group_count'] = len(planes)
    statistics['groups'] = [{'marker_ids':list(ids), **plane} for ids,plane in planes.items()]
    if len(planes) != 1:
        return dict(ok=False, reason='没有唯一满足共面圆和机体结构的四标记组合', diagnostics=statistics, aircraft_marker_ids=[])
    ids, plane = next(iter(planes.items()))
    if plane['ambiguous']:
        return dict(ok=False, reason='不同几何解释给出冲突的右翼身份', diagnostics=statistics, aircraft_marker_ids=list(ids))
    chosen = plane['selected']['right_marker_id']
    marker = markers[chosen]
    if sum(_contains(item['white_contour_top'], marker['center_top']) for item in markers) != 1:
        return dict(ok=False, reason='目标圆心不在唯一白孔内', diagnostics=statistics, aircraft_marker_ids=list(ids))
    return dict(ok=True, right_point_top=marker['center_top'], marker=marker, reason='四个共面圆的度量校正及主尾翼几何唯一通过', diagnostics=statistics, aircraft_marker_ids=list(ids))


def _joint_rectification(group):
    """联合四条圆锥曲线估计度量校正；不假定被遮挡的黑框四角仍为完整方形。"""
    centers = np.asarray([m['center_top'] for m in group], np.float64)
    origin = centers.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((centers - origin) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        return None, {'reason': '中心坐标退化'}
    normalization = np.array([[1/scale, 0, -origin[0]/scale], [0, 1/scale, -origin[1]/scale], [0, 0, 1]], np.float64)
    inv_norm = np.linalg.inv(normalization)
    squares = [_transform(m['quad_top'], normalization) for m in group]
    conics = []
    for marker in group:
        angle = math.radians(marker['ellipse_angle_degrees'])
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        q = rotation @ np.diag(4 / np.square(marker['ellipse_axes_px'])) @ rotation.T
        center = np.asarray(marker['center_top'])
        conic = np.zeros((3,3), np.float64)
        conic[:2,:2] = q
        conic[:2,2] = conic[2,:2] = -q @ center
        conic[2,2] = center @ q @ center - 1
        conic = inv_norm.T @ conic @ inv_norm
        conics.append(conic / np.linalg.norm(conic[:2,:2]))
    def matrix(parameters):
        if abs(parameters[0]) > 8:
            return None
        return np.array([[math.exp(parameters[0]), parameters[1], 0], [0, 1, 0], [parameters[2], parameters[3], 1]], np.float64)
    def residual(parameters):
        h = matrix(parameters)
        if h is None or abs(np.linalg.det(h)) < 1e-10:
            return None
        inv = np.linalg.inv(h)
        values = []
        for square, conic in zip(squares, conics):
            denominators = square @ h[2,:2] + h[2,2]
            if min(denominators) <= .05:
                return None
            q = _transform(square, h)
            edges = np.roll(q, -1, axis=0) - q
            lengths = np.linalg.norm(edges, axis=1)
            if min(lengths) <= 1e-10:
                return None
            e = inv.T @ conic @ inv
            trace = e[0,0]+e[1,1]
            if trace <= 0:
                return None
            values.extend([(e[0,0]-e[1,1])/trace, 2*e[0,1]/trace])
        return np.array(values)
    # 两个确定性初值：无校正和椭圆二次型均值；不按图像身份挑选初值。
    average = np.mean([c[:2,:2] / np.sqrt(np.linalg.det(c[:2,:2])) for c in conics], axis=0)
    a = np.linalg.cholesky(average).T
    a /= a[1,1]
    starts = [np.zeros(4), np.array([math.log(a[0,0]), a[0,1], 0, 0])]
    solutions = []
    for parameters in starts:
        parameters = parameters.copy()
        damping = .001
        r = residual(parameters)
        if r is None:
            continue
        score = float(r @ r)
        for iteration in range(50):
            columns = []
            for column in range(4):
                delta = np.zeros(4); delta[column] = 1e-5
                plus, minus = residual(parameters+delta), residual(parameters-delta)
                if plus is None or minus is None:
                    columns = []; break
                columns.append((plus-minus)/(2e-5))
            if not columns:
                break
            jacobian = np.stack(columns,axis=1)
            normal = jacobian.T@jacobian
            step = np.linalg.solve(normal+damping*np.diag(np.maximum(np.diag(normal),1e-6)), -jacobian.T@r)
            if np.linalg.norm(step) < 1e-8:
                break
            proposal = residual(parameters+step)
            next_score = float(proposal@proposal) if proposal is not None else math.inf
            if next_score < score:
                parameters += step; r = proposal; score = next_score
                damping = max(damping/3,1e-9)
            else:
                damping *= 10
            if damping > 1e12:
                break
        solutions.append((score,parameters,iteration+1))
    if not solutions:
        return None, {'reason':'联合校正无有效解'}
    score, parameters, iterations = min(solutions,key=lambda row:row[0])
    columns = []
    for column in range(4):
        delta = np.zeros(4); delta[column] = 1e-5
        plus, minus = residual(parameters+delta), residual(parameters-delta)
        if plus is None or minus is None:
            return None, {'reason':'联合校正数值退化'}
        columns.append((plus-minus)/2e-5)
    jacobian = np.stack(columns,axis=1)
    condition = float(np.linalg.cond(jacobian.T@jacobian))
    if not np.isfinite(condition) or condition > CONFIG['maximum_metric_condition_number']:
        return None, {'reason':'共同圆点无法稳定确定', 'condition':condition}
    h = matrix(parameters) @ normalization
    return h, {'condition':condition, 'objective':score, 'iterations':iterations, 'parameters':parameters.tolist(), 'source':'four_coplanar_circles_joint_metric_fit'}
