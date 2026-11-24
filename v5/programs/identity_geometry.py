"""v5 的独立四身份凭据；黑框白孔用于初始化，不另作正式坐标表。

用户已确认四点仅贴上表面；共面几何和未镜像原图仍是适用前提。
"""
from __future__ import annotations
import itertools
import math
import sys
from pathlib import Path
import cv2
import numpy as np

# SciPy仅安装在本任务的独立目录，不修改历史模型环境。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dependencies"))
from scipy.optimize import least_squares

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
    'maximum_metric_gradient_inf': 1e-6,
    'maximum_metric_function_evaluations': 200,
    'maximum_wing_parallel_sine': 0.18,
    'maximum_axis_perpendicular_cosine': 0.20,
    'minimum_main_tail_span_ratio': 1.35,
    'minimum_longitudinal_separation_in_marker_diameters': 2.0,
    'minimum_body_bright_fraction': 0.60,
    'maximum_identity_markers': 48,
}

ASSUMPTIONS = {
    'required_geometry': '四个标记为同一平面内的圆，主翼跨度大于尾翼，机体几何满足配置约束',
    'view_side_convention': '四个标记仅贴上表面；未镜像原图左上原点，前向叉积为正的一侧是飞机右侧',
    'marker_surface': 'upper_only',
    'view_side_source': '用户于2026-11-24明确确认四点只贴上表面',
    'view_side_independently_verified': False,
    'physical_right_identity_independently_verified': False,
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
        # compare 直接生成同样的 0/255 图，避免布尔图、类型转换和乘法临时数组。
        binary = cv2.compare(gray, threshold, cv2.CMP_LT)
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
    """所有已求得的合格解释须对完整四身份一致；不宣称穷尽非线性方程全部解。"""
    if len(markers) < 4:
        return dict(ok=False, reason='完整方形白孔标记少于四个', diagnostics={'marker_count': len(markers)}, aircraft_marker_ids=[])
    if len(markers) > CONFIG['maximum_identity_markers']:
        return dict(ok=False, reason='候选数超过穷举上限，本帧未完成身份求解', diagnostics={'marker_count': len(markers)}, aircraft_marker_ids=[])
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    planes = {}
    statistics = dict(marker_count=len(markers), groups_tested=0, metric_groups=0, geometric_hypotheses=0, metric_solver_attempts=0, metric_solver_accepted=0, metric_solver_rejection_reasons={})
    for ids in itertools.combinations(range(len(markers)), 4):
        group = [markers[index] for index in ids]
        statistics['groups_tested'] += 1
        source_centers = np.array([item['center_top'] for item in group], np.float64)
        outcomes = []
        solutions, solver_report = _joint_rectification(group)
        statistics['metric_solver_attempts'] += len(solver_report['attempts'])
        statistics['metric_solver_accepted'] += len(solutions)
        for attempt in solver_report['attempts']:
            if not attempt['accepted']:
                reason = attempt['reason']
                counts = statistics['metric_solver_rejection_reasons']
                counts[reason] = counts.get(reason, 0) + 1
        # 所有合格局部解均参与身份枚举，禁止只保留目标函数最小的一解。
        for homography, joint_diagnostics in solutions:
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
                signs_main = [_cross(forward_source, source_centers[x] - main_source_mid) for x in a]
                signs_tail = [_cross(forward_source, source_centers[x] - tail_source_mid) for x in b]
                if signs_main[0] * signs_main[1] >= 0 or signs_tail[0] * signs_tail[1] >= 0:
                    continue
                right_local = a[0] if signs_main[0] > 0 else a[1]
                left_local = a[1] if signs_main[0] > 0 else a[0]
                right_tail_local = b[0] if signs_tail[0] > 0 else b[1]
                left_tail_local = b[1] if signs_tail[0] > 0 else b[0]
                identity_ids = dict(main_left=ids[left_local], main_right=ids[right_local],
                                    tail_left=ids[left_tail_local], tail_right=ids[right_tail_local])
                body_threshold = float(np.median([item['threshold'] for item in group]))
                brightness = _bright_connection(gray, [(source_centers[a[0]], source_centers[a[1]]), (source_centers[b[0]], source_centers[b[1]]), (main_source_mid, tail_source_mid)], body_threshold)
                if brightness < CONFIG['minimum_body_bright_fraction']:
                    continue
                outcomes.append(dict(identity_marker_ids=identity_ids, right_marker_id=ids[right_local], main_marker_ids=[ids[x] for x in a], tail_marker_ids=[ids[x] for x in b],
                                     span_ratio=ratio, parallel_sine=float(parallel), axis_perpendicular_cosine=perpendicular,
                                     marker_square_errors_diagnostic_only=[list(e) for e in errors], rectified_circle_axis_ratios=circle_ratios, body_bright_fraction=brightness, base_marker_id=None, joint_rectification=joint_diagnostics,
                                     score=float(joint_diagnostics['objective'] + parallel + perpendicular)))
        if outcomes:
            labels = {tuple(o['identity_marker_ids'][name] for name in ('main_left', 'main_right', 'tail_left', 'tail_right')) for o in outcomes}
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
        return dict(ok=False, reason='不同几何解释给出冲突的四点身份', diagnostics=statistics, aircraft_marker_ids=list(ids))
    identity_ids = plane['selected']['identity_marker_ids']
    mapped = {name: markers[index] for name, index in identity_ids.items()}
    for marker in mapped.values():
        if sum(_contains(item['white_contour_top'], marker['center_top']) for item in markers) != 1:
            return dict(ok=False, reason='至少一个标记中心不在唯一白孔内', diagnostics=statistics, aircraft_marker_ids=list(ids))
    return dict(ok=True, markers_by_identity=mapped, identity_marker_ids=identity_ids,
                reason='所有已求得合格解释给出一致的四点身份', diagnostics=statistics,
                aircraft_marker_ids=list(ids), marker_surface='upper_only', global_uniqueness_certified=False)



def _certify_optimizer(result):
    """标准求解器成功退出仍需梯度、满秩及条件数检验。"""
    arrays = [result.x, result.fun, result.jac, result.grad]
    finite = all(np.isfinite(np.asarray(a)).all() for a in arrays)
    certificate = {'accepted':False, 'reason':'', 'success':bool(result.success),
                   'status':int(result.status), 'message':str(result.message),
                   'function_evaluations':int(result.nfev), 'finite':bool(finite)}
    if not result.success or result.status <= 0:
        certificate['reason'] = '标准求解器未收敛'
        return certificate
    if not finite:
        certificate['reason'] = '求解结果包含非有限数值'
        return certificate
    gradient = float(np.linalg.norm(result.grad, ord=np.inf))
    certificate['gradient_inf'] = gradient
    if gradient > CONFIG['maximum_metric_gradient_inf']:
        certificate['reason'] = '终点梯度未达到验收要求'
        return certificate
    jacobian = np.asarray(result.jac, np.float64)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    tolerance = np.finfo(np.float64).eps * max(jacobian.shape) * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    condition = float((singular[0] / singular[-1]) ** 2) if singular[-1] > 0 else math.inf
    certificate.update(rank=rank, condition=condition if np.isfinite(condition) else None)
    if rank != 4 or not np.isfinite(condition) or condition > CONFIG['maximum_metric_condition_number']:
        certificate['reason'] = '共同圆点的度量解退化或病态'
        return certificate
    if np.any(result.active_mask):
        certificate['reason'] = '最优点触及数值参数边界'
        return certificate
    certificate.update(accepted=True, reason='标准求解器收敛且梯度和秩通过')
    return certificate


def _joint_rectification(group, *, max_nfev=None):
    """联合四圆，用标准最小二乘分别求两个初值；返回全部合格局部解。"""
    report = {'attempts':[]}
    centers = np.asarray([m['center_top'] for m in group], np.float64)
    origin = centers.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((centers - origin) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        report['attempts'].append({'accepted':False,'reason':'中心坐标退化'})
        return [], report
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
        return np.array([[math.exp(parameters[0]), parameters[1], 0], [0, 1, 0], [parameters[2], parameters[3], 1]], np.float64)
    def residual(parameters):
        inverse = np.linalg.inv(matrix(parameters))
        values = []
        for conic in conics:
            e = inverse.T @ conic @ inverse
            # 用二次型范数归一化，优化过程可穿越非椭圆区域，最后再验证物理有效域。
            denominator = float(np.linalg.norm(e[:2,:2]))
            if not np.isfinite(denominator) or denominator <= 0:
                raise FloatingPointError('圆锥曲线归一化退化')
            values.extend([(e[0,0]-e[1,1])/denominator, 2*e[0,1]/denominator])
        return np.array(values)
    average = np.mean([c[:2,:2] / np.sqrt(np.linalg.det(c[:2,:2])) for c in conics], axis=0)
    a = np.linalg.cholesky(average).T
    a /= a[1,1]
    starts = [np.zeros(4), np.array([math.log(a[0,0]), a[0,1], 0, 0])]
    solutions = []
    budget = CONFIG['maximum_metric_function_evaluations'] if max_nfev is None else max_nfev
    for initial_index, initial in enumerate(starts):
        result = least_squares(residual, initial, method='trf', jac='3-point',
                               bounds=([-8,-np.inf,-np.inf,-np.inf],[8,np.inf,np.inf,np.inf]),
                               ftol=1e-12, xtol=1e-12, gtol=1e-10,
                               max_nfev=budget, x_scale='jac')
        certificate = _certify_optimizer(result)
        certificate['initial_index'] = initial_index
        certificate['objective'] = float(result.fun @ result.fun) if np.isfinite(result.fun).all() else None
        certificate['parameters'] = result.x.tolist() if np.isfinite(result.x).all() else None
        if certificate['accepted']:
            h = matrix(result.x)
            # 四个白孔及其外框必须位于同一个有限、有正向投影的平面区域。
            if any(np.min(square @ h[2,:2] + h[2,2]) <= .05 for square in squares):
                certificate.update(accepted=False,reason='度量校正穿过标记平面的无穷远线')
            else:
                certificate['source'] = 'four_coplanar_circles_scipy_least_squares_v2'
                solutions.append((h @ normalization, dict(certificate)))
        report['attempts'].append(certificate)
    return solutions, report
