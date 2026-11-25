"""v6原图灰度边缘测量；复用已审查的通用测量代码，不读取历史结果。

MSER 仅生成候选。中心来自候选自身的灰度边缘，与模型预测位置无关。
影像椭圆中心不等于实体圆心的透视投影，下面的不确定度也不是已校准概率。
"""
from __future__ import annotations

import math
import time
from collections import Counter, OrderedDict

import cv2
import numpy as np


# 全序列共用的工程参数，不含帧号、相机名、旧坐标或经验补点表。
CONFIG = {
    "method": "mser_gray_edge_ellipse",
    "parameter_status": "工程初值；未用旧结果调参，尚非真实精度校准",
    "mser_delta": 3,
    "mser_min_area": 8,
    "mser_max_area_fraction": 0.01,
    "mser_max_variation": 0.25,
    "mser_min_diversity": 0.20,
    "minimum_axis_px": 2.0,
    "maximum_candidate_radial_residual": 0.20,
    "minimum_contrast_gray": 8.0,
    "minimum_contrast_noise_ratio": 4.0,
    "minimum_edge_coverage": 0.60,
    "maximum_measured_radial_residual": 0.15,
    "edge_blur_sigma_px": 0.60,
    "profile_step_px": 0.25,
    "edge_fit_iterations": 2,
    "reliable_minimum_axis_px": 8.0,
    "reliable_maximum_radial_residual": 0.05,
    "reliable_maximum_sensitivity_px": 1.0,
}


def _prepare_patch(gray, bounds, sigma):
    """保持原有运算顺序，仅抽出可被完整复用的局部平滑和噪声计算。"""
    left, top, right, bottom = bounds
    patch = gray[top:bottom, left:right].astype(np.float32)
    smooth = cv2.GaussianBlur(patch, (0, 0), sigma,
                              borderType=cv2.BORDER_REFLECT_101)
    high = patch - smooth
    noise = max(0.5, float(1.4826 * np.median(np.abs(high - np.median(high)))))
    return smooth, noise


class _PatchCache:
    """缓存仅活在一次检测中；原图、裁剪边界和 sigma 完全相同时才复用。"""

    def __init__(self, gray, maximum_bytes=32 * 1024 * 1024):
        self.gray = gray
        self.maximum_bytes = maximum_bytes
        self.values = OrderedDict()
        self.bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.oversized = 0

    def get(self, bounds, sigma):
        # hex 保留浮点参数的完整值，不量化参数，不计算任何内容摘要。
        key = (*bounds, float(sigma).hex())
        if key in self.values:
            self.hits += 1
            self.values.move_to_end(key)
            return self.values[key]
        self.misses += 1
        value = _prepare_patch(self.gray, bounds, sigma)
        size = value[0].nbytes
        if size > self.maximum_bytes:
            self.oversized += 1
            return value
        while self.bytes + size > self.maximum_bytes:
            _, removed = self.values.popitem(last=False)
            self.bytes -= removed[0].nbytes
            self.evictions += 1
        # 下游仅 remap 读取；禁止意外写入共享缓存内容。
        value[0].setflags(write=False)
        self.values[key] = value
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        return value

    def statistics(self):
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                    oversized=self.oversized, entries=len(self.values),
                    array_bytes=self.bytes, peak_array_bytes=self.peak_bytes,
                    maximum_array_bytes=self.maximum_bytes)


def _fit_ellipse(points):
    """返回中心、全轴、角度和无量纲径向残差；退化几何明确返回失败。"""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    if len(points) < 5 or not np.isfinite(points).all():
        return None
    try:
        fit = cv2.fitEllipseAMS(points.astype(np.float32).reshape(-1, 1, 2))
    except cv2.error:
        return None
    center = np.asarray(fit[0], np.float64)
    axes = np.asarray(fit[1], np.float64)
    angle = float(fit[2])
    if not np.isfinite(np.r_[center, axes, angle]).all() or min(axes) <= 0:
        return None
    theta = math.radians(angle)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    normalized = ((points - center) @ rotation) / (axes / 2.0)
    residual = float(np.sqrt(np.mean((np.linalg.norm(normalized, axis=1) - 1.0) ** 2)))
    return center, axes, angle, residual


def ellipse_points(marker, count=64):
    """在候选自身测得的椭圆上等参数取样，不使用模型预测。"""
    center = np.asarray(marker["center_top"], np.float64)
    axes = np.asarray(marker["ellipse_axes_px"], np.float64) / 2.0
    theta = math.radians(float(marker["ellipse_angle_degrees"]))
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    angles = np.arange(count, dtype=np.float64) * (2.0 * math.pi / count)
    return np.c_[axes[0] * np.cos(angles), axes[1] * np.sin(angles)] @ rotation.T + center


def _profile_edges(gray, fit, patch_cache=None):
    """沿当前候选边界法向寻找亮到暗的灰度梯度峰，再做亚像素插值。"""
    if patch_cache is not None and patch_cache.gray is not gray:
        raise ValueError("局部缓存不能用于另一张原图")
    center, axes, angle, _ = fit
    height, width = gray.shape
    band = min(8.0, max(1.25, float(min(axes)) * 0.20))
    radius = max(axes) / 2.0 + band + 3.0
    left = max(0, int(math.floor(center[0] - radius)))
    top = max(0, int(math.floor(center[1] - radius)))
    right = min(width, int(math.ceil(center[0] + radius)) + 1)
    bottom = min(height, int(math.ceil(center[1] + radius)) + 1)
    if right - left < 5 or bottom - top < 5:
        return None, "局部区域不足以测量边缘"
    bounds = (left, top, right, bottom)
    if patch_cache is None:
        smooth, noise = _prepare_patch(gray, bounds, CONFIG["edge_blur_sigma_px"])
    else:
        smooth, noise = patch_cache.get(bounds, CONFIG["edge_blur_sigma_px"])
    count = max(48, min(128, int(math.ceil(math.pi * float(np.mean(axes))))))
    angles = np.arange(count, dtype=np.float64) * (2.0 * math.pi / count)
    theta = math.radians(angle)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    semi = axes / 2.0
    cosine, sine = np.cos(angles), np.sin(angles)
    boundary = np.c_[semi[0] * cosine, semi[1] * sine] @ rotation.T + center
    normal = np.c_[cosine / semi[0], sine / semi[1]] @ rotation.T
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    samples = max(11, int(math.ceil(2 * band / CONFIG["profile_step_px"])) + 1)
    offsets = np.linspace(-band, band, samples)
    positions = boundary[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    valid_image = ((positions[..., 0] >= 1) & (positions[..., 0] <= width - 2)
                   & (positions[..., 1] >= 1) & (positions[..., 1] <= height - 2)).all(axis=1)
    values = cv2.remap(smooth, (positions[..., 0] - left).astype(np.float32),
                       (positions[..., 1] - top).astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    endpoint_count = max(2, samples // 6)
    contrast = np.median(values[:, :endpoint_count], axis=1) - np.median(values[:, -endpoint_count:], axis=1)
    minimum_contrast = max(CONFIG["minimum_contrast_gray"],
                           CONFIG["minimum_contrast_noise_ratio"] * noise)
    derivative = -np.gradient(values, offsets, axis=1)
    # 梯度峰必须在采样带内部；边界峰表示尚未观测到完整明暗过渡。
    peak = np.argmax(derivative, axis=1)
    keep = valid_image & (contrast >= minimum_contrast) & (peak > 0) & (peak < samples - 1)
    if np.count_nonzero(keep) < max(12, math.ceil(count * CONFIG["minimum_edge_coverage"])):
        return None, "亮到暗边缘的有效覆盖不足"
    selected = np.flatnonzero(keep)
    j = peak[selected]
    y0, y1, y2 = derivative[selected, j - 1], derivative[selected, j], derivative[selected, j + 1]
    denominator = y0 - 2.0 * y1 + y2
    displacement = np.zeros(len(selected), dtype=np.float64)
    nonflat = denominator < -1e-8
    displacement[nonflat] = 0.5 * (y0[nonflat] - y2[nonflat]) / denominator[nonflat]
    displacement = np.clip(displacement, -0.5, 0.5)
    edge_offset = offsets[j] + displacement * (offsets[1] - offsets[0])
    points = boundary[selected] + normal[selected] * edge_offset[:, None]
    return dict(points=points, angles=angles[selected], coverage=float(len(points) / count),
                contrast=float(np.median(contrast[selected])), noise=noise,
                edge_localization_noise_px=float(np.median(noise / np.maximum(y1, 1e-6)))), None


def _geometric_residual(points, parameters):
    center = parameters[:2]
    semi = np.exp(parameters[2:4])
    theta = parameters[4]
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    local = (points - center) @ rotation
    value = np.sum((local / semi) ** 2, axis=1) - 1.0
    gradient = 2 * np.linalg.norm(local / (semi * semi), axis=1)
    return value / np.maximum(gradient, 1e-12)


def _center_sensitivity(points, angles, fit, edge_noise):
    """估计局部随机噪声敏感性和删去一个边缘扇区后的中心变化。"""
    center, axes, angle, _ = fit
    parameters = np.r_[center, np.log(axes / 2.0), math.radians(angle)]
    step = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4])
    jacobian = np.empty((len(points), 5), dtype=np.float64)
    for column in range(5):
        shift = np.zeros(5)
        shift[column] = step[column]
        jacobian[:, column] = (_geometric_residual(points, parameters + shift)
                                - _geometric_residual(points, parameters - shift)) / (2 * step[column])
    # 消去轴长和角度这些非中心参数；圆形的角度不可辨识不等于中心不可辨识。
    center_j = jacobian[:, :2]
    nuisance_j = jacobian[:, 2:]
    projected = center_j - nuisance_j @ np.linalg.pinv(nuisance_j) @ center_j
    information = projected.T @ projected
    eigenvalues = np.linalg.eigvalsh(information)
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 1e-8:
        return None
    pixel_residual = float(np.sqrt(np.mean(_geometric_residual(points, parameters) ** 2)))
    sigma = max(pixel_residual, edge_noise, 0.05)
    covariance = np.linalg.inv(information) * sigma * sigma
    sector = np.floor(angles * (8.0 / (2 * math.pi))).astype(int) % 8
    leave_sector_shifts = []
    for label in range(8):
        reduced = points[sector != label]
        reduced_fit = _fit_ellipse(reduced)
        if reduced_fit is None:
            return None
        leave_sector_shifts.append(float(np.linalg.norm(reduced_fit[0] - center)))
    sensitivity = max(float(np.sqrt(np.linalg.eigvalsh(covariance)[-1])), max(leave_sector_shifts))
    return dict(center_covariance_px2=covariance.tolist(), center_uncertainty_px=sensitivity,
                center_information_condition=float(eigenvalues[-1] / eigenvalues[0]),
                edge_rms_px=pixel_residual, leave_sector_max_shift_px=max(leave_sector_shifts))


def _measure(gray, initial, patch_cache=None):
    fit = initial
    edge_data = None
    for _ in range(CONFIG["edge_fit_iterations"]):
        edge_data, reason = _profile_edges(gray, fit, patch_cache)
        if reason:
            return None, reason
        fit = _fit_ellipse(edge_data["points"])
        if fit is None or min(fit[1]) < CONFIG["minimum_axis_px"]:
            return None, "灰度边缘椭圆退化或短轴采样不足"
        if fit[3] > CONFIG["maximum_measured_radial_residual"]:
            return None, "灰度边缘不符合椭圆测量模型"
    center, axes, angle, residual = fit
    sensitivity = _center_sensitivity(edge_data["points"], edge_data["angles"], fit,
                                      edge_data["edge_localization_noise_px"])
    if sensitivity is None:
        return None, "可见边缘不能稳定确定中心"
    height, width = gray.shape
    if not (0 <= center[0] < width and 0 <= center[1] < height):
        return None, "测量中心在原图外"
    uncertainty = sensitivity["center_uncertainty_px"]
    reliable = (min(axes) >= CONFIG["reliable_minimum_axis_px"]
                and residual <= CONFIG["reliable_maximum_radial_residual"]
                and uncertainty <= CONFIG["reliable_maximum_sensitivity_px"])
    quality = dict(edge_coverage=edge_data["coverage"], contrast_gray=edge_data["contrast"],
                   noise_gray=edge_data["noise"], radial_residual=residual,
                   uncertainty_interpretation="局部噪声与删区重拟合敏感性，非校准置信区间",
                   **sensitivity)
    result = dict(center_top=center.tolist(), ellipse_axes_px=axes.tolist(),
                  ellipse_angle_degrees=angle, ellipse_residual=residual,
                  white_contour_top=edge_data["points"].tolist(),
                  measurement_method=CONFIG["method"], measurement_quality=quality,
                  center_uncertainty_px=uncertainty,
                  center_covariance_px2=sensitivity["center_covariance_px2"],
                  center_reliable=bool(reliable), contrast=edge_data["contrast"],
                  quality=float(uncertainty + residual),
                  coordinate_definition="当前图像白斑的椭圆中心，未作实体圆心透视偏心校正")
    return result, None

