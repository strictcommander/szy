#!/usr/bin/env python3
"""从测量 JSON 生成识别表、四视角局部图和原尺寸标记图。"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(os.environ.get("MOSE3_TASK_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
CONFIDENCES = {"可确认", "不确定", "无法判断"}
GREEN, RED_BG, RED_TEXT = "176F42", "F8D7DA", "8B1E2D"
HEADER, BODY, EXCEL_FONT = "253858", "202B3A", "Microsoft YaHei"


def finite_number(value, name, *, nullable=False, nonnegative=False):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数字")
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数字")
    if nonnegative and value < 0:
        raise ValueError(f"{name} 不能为负数")
    return float(value)


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数")
    return value


def optional_pair(value, name, *, nonnegative=False):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} 必须为两个数的列表")
    return tuple(finite_number(v, name, nonnegative=nonnegative) for v in value)


def bottom_left(observation, height):
    """只转换有效模型坐标，不修正、平滑或替换模型点。"""
    if not observation["identified"]:
        return None, None
    return observation["x_top"], height - 1 - observation["y_top"]


def raw_bottom_left(observation, height):
    """原始预测即使未识别或越界也保留，不能作为有效识别坐标。"""
    x = observation["raw_x_top"]
    y = observation["raw_y_top"]
    return x, None if y is None else height - 1 - y


def read_data(path, selected_frames, preview, *, source_data=None):
    data = json.loads(path.read_text(encoding="utf-8")) if source_data is None else source_data
    metadata = data["metadata"]
    frames, width, height = metadata_shape(metadata)
    cameras = metadata["cameras"]
    if not isinstance(cameras, list) or len(cameras) != 4:
        raise ValueError("metadata.cameras 必须有四个相机名")
    if any(not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", c) for c in cameras):
        raise ValueError("相机名只能包含英文字母、数字、下划线和连字符")
    if len(set(cameras)) != 4:
        raise ValueError("相机名不能重复")

    if not isinstance(metadata["target"], str) or not metadata["target"]:
        raise ValueError("metadata.target 不能为空")
    if "coordinate_system" not in metadata:
        raise ValueError("缺少 metadata.coordinate_system")
    if not isinstance(data["observations"], list):
        raise ValueError("observations 必须为列表")

    index = {}
    for original in data["observations"]:
        observation = dict(original)
        camera = observation["camera"]
        frame = integer(observation["frame"], "observation.frame")
        key = camera, frame
        if camera not in cameras or frame not in frames:
            raise ValueError(f"观测超出任务范围：{key}")
        if key in index:
            raise ValueError(f"重复观测：{key}")
        if type(observation["identified"]) is not bool:
            raise ValueError(f"{key} identified 必须为布尔值")
        if observation["center_confidence"] not in CONFIDENCES:
            raise ValueError(f"{key} 中心确定度不合法")
        for field in ("reason", "clip_id"):
            if not isinstance(observation[field], str):
                raise ValueError(f"{key} {field} 必须为文本")
        integer(observation["reference_frame"], f"{key} reference_frame")

        # 有效坐标严格检查，失败原始预测另存，不生成替代坐标。
        for axis in ("x", "y"):
            key_top = axis + "_top"
            observation[key_top] = finite_number(
                observation[key_top], f"{key} {key_top}",
                nullable=not observation["identified"],
            )
            raw_key = "raw_" + key_top
            observation[raw_key] = finite_number(
                observation.get(raw_key, observation[key_top]),
                f"{key} {raw_key}", nullable=True,
            )
        if observation["identified"]:
            x, y = observation["x_top"], observation["y_top"]
            if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
                raise ValueError(f"{key} 有效模型坐标超出图像")
            if (observation["raw_x_top"], observation["raw_y_top"]) != (x, y):
                raise ValueError(f"{key} 有效点与原始模型输出不一致，禁止替换模型点")

        observation["visibility_logit"] = finite_number(
            observation["visibility_logit"], f"{key} visibility_logit", nullable=True
        )
        # 旧 drift_px 与 verification_distance_px 是同一图像中心距离的字段别名。
        distance_fields = {
            field: finite_number(observation[field], f"{key} {field}", nonnegative=True)
            for field in ("verification_distance_px", "drift_px")
            if observation.get(field) is not None
        }
        if len(set(distance_fields.values())) > 1:
            raise ValueError(f"{key} 图像中心距离的两个来源字段不一致")
        observation["_image_center_distance_px"] = next(iter(distance_fields.values()), None)
        center = optional_pair(observation.get("display_center_top"), f"{key} display_center_top")
        if center is not None and not (0 <= center[0] <= width - 1 and 0 <= center[1] <= height - 1):
            raise ValueError(f"{key} 显示裁图中心超出图像")
        observation["display_center_top"] = center
        observation["ellipse_center_top"] = optional_pair(
            observation.get("ellipse_center_top"), f"{key} ellipse_center_top"
        )
        observation["ellipse_axes_px"] = optional_pair(
            observation.get("ellipse_axes_px"), f"{key} ellipse_axes_px", nonnegative=True
        )
        for field in ("ellipse_residual", "overlap_delta_px"):
            observation[field] = finite_number(
                observation.get(field), f"{key} {field}", nullable=True, nonnegative=True
            )
        time_field = metadata.get("time_field", "time_seconds_since_frame135")
        observation["_time_seconds"] = finite_number(observation.get(time_field), f"{key} {time_field}", nullable=True, nonnegative=True)
        stamp = observation.get("timestamp")
        if stamp is not None and not isinstance(stamp, (str, int, float)):
            raise ValueError(f"{key} timestamp 必须为文本或数字")
        observation["timestamp"] = None if stamp is None else str(stamp)

        source = Path(observation["source"])
        if not source.is_absolute():
            raise ValueError(f"{key} source 必须为服务器绝对路径")
        if source.name != f"frame_{frame:06d}.bmp":
            raise ValueError(f"{key} 原文件名与帧号不一致：{source.name}")
        observation["_source"] = source
        index[key] = observation

    required = {
        (camera, frame)
        for frame in (selected_frames if preview else frames)
        for camera in cameras
    }
    missing = required - set(index)
    if missing:
        raise ValueError(f"缺少观测共{len(missing)}条，前12条：{sorted(missing)[:12]}")
    if not preview and len(index) != len(frames) * len(cameras):
        raise ValueError("正式报告必须完整覆盖metadata中的相机与帧号")

    timings = data["timings"]
    if not isinstance(timings, list) or (not preview and not timings):
        raise ValueError("正式报告的 timings 不能为空")
    timing_keys = set()
    for timing in timings:
        timing["purpose"] = timing.get("purpose", "formal")
        if timing["purpose"] not in ("formal", "production", "diagnostic"):
            raise ValueError("timings.purpose 必须为 formal、production 或 diagnostic")
        for field in ("clip_id", "camera"):
            if not isinstance(timing[field], str) or not timing[field]:
                raise ValueError(f"timings.{field} 必须为非空文本")
        key = timing.get("scope", "输入记录所载批次"), timing["purpose"], timing["camera"], timing["clip_id"]
        if key in timing_keys:
            raise ValueError(f"重复耗时记录：{key}")
        timing_keys.add(key)
        if not isinstance(timing["frames"], list) or not timing["frames"]:
            raise ValueError(f"{key} timings.frames 必须为非空帧号列表")
        for frame in timing["frames"]:
            integer(frame, f"{key} timings.frames")
        for field in ("load_seconds", "feature_seconds", "joint_seconds", "head_seconds", "total_seconds"):
            finite_number(timing[field], f"{key} {field}", nullable=(field == "load_seconds"), nonnegative=True)
    for field in (
        "total_wall_seconds", "processing_wall_seconds", "compute_seconds",
        "model_load_seconds", "validation_seconds", "render_seconds", "upload_seconds",
    ):
        if field in metadata:
            finite_number(metadata[field], f"metadata.{field}", nullable=True, nonnegative=True)
    notes = metadata.get("notes", [])
    if isinstance(notes, str):
        notes = notes.splitlines()
    if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
        raise ValueError("metadata.notes 必须为文本或文本列表")
    metadata["notes"] = list(dict.fromkeys(note.strip() for note in notes if note.strip()))

    # 先检查源图，避免生成到一半才发现路径或尺寸错误。
    for key in sorted(required):
        source = index[key]["_source"]
        if not source.is_file():
            raise FileNotFoundError(source)
        with Image.open(source) as image:
            if image.size != (width, height):
                raise ValueError(f"{source} 尺寸错误：{image.size}")
            if image.mode != "L":
                raise ValueError(f"{source} 不是预期的 8 位灰度图：{image.mode}")
    return data, cameras, index


def choose_font(explicit):
    candidates = [Path(explicit)] if explicit else [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("未找到中文字体，请用 --font 指定服务器中文字体文件")


def exclusive_png(image, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        image.save(stream, format="PNG", compress_level=3)


def exclusive_original_copy(source, destination):
    """二进制原样复制并保留时间戳，独占创建以免覆盖已有结果。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
    shutil.copystat(source, destination)


def original_output(out_dir, observation):
    suffix = ".png" if observation["identified"] else ".bmp"
    return out_dir / "原图标记" / observation["camera"] / f"frame_{observation['frame']:06d}{suffix}"


def crop_box(observation, crop_size, width, height):
    center = observation.get("display_center_top")
    if center is None and observation["identified"]:
        center = observation["x_top"], observation["y_top"]
    if center is None:
        return None
    left = max(0, min(width - crop_size, math.floor(center[0] - crop_size / 2)))
    top = max(0, min(height - crop_size, math.floor(center[1] - crop_size / 2)))
    box = left, top, left + crop_size, top + crop_size
    if observation["identified"]:
        x, y = observation["x_top"], observation["y_top"]
        if not (box[0] <= x < box[2] and box[1] <= y < box[3]):
            raise ValueError(
                f"{observation['camera']} frame_{observation['frame']:06d} "
                "模型点不在指定显示裁图内；请检查显示中心或显式增大 --crop-size"
            )
    return box


def render_frame(frame, cameras, index, out_dir, font_path, crop_size, metadata):
    _, width, height = metadata_shape(metadata)
    # 局部图只缩放和标注，不锐化、不调整灰度或对比度。
    chinese_font = ImageFont.truetype(str(font_path), size=22)
    latin_font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not latin_font_path.is_file():
        raise FileNotFoundError(latin_font_path)
    fonts = {size: ImageFont.truetype(str(latin_font_path), size=size) for size in (26, 30, 38)}
    margin, gap, panel_width, panel_height = 24, 16, 816, 890
    image_side, title_height = 768, 96
    canvas = Image.new("RGB", (margin * 2 + panel_width * 2 + gap, title_height + panel_height * 2 + gap + margin), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), f"frame_{frame:06d}.bmp", font=fonts[38], fill="#202B3A")
    draw.text((850, 18), "左下角原点，横轴向右，纵轴向上；单位：像素", font=chinese_font, fill="#455267")
    draw.text((850, 49), "青色十字：模型预测", font=chinese_font, fill="#455267")
    for position, camera in enumerate(cameras):
        observation = index[camera, frame]
        with Image.open(observation["_source"]) as opened:
            source_image = opened.copy()
        destination = original_output(out_dir, observation)
        if observation["identified"]:
            marked = source_image.convert("RGB")
            x, y, radius = observation["x_top"], observation["y_top"], 6
            ImageDraw.Draw(marked).ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 0, 0))
            exclusive_png(marked, destination)
        else:
            exclusive_original_copy(observation["_source"], destination)

        px = margin + (position % 2) * (panel_width + gap)
        py = title_height + (position // 2) * (panel_height + gap)
        draw.rectangle((px, py, px + panel_width - 1, py + panel_height - 1), outline="#D5DBE3", width=1)
        draw.text((px + 24, py + 12), camera, font=fonts[30], fill="#202B3A")
        x_bl, y_bl = bottom_left(observation, height)
        coordinate_text = f"x = {x_bl:.2f},  y = {y_bl:.2f}" if observation["identified"] else "x = —,  y = —"
        draw.text((px + 24, py + 54), coordinate_text, font=fonts[26], fill="#202B3A")
        box = crop_box(observation, crop_size, width, height)
        if box is None:
            view = source_image.copy()
            view.thumbnail((image_side, image_side), Image.Resampling.NEAREST)
            offset_x = px + 24 + (image_side - view.width) // 2
            offset_y = py + 98 + (image_side - view.height) // 2
        else:
            view = source_image.crop(box).resize((image_side, image_side), Image.Resampling.NEAREST)
            offset_x, offset_y = px + 24, py + 98
        canvas.paste(view.convert("RGB"), (offset_x, offset_y))
        if observation["identified"]:
            scale = image_side / crop_size
            # 像素中心映射保留浮点坐标，不吸附到人工候选中心。
            cross_x = offset_x + (observation["x_top"] - box[0] + 0.5) * scale - 0.5
            cross_y = offset_y + (observation["y_top"] - box[1] + 0.5) * scale - 0.5
            draw.line((cross_x - 13, cross_y, cross_x + 13, cross_y), fill=(0, 255, 255), width=2)
            draw.line((cross_x, cross_y - 13, cross_x, cross_y + 13), fill=(0, 255, 255), width=2)
    exclusive_png(canvas, out_dir / "四视角图" / f"frame_{frame:06d}_四视角.png")


def style_sheet(sheet, widths, header_row):
    sheet.sheet_view.showGridLines = False
    for column, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    for row in sheet:
        for cell in row:
            cell.font = Font(name=EXCEL_FONT, size=11, color=BODY)
            cell.alignment = Alignment(vertical="center")
            # 报告是外部计算后的静态快照，文本不作为 Excel 公式执行。
            if isinstance(cell.value, str):
                cell.data_type = "s"
    for cell in sheet[header_row]:
        cell.fill = PatternFill("solid", fgColor=HEADER)
        cell.font = Font(name=EXCEL_FONT, size=11, bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(right=Side(style="thin", color="FFFFFF"))
    sheet.row_dimensions[header_row].height = 34
    sheet.freeze_panes = f"C{header_row + 1}" if sheet.title == "坐标明细" else f"B{header_row + 1}"
    sheet.auto_filter.ref = f"A{header_row}:{get_column_letter(sheet.max_column)}{sheet.max_row}"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
    sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
    sheet.print_title_rows = f"1:{header_row}"


def frame_description(frames):
    if len(frames) > 1 and frames == list(range(frames[0], frames[-1] + 1)):
        return f"{frames[0]:06d}–{frames[-1]:06d}"
    return ", ".join(f"{frame:06d}" for frame in frames)


def add_summary_notes(sheet, notes, last_data_row, reference_frame):
    """说明放在主表右侧，不挤占四路识别单元格。"""
    explanations = [
        "有效坐标始终来自 MoSE3 原始预测；查询点采用双线性采样。",
        "图像椭圆中心独立用于核验及短窗重新锚定，不替换正式坐标。",
        "可确认：已识别，图像中心距离 ≤2 原像素，椭圆残差 ≤0.05，短轴 ≥8 px。",
        "其余已识别结果为不确定；未识别结果的有效坐标为空。",
        "确认度是上述检查规则的结果，不是校准概率，也不保证物理圆心。",
        "图像中心距离表示模型点与图像椭圆中心的间距，不是累计漂移。",
        "原始预测含失败或越界值，仍保留在明细；全部坐标采用左下角原点。",
        f"时间戳保留原始 ticks；相对时间以第 {reference_frame} 帧为零点，单位为秒。",
    ]
    sheet.column_dimensions["F"].width = 3
    sheet.column_dimensions["G"].width = 78
    row = 2
    sections = [("坐标与确认度", explanations)]
    extra = [note for note in notes if note not in explanations]
    if extra:
        sections.append(("本次处理说明", extra))
    for title, paragraphs in sections:
        if row > max(80, last_data_row):
            raise ValueError("主表说明过长，请精简 metadata.notes")
        cell = sheet.cell(row, 7, title)
        cell.data_type = "s"
        cell.font = Font(name=EXCEL_FONT, size=12, bold=True, color=BODY)
        cell.alignment = Alignment(vertical="center")
        row += 1
        for paragraph in paragraphs:
            for line in textwrap.wrap(paragraph, width=36, break_long_words=True, break_on_hyphens=False):
                if row > max(80, last_data_row):
                    raise ValueError("主表说明过长，请精简 metadata.notes")
                cell = sheet.cell(row, 7, line)
                cell.data_type = "s"
                cell.font = Font(name=EXCEL_FONT, size=11, color="526173")
                cell.alignment = Alignment(vertical="center")
                row += 1
        row += 1


def workbook_bytes(data, cameras, index):
    frames, image_width, image_height = metadata_shape(data["metadata"])
    reference_frame = data["metadata"].get("time_reference_frame", 135)
    last_data_row = 5 + len(frames)
    book = Workbook()
    summary = book.active
    summary.title = "识别总览"
    detail = book.create_sheet("坐标明细")
    timings_sheet = book.create_sheet("处理耗时")
    summary["A2"] = f"frame_{frames[0]:06d}–frame_{frames[-1]:06d} 识别结果"
    summary["A3"] = f"坐标原点：左下角；x 向右，y 向上；单位：像素；y = {image_height - 1} − 原图顶部坐标"
    summary["A4"] = "目标：" + data["metadata"]["target"]
    for column, value in enumerate(["原文件名"] + cameras, start=1):
        summary.cell(5, column, value)
    for row, frame in enumerate(frames, start=6):
        summary.cell(row, 1, f"frame_{frame:06d}.bmp")
        for column, camera in enumerate(cameras, start=2):
            observation = index[camera, frame]
            status = "识别到" if observation["identified"] else "未识别到"
            text = status + "\n" + observation["center_confidence"]
            distance = observation["_image_center_distance_px"]
            if observation["identified"] and distance is not None:
                text += f"\nd={distance:.2f} px"
            summary.cell(row, column, text)
    style_sheet(summary, [28, 26, 26, 26, 26], 5)
    summary.sheet_properties.tabColor = HEADER
    summary["A2"].font = Font(name=EXCEL_FONT, size=16, bold=True, color=BODY)
    summary["A3"].font = Font(name=EXCEL_FONT, size=10, color="526173")
    for row, height in ((2, 30), (3, 22), (4, 24)):
        summary.row_dimensions[row].height = height
    for row in range(6, 6 + len(frames)):
        summary.row_dimensions[row].height = 56
        for column in range(2, 6):
            cell = summary.cell(row, column)
            identified = index[cameras[column - 2], frames[row - 6]]["identified"]
            cell.fill = PatternFill("solid", fgColor=GREEN if identified else RED_BG)
            cell.font = Font(name=EXCEL_FONT, size=11, bold=True, color="FFFFFF" if identified else RED_TEXT)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for column in range(2, 6):
        letter = get_column_letter(column)
        target = f"{letter}6:{letter}{last_data_row}"
        summary.conditional_formatting.add(target, FormulaRule(
            formula=[f'LEFT({letter}6,3)="识别到"'],
            fill=PatternFill("solid", fgColor=GREEN), font=Font(color="FFFFFF", bold=True),
        ))
        summary.conditional_formatting.add(target, FormulaRule(
            formula=[f'LEFT({letter}6,4)="未识别到"'],
            fill=PatternFill("solid", fgColor=RED_BG), font=Font(color=RED_TEXT, bold=True),
        ))

    add_summary_notes(summary, data["metadata"].get("notes", []), last_data_row, reference_frame)
    detail.append([
        "相机", "帧号", "原文件名", "识别结果", "中心确定度",
        "有效 x（左下，px）", "有效 y（左下，px）", "图像中心距离（px）",
        "跟踪/跟丢判断及理由", "可见性 logit", "参考帧", "片段",
        "原始预测 x（左下，px）", "原始预测 y（左下，px）",
        "椭圆参考 x（左下，px）", "椭圆参考 y（左下，px）",
        "椭圆长轴（px）", "椭圆短轴（px）", "椭圆拟合残差",
        "重叠窗口差（px）", "时间戳（原始 ticks）", f"自第{reference_frame}帧起时间（s）",
    ])
    for frame in frames:
        for camera in cameras:
            o = index[camera, frame]
            x_bl, y_bl = bottom_left(o, image_height)
            raw_x, raw_y = raw_bottom_left(o, image_height)
            center = o["ellipse_center_top"]
            axes = o["ellipse_axes_px"]
            detail.append([
                camera, frame, o["_source"].name,
                "识别到" if o["identified"] else "未识别到",
                o["center_confidence"], x_bl, y_bl, o["_image_center_distance_px"], o["reason"],
                o["visibility_logit"], o["reference_frame"], o["clip_id"],
                raw_x, raw_y,
                None if center is None else center[0],
                None if center is None else image_height - 1 - center[1],
                None if axes is None else axes[0],
                None if axes is None else axes[1],
                o["ellipse_residual"], o["overlap_delta_px"], o["timestamp"],
                o["_time_seconds"],
            ])
    style_sheet(detail, [19, 10, 25, 15, 15, 22, 22, 23, 72, 18, 12, 26, 24, 24, 24, 24, 19, 19, 19, 21, 30, 26], 1)
    for row in range(2, 2 + len(frames) * len(cameras)):
        reason = detail.cell(row, 9).value or ""
        detail.row_dimensions[row].height = max(28, 15 * (1 + math.ceil(len(reason) / 32)))
        detail.cell(row, 9).alignment = Alignment(vertical="center", wrap_text=True)
        for column in (6, 7, 8, 10, 13, 14, 15, 16, 17, 18, 19, 20):
            detail.cell(row, column).number_format = "0.00"
            detail.cell(row, column).alignment = Alignment(horizontal="right", vertical="center")
        for column in (2, 11):
            detail.cell(row, column).number_format = "000000"
        detail.cell(row, 19).number_format = "0.0000"
        detail.cell(row, 21).number_format = "@"
        detail.cell(row, 22).number_format = "0.000000"
        detail.cell(row, 22).alignment = Alignment(horizontal="right", vertical="center")
        if row % 2 == 0:
            for cell in detail[row]:
                cell.fill = PatternFill("solid", fgColor="F3F5F8")

    fill_timing_sheet(timings_sheet, data, frames)
    output = io.BytesIO()
    book.save(output)
    output.seek(0)
    saved = load_workbook(output, data_only=True, read_only=True)
    if saved.sheetnames != ["识别总览", "坐标明细", "处理耗时"]:
        raise AssertionError("工作表检查失败")
    if saved["坐标明细"].max_row != 1 + len(frames) * len(cameras):
        raise AssertionError("工作簿明细行数检查失败")
    names = [r[0] for r in saved["识别总览"].iter_rows(min_row=6, max_row=last_data_row, max_col=1, values_only=True)]
    if names != [f"frame_{f:06d}.bmp" for f in frames]:
        raise AssertionError("工作簿主表帧号检查失败")
    # 一次顺序读取，避免只读工作表随机定位时反复解析整个 XML。
    saved_rows = saved["坐标明细"].iter_rows(min_row=2, values_only=True)
    for values, key in zip(saved_rows, ((c, f) for f in frames for c in cameras)):
        expected = bottom_left(index[key], image_height) + raw_bottom_left(index[key], image_height)
        actual = (values[5], values[6], values[12], values[13])
        for source_value, stored_value in zip(expected, actual):
            if source_value is None:
                if stored_value is not None:
                    raise AssertionError("空坐标保存检查失败")
            elif stored_value is None or not math.isclose(source_value, stored_value, rel_tol=1e-12, abs_tol=1e-10):
                raise AssertionError("保存后坐标检查失败")
    saved.close()
    return output.getvalue()


def metadata_shape(metadata):
    frames = metadata["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError("metadata.frames 必须为非空帧号列表")
    for frame in frames:
        integer(frame, "metadata.frames")
        if frame < 0:
            raise ValueError("帧号不能为负数")
    if frames != sorted(set(frames)):
        raise ValueError("metadata.frames 必须严格递增且不能重复")
    width = integer(metadata["width"], "metadata.width")
    height = integer(metadata["height"], "metadata.height")
    if width <= 0 or height <= 0:
        raise ValueError("图像宽高必须为正数")
    return frames, width, height


def parse_render_frames(specification, available):
    if specification is None:
        return list(available)
    selected = []
    for part in specification.split(","):
        pieces = part.strip().split(":")
        if len(pieces) == 1:
            selected.append(int(pieces[0]))
        elif len(pieces) == 2:
            first, last = map(int, pieces)
            if first > last:
                raise ValueError("渲染帧范围起点不能大于终点")
            selected.extend(range(first, last + 1))
        else:
            raise ValueError("帧范围格式应为201:870或201,205:210")
    selected = sorted(set(selected))
    if not selected or not set(selected).issubset(available):
        raise ValueError("所选渲染帧不在metadata.frames中")
    return selected


def check_baseline(data, baseline_path):
    if not baseline_path.is_file():
        raise FileNotFoundError(f"缺少旧观测保护基准：{baseline_path}")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    frozen = {(r["camera"], r["frame"]): r for r in baseline["observations"]}
    checked = 0
    for row in data["observations"]:
        key = row["camera"], row["frame"]
        if key not in frozen:
            continue
        for field, value in frozen[key].items():
            if field == "source_sha256":
                continue
            if field not in row or row[field] != value:
                raise ValueError(f"旧观测被更改：{key} 字段 {field}")
        checked += 1
    return checked


def fill_timing_sheet(sheet, data, frames):
    metadata = data["metadata"]
    title_rows = [
        (2, "处理耗时"),
        (3, "各批次时间分别记录；墙钟时间可能重叠，不直接相加。空白表示未记录。"),
        (4, "前向合计仅含正式片段；每组值为按本报告全部图像组数摊销，不是单张独立耗时。"),
    ]
    for row, value in title_rows:
        sheet.cell(row, 1, value)
    fields = [
        ("processing_wall_seconds", "处理墙钟时间"),
        ("compute_seconds", "模型计算时间"),
        ("model_load_seconds", "模型加载时间"),
        ("validation_seconds", "核验时间"),
        ("render_seconds", "批次报告生成时间"),
        ("upload_seconds", "上传时间"),
        ("read_seconds", "读图时间"),
        ("transfer_seconds", "传输时间"),
    ]
    scopes = metadata.get("timing_scopes")
    if scopes is None:
        scopes = [{"scope": "输入记录所载批次", "frames": frames, "metrics": metadata, "notes": {}}]
    if not isinstance(scopes, list):
        raise ValueError("metadata.timing_scopes 必须为列表")
    for column, label in enumerate(["统计范围", "时间项", "耗时（s）", "说明"], 1):
        sheet.cell(6, column, label)
    next_row = 7
    for scope in scopes:
        name = scope["scope"]
        if not isinstance(name, str) or not name:
            raise ValueError("耗时统计范围名称不能为空")
        metrics = scope["metrics"]
        notes = scope.get("notes", {})
        if not isinstance(notes, dict):
            raise ValueError("timing_scopes.notes 必须是按时间字段命名的说明字典")
        for field, label in fields:
            value = metrics.get(field)
            finite_number(value, field, nullable=True, nonnegative=True)
            sheet.cell(next_row, 1, name)
            sheet.cell(next_row, 2, label)
            sheet.cell(next_row, 3, value)
            sheet.cell(next_row, 4, notes.get(field, ""))
            next_row += 1
    if metadata.get("current_report_render_seconds") is not None:
        for column, value in enumerate([
            metadata["current_report_render_scope"], "本次报告生成（最终导出前）",
            metadata["current_report_render_seconds"], "不改写旧批次耗时",
        ], 1):
            sheet.cell(next_row, column, value)
        next_row += 1
    formal = [t for t in data["timings"] if t.get("purpose", "formal") in ("formal", "production")]
    diagnostic = [t for t in data["timings"] if t.get("purpose") == "diagnostic"]
    total_row = next_row + 1
    aggregates = [
        ("全报告正式前向合计（s）", sum(t["total_seconds"] for t in formal)),
        ("全报告诊断前向合计（s）", sum(t["total_seconds"] for t in diagnostic)),
        ("正式特征合计（s）", sum(t["feature_seconds"] for t in formal)),
        ("正式联合合计（s）", sum(t["joint_seconds"] for t in formal)),
        ("正式输出头合计（s）", sum(t["head_seconds"] for t in formal)),
        ("每图像组摊销（s）", sum(t["total_seconds"] for t in formal) / len(frames)),
    ]
    for label, value in aggregates:
        sheet.cell(next_row, 1, label)
        sheet.cell(next_row, 3, value)
        next_row += 1
    header = next_row + 2
    headers = ["统计范围", "用途", "片段", "相机/处理组", "共同处理帧号", "帧数",
               "加载记录（s）", "特征（s）", "联合（s）", "输出头（s）", "片段前向（s）"]
    for column, label in enumerate(headers, 1):
        sheet.cell(header, column, label)
    for timing in data["timings"]:
        sheet.append([
            timing.get("scope", "输入记录所载批次"),
            "诊断" if timing.get("purpose") == "diagnostic" else "正式",
            timing["clip_id"], timing["camera"], frame_description(timing["frames"]), len(timing["frames"]),
            timing["load_seconds"], timing["feature_seconds"], timing["joint_seconds"],
            timing["head_seconds"], timing["total_seconds"],
        ])
    style_sheet(sheet, [34, 28, 30, 40, 48, 12, 21, 18, 18, 18, 23], header)
    sheet["A2"].font = Font(name=EXCEL_FONT, size=16, bold=True, color=BODY)
    for cell in sheet[6][:4]:
        cell.fill = PatternFill("solid", fgColor=HEADER)
        cell.font = Font(name=EXCEL_FONT, size=11, bold=True, color="FFFFFF")
    for row in range(7, header):
        sheet.row_dimensions[row].height = 25
        sheet.cell(row, 3).number_format = "0.000"
    for row in range(header + 1, sheet.max_row + 1):
        sheet.row_dimensions[row].height = 32
        for column in range(7, 12):
            sheet.cell(row, column).number_format = "0.000"
    sheet.print_title_rows = f"{header}:{header}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--render-frames")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--images-only", action="store_true")
    modes.add_argument("--workbook-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--crop-size", type=int, default=384)
    parser.add_argument("--font")
    parser.add_argument("--baseline", type=Path, default=ROOT / "tmp/baseline_archive/measurements_frame_000135-frame_000200.json")
    args = parser.parse_args()
    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    original_data = json.loads(input_path.read_text(encoding="utf-8"))
    frames, width, height = metadata_shape(original_data["metadata"])
    if args.workbook_only and args.render_frames is not None:
        parser.error("--workbook-only 不接受 --render-frames")
    render_frames = [] if args.workbook_only else parse_render_frames(args.render_frames, frames)
    if not 1 <= args.crop_size <= min(width, height):
        parser.error("--crop-size 超出图像尺寸")
    protected = check_baseline(original_data, args.baseline)
    data, cameras, index = read_data(input_path, render_frames, args.images_only, source_data=original_data)
    for frame in render_frames:
        for camera in cameras:
            crop_box(index[camera, frame], args.crop_size, width, height)
    # 工作簿总是覆盖metadata的完整帧集合，渲染帧选择不改变工作簿范围。
    book_content = None if args.images_only else workbook_bytes(data, cameras, index)
    if args.check_only:
        print(json.dumps({
            "metadata_frames": len(frames), "observations": len(index),
            "selected_image_frames": len(render_frames), "protected_legacy_records": protected,
            "workbook_verified_in_memory": book_content is not None, "files_written": 0,
        }, ensure_ascii=False))
        return
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root = output_root.resolve()
    if not output_root.is_relative_to(ROOT.resolve()):
        raise ValueError("输出必须位于本任务服务器目录")
    book_name = f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}_识别结果.xlsx"
    planned = []
    for frame in render_frames:
        planned.append(output_root / "四视角图" / f"frame_{frame:06d}_四视角.png")
        for camera in cameras:
            destination = original_output(output_root, index[camera, frame])
            planned.append(destination)
            other = destination.with_suffix(".bmp" if destination.suffix == ".png" else ".png")
            if other.exists() or other.is_symlink():
                raise FileExistsError(f"同帧另一格式已存在：{other}")
    if book_content is not None:
        planned.append(output_root / book_name)
    for destination in planned:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"拒绝覆盖已有结果：{destination}")
    font_path = choose_font(args.font) if render_frames else None
    started = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    for frame in render_frames:
        render_frame(frame, cameras, index, output_root, font_path, args.crop_size, data["metadata"])
    if book_content is not None:
        data["metadata"]["current_report_render_seconds"] = time.perf_counter() - started
        image_scope = frame_description(render_frames) if render_frames else "无新增图像"
        data["metadata"]["current_report_render_scope"] = f"本次图像：{image_scope}；工作簿：{frame_description(frames)}"
        book_content = workbook_bytes(data, cameras, index)
        with (output_root / book_name).open("xb") as stream:
            stream.write(book_content)
    print(json.dumps({
        "output_root": str(output_root), "metadata_frames": len(frames),
        "new_four_view_images": len(render_frames), "new_original_images": len(render_frames) * len(cameras),
        "workbooks": int(book_content is not None), "protected_legacy_records": protected,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
