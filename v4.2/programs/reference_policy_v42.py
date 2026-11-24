"""在已合格参考中最小化窗口最远帧的时间跨度，不新增身份资格。"""

POLICY = {
    "name": "minimum_maximum_frame_distance",
    "candidates": "当前一个可靠参考与当前原图产生的全部独立几何参考",
    "objective": "最小化参考到窗口首尾帧的最大帧号距离",
    "tie_break": "优先独立几何参考，其次较小帧号",
    "future_reference_allowed": True,
    "equivalent_to_v4_1": False,
    "identity_guarantee_from_time_distance": False,
}


def select_reference(block, current, roots):
    """只改变参考排序；调用方仍负责资格，目标仍须通过完整模型关联。"""
    if not block:
        raise ValueError("参考选择不能使用空窗口")
    camera = block[0]["camera"]
    if any(item["camera"] != camera for item in block):
        raise ValueError("窗口不能混合不同相机")
    frames = [item["frame"] for item in block]
    if frames != sorted(frames) or len(set(frames)) != len(frames):
        raise ValueError("窗口帧号必须严格递增")
    first, last = frames[0], frames[-1]
    eligible = list(roots)
    if current is not None:
        eligible.append(current)
    if not eligible:
        return None
    if any(reference["detection"]["camera"] != camera for reference in eligible):
        raise ValueError("参考与目标窗口必须来自同一相机")

    def order(reference):
        frame = reference["detection"]["frame"]
        return (max(abs(frame-first), abs(frame-last)),
                reference["kind"] != "independent_geometry", frame)

    return min(eligible, key=order)
