"""只执行二维对应所依赖的 MoSE3 分支，不修改模型权重或共享仓库。"""
import torch


def forward_correspondence(model, imgs, query_frame_idx=0):
    """保持原前向的算子与精度；省去不会影响二维轨迹和可见性的输出。"""
    if imgs.ndim != 5:
        raise ValueError("模型输入必须为 B、N、C、H、W 五维张量")
    batch, count, channels, height, width = imgs.shape
    if type(query_frame_idx) is not int or not 0 <= query_frame_idx < count:
        raise ValueError("参考帧索引超出窗口")
    if batch <= 0 or count <= 0 or channels != 3:
        raise ValueError("模型输入批次、帧数或通道数错误")

    # 与共享模型 forward 保持相同的归一化和编码路径。
    images = imgs.reshape(batch * count, channels, height, width)
    images = (images - model.base.image_mean) / model.base.image_std
    hidden = model.base.encoder(images, is_training=True)
    if isinstance(hidden, dict):
        hidden = hidden["x_norm_patchtokens"]
    geom_feat, track_feat, pos, condition_idx = model._decode(
        hidden, count, height, width, query_frame_idx)
    # 解码期间的几何分支参与跟踪，不能裁掉；此后的几何输出头才可省略。
    del geom_feat, hidden
    track_hidden = model.track_decoder(track_feat, xpos=pos, N=count,
                                       condition_idx=condition_idx)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        track_hidden = track_hidden.float()
        tokens = [track_hidden[:, model.base.patch_start_idx:]]
        output = model.track_head(tokens, (height, width)).reshape(
            batch, count, height, width, -1)
        pixels, _ = output.split([2, 1], dim=-1)
        visibility = model.vis_head(tokens, (height, width)).reshape(
            batch, count, height, width)
    return dict(tracks_pix_norm=pixels, visibility_logits=visibility,
                query_frame_idx=int(query_frame_idx))
