# frame_000135–frame_000200 处理程序

本目录对应四路相机各66张原图。模型复用服务器 /home/em/szy/MoSE3/weights，GPU为RTX 3090。

正式流程使用MoSE3短窗口跟踪，每窗最多7张图，1000×1000固定裁图缩放至518×518。第135帧的两路PC01目标用于初始化，后续用模型所指白色内孔的轮廓中心更新参考点。正式坐标保留模型双线性查询采样预测，未用轮廓中心替换。

PC08两路目标面在这段132张图中均不可见，已经逐帧审核。模型跨视角查询的原始预测保留在表内，正式坐标为空。这个判断仅对应已核验哈希的本批输入。

入口是run_pipeline.py。它要求新的服务器目录，拒绝覆盖现有结果：
```bash
source /home/em/szy/MoSE3/env.sh
/home/em/szy/MoSE3/.venv/bin/python /home/em/szy/frame_000135-frame_000870_20261119/programs/run_pipeline.py --destination /home/em/szy/repeat_frame_000135-frame_000200
```

程序先核对输入哈希，再只加载一次模型完成全部窗口。核验失败会停止，不用其他圆点或插值补缺。run_short_sequence.py控制窗口，gpu_worker.py运行模型，marker_measurement.py核验轮廓，assemble_measurements.py整理数值，render_report.py生成表格与图片，verify_results.py核对交付。

track_sequence.py和run_config.json记录最初失败的长跨度固定参考试跑，不是正式入口。

坐标原点为左下角像素中心：x=x_top，y=2999-y_top。确定度采用本轮2像素图像中心验收标准，不是概率，也不是三维测量精度。结果表同时保存图像轮廓中心、原始模型点、窗口交界差及时间戳。

结果目录中只保留一个工作簿、每组一张四视角图和按相机分开的原图版。有识别结果时原图版只加红点，没有时原BMP字节不变。
