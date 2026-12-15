# 选手姿态模型

`pose_estimation_mediapipe_2023mar.onnx` 是 OpenCV Zoo 分发的 MediaPipe Pose 模型。文件大小为 5,557,238 字节，SHA-256 为 `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f`。[上游模型与说明](https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe) · [上游权重](https://huggingface.co/opencv/pose_estimation_mediapipe/resolve/main/pose_estimation_mediapipe_2023mar.onnx) · [随附 Apache 2.0 许可](LICENSE)

输入为扩边后的人体正方形裁剪，RGB 顺序，256 × 256，像素缩放至 0–1。程序读取整体置信度、二维坐标与可见性，以及以髋部为原点的学习式三维关节。模型按 MediaPipe Pose 的 33 关键点顺序输出。场上绝对位置由相机标定、脚部可见性和接地假设另行估计。

无选手标注时，程序复用项目篮球模块内的 COCO person 检测器来定位人体。[检测权重说明](../../participant/basketball/participant/weights/README.md)
