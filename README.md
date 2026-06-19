# Task 2: 场景目标检测与视频多目标跟踪

> 无人机航拍视角下的 VisDrone 目标检测 + YOLOv8s + 多目标跟踪 + 越线计数

## 📋 项目简介

基于 **VisDrone2019-DET** 无人机航拍数据集，微调训练 **YOLOv8s** 模型，实现对行人、车辆等 10 类目标的检测。在此基础上，结合 **BoTSORT** 多目标跟踪算法，对测试视频进行逐帧推理，分配稳定的 Tracking ID，并实现**越线计数**功能。

## 📁 文件结构

```
task2-submission/
├── README.md                          ← 本文件
├── .gitignore                         ← Git 忽略规则
│
├── run_tracking.py                    ← 检测+跟踪+越线计数 主脚本
├── 实验报告.md                        ← 实验报告（MD 格式，可转 PDF）
│
├── results.png                        ← 训练 Loss / mAP 曲线图
├── val_batch0_pred.jpg                ← 验证集预测样例
│
└── output/                            ←（可选）跟踪输出
    ├── tracking_result.mp4            ← 带检测框+ID+计数的输出视频
    ├── cross_events.json              ← 跨越事件日志
    ├── summary.json                   ← 统计摘要
    └── occlusion_analysis/            ← 遮挡分析帧（6张）
        ├── occlusion_analysis_frame_0209.jpg
        ├── ...
        └── occlusion_analysis_frame_0214.jpg
```

## 🔧 使用方法

### 环境要求

```bash
# conda 环境
pip install ultralytics opencv-python numpy lap
```

### 运行跟踪 + 越线计数

```bash
python run_tracking.py \
    --video test.mp4 \
    --model best.pt \
    --line-y 360 \
    --conf 0.35 \
    --device cuda:0
```

### 参数说明

| 参数 | 默认值 | 说明 |
|:-----|:-------|:-----|
| `--video` | 自动 | 输入视频路径 |
| `--model` | 自动 | 模型权重路径 |
| `--line-y` | 360 | 虚拟线 y 坐标 |
| `--conf` | 0.35 | 检测置信度阈值 |
| `--tracker` | botsort.yaml | 跟踪器配置 |
| `--device` | cuda:0 | 推理设备 |

## 📊 实验结果

| 指标 | 数值 |
|:-----|:-----|
| 模型 | YOLOv8s (VisDrone 微调) |
| 训练集 | 1,000 张图像 |
| 验证集 | 200 张图像 |
| 训练 Epoch | 59 (早停) |
| mAP@50 | ~0.26 |
| 测试视频 | 424 帧 (14秒) |
| 跟踪器 | BoTSORT |
| 越线总计 | 6 辆汽车 (下行) |

## 📝 实验报告

详细报告见 [`实验报告.md`](实验报告.md)，包含：
- 模型结构与数据集介绍
- 实验设置（网络结构、batch size、学习率、优化器等）
- 训练曲线可视化
- 视频跟踪结果
- 遮挡与 ID 跳变分析
- 越线计数逻辑与结果
