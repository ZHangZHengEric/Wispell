# Wispell · 全模态实时生成模型

Wispell 研究如何让文字、图像、视频和声音共享时间主干，按时间顺序生成，边生成边播放。仓库公开模型配置、训练代码和实验记录。

## Wispell LLM

| 基线 | 结构与进展 |
| --- | --- |
| [Wispell Nano](docs/experiments/wispell-micro/README.md) | 512 维 MoE，作为扩宽和迁移实验的起点 |
| [Wispell Micro](docs/wispell-micro.md) | 4096 维 MoE。已从 4 层扩到 12 层，总参数 2.415B，每个 token 激活约 0.546B |
| [Wispell Mini](docs/wispell-mini.md) | 约 8B 总参数、每个位置激活约 0.58B 的设计方案 |

[语言模型训练指南](docs/guides/training.md) · [早期稠密基线](model/wispell/) · [对话与工具调用基线](model/wispell-2/)

## Wispell 3D

从同一物体的 1–8 张照片重建 3D 网格，输出带 PBR 贴图的 GLB 或带顶点基础色的 OBJ。[模型、数据与实验](model/wispell-3d/)

## Wispell Omni

图片、视频、音乐和带同期声的视频共享时间主干。24 fps 视频每 4 帧与对应声音占一个位置，每秒处理 6 个位置。视觉头和音频头分别还原画面和声音。

[音频 Tokenizer 实验](docs/experiments/wispell-video/audio-encoder-mel.md)研究如何用离散子 Token 重建音频。四卡对照显示，允许 Mel 损失更新编码器后，前 500 步的码本利用率明显改善。

[Omni V2 全模态重建](docs/experiments/wispell-video/omni-v2.md)读取当前块，暂不加载时间主干。实时生成还需要单独评估仅凭历史续写的质量与延迟。

[模型设计](docs/wispell-video.md) · [重建实验](docs/experiments/wispell-video/README.md) · [实现](model/wispell-video/)

[文档](docs/README.md) · [训练脚本](scripts/README.md) · [MIT 许可](LICENSE)
