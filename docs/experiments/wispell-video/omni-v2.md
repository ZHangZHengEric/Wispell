# Wispell Omni V2 全量重建

[模型](../../../model/wispell-video/wispell_video/omni_v2.py) · [训练入口](../../../model/wispell-video/experiments/train_omni_v2.py) · [单测](../../../model/wispell-video/test_omni_v2.py) · [本轮 SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/zjr2kf55)

## 数据流

每行训练输入是一张图片、四帧静音视频、四帧带声视频或 4000 个 24 kHz 单声道采样点。重建直接使用本块语义。全量指全部训练清单，验证条目和文本不参与。模型有 475,812,491 个参数，不含 Micro 和冻结的 LPIPS。

- 共享视觉 Codec 每帧用步幅 16 的卷积得到每格 256 维特征，除以 0.25 进入流匹配坐标系，解码前乘回。独立可训练的转置卷积、重叠修复和细节解码器输出裁剪到原输入大小的 RGB。
- 16 个可学习查询经过 4 层交叉注意力、自注意力和 SwiGLU。每层宽 512，8 头。最后 16 × 512 经全连接得到一个 4096 维条件。压缩时每块时间坐标从零开始。
- 音频 Codec 每 125 点投影为 64 维，整块 32 × 64。2 层 256 宽 Transformer 压缩到 4096。纯声音和同期声共享压缩器、带因果历史注意力的声音头与解码器。无有效音轨的位置不融合也不算声音损失。
- 同期音画分别 RMSNorm 后拼接，8192 → 4096 再加残差 FFN。两个头都读完整条件。
- 视觉头为 16 层 768 宽 DiT。每层独立调制空间、时间、历史注意力和 SwiGLU。当前四帧可相互关注。单帧跳过块内时间注意力。历史使用显式参考图及同包同来源的更早连续块，禁止当前及未来块。跨来源或跨训练包不继承历史。
- 训练时每块独立采样均匀 t 与同形状标准高斯噪声 e。以 (1−t)e+tZ 为输入，单次 DiT 预测 Z−e。构造插值、速度标签时停止目标梯度，条件与历史保留梯度。视觉头没有基础网格、显式位移、噪声抵消或特征编号。
- 可选的 with_micro、sequence 和 text_logits 对接 Micro。使用自回归接口时以位置 i 的输出预测 i+1。此次没有训练这个接口，不能据此判断自由生成效果。

## 损失和运行

速度 MSE、MS-STTD + 0.05 × LPIPS、声音波形 L1 + 0.1 × 多尺度频谱误差相加。每八个位置抽一个位置做视觉 RGB MSE 和有效声音 L1 直解。视觉项目按全局视觉位置数归一化，声音按有效样点或窗口计，直解按抽中有效数计。每次更新全局梯度裁剪上限 1。没有旧版的跨模态衰减、额外基础网格监督或 Codec 间接梯度缩放。

在 model/wispell-video 目录，使用具备训练依赖、媒体清单与 SqueezeNet 权重缓存的环境运行。下列变量为环境对应的文件路径。

```bash
python -m unittest test_omni_v2
torchrun --standalone --nproc-per-node=3 experiments/train_omni_v2.py \
  --image "$IMAGES" --music "$MUSIC" --video "$KINETICS" --video "$IKEA" \
  --perceptual-cache "$TORCH_HUB" --out baseline --epochs 20
```

本轮使用 GPU 1、2、5，长边上限 192，单卡 128 个位置，原片打乱、同来源顺序读取，每次处理至多 4 个连续块。4096 张图片每轮使用 8 次，7696 条视频、72 条音乐。每轮 616000 位置，20 轮向上取整到 32084 步，最后一包补入下一轮 256 个位置。AdamW 预热 128 步，随后余弦衰减。主组、视觉 Codec、声音组峰值学习率依次为 1e-4、3e-5、5e-4。

第 8、32 步以及每 64 步和末步用固定第一个训练包评估并原子替换 checkpoint.pt。同配置加 --resume 恢复。训练端写 metrics.jsonl，本次在线曲线由服务器旁路进程读取指标同步。

- train_interpolated 的 DiT 指标来自带真实信息的插值状态，Codec 指标只用抽中位置。
- fixed_train 使用同一包、同一噪声、真实历史，纯噪声起步，两次 Euler 更新。该包全部位置同时进行 Codec 直解。此指标不代表全训练集均值。
- audit 的 grad 是裁剪后的梯度范数，delta 是首步实际参数变化范数。

第一版在合批时给不同块的压缩器分配了不同的起始时间。单块与合批一致性检查复现后停止了第 5 步旧运行，修正坐标后重新随机初始化。旧运行与修正版的指标分开保留。
