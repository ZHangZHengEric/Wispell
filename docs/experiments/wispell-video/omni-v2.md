# Wispell Omni V2 全量重建

[模型](../../../model/wispell-video/wispell_video/omni_v2.py) · [训练入口](../../../model/wispell-video/experiments/train_omni_v2.py) · [单测](../../../model/wispell-video/test_omni_v2.py) · [三卡标准流匹配](https://swanlab.cn/@qiaoba/shiyan-video/runs/zjr2kf55)

## 当前基线 · 原生 Codec 与归一化生成头

[单卡训练曲线](https://swanlab.cn/@qiaoba/shiyan-video/runs/nac99pve) · [梯度与尺度测试](../../../model/wispell-video/experiments/test_codec_routing.py) · [音频指标测试](../../../model/wispell-video/experiments/test_audio_scores.py)

本轮从随机参数开始，训练 425,468,555 个参数。图片、视频、纯音乐和视频同期声混合打包。当前块可见，时间主干不参与重建。以下命令在 `model/wispell-video` 下执行，需要准备训练依赖、四份数据清单和 LPIPS 权重缓存。输出目录应为本轮独立目录。

```bash
export PYTHONPATH="$PWD:$PWD/experiments:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest test_omni_v2 test_codec_routing test_audio_scores test_omni_relay
python experiments/train_omni_v2.py \
  --image "$IMAGES" --music "$MUSIC" --video "$KINETICS" --video "$IKEA" \
  --perceptual-cache "$TORCH_HUB" --out "$OUT" --seed 1981 \
  --epochs 20 --length 128 --span 4 --edge 192 --image-repeat 8 \
  --one-jump --paired-audio --independent-codecs --normalized-reconstruction --native-codec \
  --lr 1e-4 --codec-lr 3e-5 --audio-lr 3e-5 --audio-codec-lr 5e-4 --warmup 128
```

每轮 616,000 个位置，单卡每步 128 个位置，共 96,250 次更新。第 8、32 步及每 64 步和末步保存检查点。恢复时同配置追加 `--resume`。若日志超出最近检查点，先归档未保存的尾段，避免重复步号。

### 数据与梯度

- 视觉编码器输出每格 256 维特征。音频每块编码为 32 × 64。每八个位置随机抽一个，原生潜变量直接解码，分别以 RGB MSE、有效波形 L1 更新两套 Codec。
- 视觉和声音分别维护一个全局均方值，初始值为 0.25² 和 1。每步结束用当前有效输入统计更新，EMA 系数 0.02，历史不重复计入。压缩器和历史注意力使用除以 RMS 的网格。两类生成头在解码前乘回同一步的 RMS。推理读取检查点内的 `latent_power`。
- 视觉用 16 个查询压缩到 4096 维。声音头的输入和输出投影采用配对正交初始化，之后分别学习。有声视频将归一化后的视觉条件与声音条件拼接，经 8192 → 4096 的稠密投影融合。两个头读取完整条件，不固定分配通道。
- 每个视觉位置以 25% 概率取 t=0，其余均匀采样。第一遍 DiT 无梯度地从噪声走到 t，第二遍预测速度 v。以当前状态加上 (1−t)v 作为终点，直接对归一化目标计算 MSE。画面使用 MS-STTD + 0.05 × LPIPS，声音使用 L1 + 0.1 × 多尺度频谱误差。
- 主损失经解码器回传到生成头，但不更新 Codec。DiT、视觉压缩器、声音头、融合层、视觉 Codec、音频 Codec 分别按范数 1 裁剪。

### 指标与同步

`train_eval` 复用当前训练步的输出。DiT PSNR 使用采样时刻的预测终点，不能当作固定两步推理或自由生成成绩。Codec 指标只使用抽中的位置。SNR 按有效采样点汇总能量，SI-SNR 先按同一序列内的原始样本去均值并对齐增益，再平均有效样本的 dB 值。RMS 比值为重建 RMS 除以原声 RMS，静音分母为零时跳过。

在已登录 SwanLab 的环境中，等 `metrics.jsonl` 出现后可另开进程运行[指标同步脚本](../../../model/wispell-video/experiments/sync_omni_metrics.py)。同一目录只运行一个同步进程，脚本保存实验 ID 和步数。去掉 `--follow` 可仅同步已有记录。

```bash
python experiments/sync_omni_metrics.py --out "$OUT" --workspace "$WORKSPACE" \
  --project "$PROJECT" --name "$RUN_NAME" --steps 96250 --follow
```

### 方案演变

| 实验 | 配置与观察 |
| --- | --- |
| [配对声音头](https://swanlab.cn/@qiaoba/shiyan-video/runs/wp9salyu) | 第 705 步起改为两套 Codec 独立监督，并清除两套 Codec 的旧优化器状态。 |
| [归一化网格直接解码](https://swanlab.cn/@qiaoba/shiyan-video/runs/rw1quv9q) | 动态尺度同时作用于直解与生成，训练到第 395 步，完整检查点为第 384 步。第 321–323 步复算中，统计量更新抵消了约 88%–105% 的当步直解 MSE 改善。 |
| [原生 Codec](https://swanlab.cn/@qiaoba/shiyan-video/runs/nac99pve) | 同样的前 8 步，视觉直解 MSE 从上轮 0.3091 降至 0.0530，图片 DiT PSNR 从 6.39 提升到 9.86 dB。首步已有差异，只能说明初始尺度更匹配。 |

## 历史实验 · 早期单卡与三卡配置

以下记录保留当时的训练与评估口径。现行训练入口已移除固定训练包评估。

### 12 月 21 日单卡续项

三卡标准流匹配在第 704 步保存后停止。[单卡新训练](https://swanlab.cn/@qiaoba/shiyan-video/runs/hl9om5hb)使用 GPU 1，从相同随机种子初始化，不读取旧权重。复用下方命令的清单，改为单进程、独立输出目录并添加 `--one-jump`。恢复同一实验时同时传入 `--resume --one-jump`。每次优化器更新 128 个位置，20 轮共 96,250 步。比较两轮时应对齐已训练位置数量和固定包指标。

每个视觉位置以 25% 概率取 t=0，其余均匀采样。第一次 DiT 在无梯度下用纯噪声 e 估计初始流速，得到 x=e+t·v(e,0)。第二次从 x 预测流速，得到终点 y=x+(1−t)·v(x,t)。流速损失计算 mean(((y−Z)/max(1−t,1/16))²)，Z 是停止梯度的真实网格。画面监督仍使用解码后的 y。接近终点时误差会放大，两版 loss 绝对值不可直接比较。

`train_jump` 记录实际训练状态的分数，`train/visual_t_zero_fraction` 记录当步视觉位置的零时刻占比。`fixed_train` 仍从纯噪声开始两步重建。

### 早期数据流

每行训练输入是一张图片、四帧静音视频、四帧带声视频或 4000 个 24 kHz 单声道采样点。重建直接使用本块语义。全量指全部训练清单，验证条目和文本不参与。模型有 475,812,491 个参数，不含 Micro 和冻结的 LPIPS。

- 共享视觉 Codec 每帧用步幅 16 的卷积得到每格 256 维特征，除以 0.25 进入流匹配坐标系，解码前乘回。独立可训练的转置卷积、重叠修复和细节解码器输出裁剪到原输入大小的 RGB。
- 16 个可学习查询经过 4 层交叉注意力、自注意力和 SwiGLU。每层宽 512，8 头。最后 16 × 512 经全连接得到一个 4096 维条件。压缩时每块时间坐标从零开始。
- 音频 Codec 每 125 点投影为 64 维，整块 32 × 64。2 层 256 宽 Transformer 压缩到 4096。纯声音和同期声共享压缩器、带因果历史注意力的声音头与解码器。无有效音轨的位置不融合也不算声音损失。
- 同期音画分别 RMSNorm 后拼接，8192 → 4096 再加残差 FFN。两个头都读完整条件。
- 视觉头为 16 层 768 宽 DiT。每层独立调制空间、时间、历史注意力和 SwiGLU。当前四帧可相互关注。单帧跳过块内时间注意力。历史使用显式参考图及同包同来源的更早连续块，禁止当前及未来块。跨来源或跨训练包不继承历史。
- 训练时每块独立采样均匀 t 与同形状标准高斯噪声 e。以 (1−t)e+tZ 为输入，单次 DiT 预测 Z−e。构造插值、速度标签时停止目标梯度，条件与历史保留梯度。视觉头没有基础网格、显式位移、噪声抵消或特征编号。
- 可选的 with_micro、sequence 和 text_logits 对接 Micro。使用自回归接口时以位置 i 的输出预测 i+1。此次没有训练这个接口，不能据此判断自由生成效果。

### 早期损失和运行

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
