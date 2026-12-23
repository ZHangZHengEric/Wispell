# Wispell Audio Tokenizer 时间因果对照

两个实验共享冻结的第 19968 步连续 codec、8192 个 FSQ 组合、每秒 6 块和等概率 4、8、16、32 个子 ID。每卡 512 块，两卡 DDP，20 轮。新模型从随机参数开始，使用整块连续潜变量的流速均方误差。每次优化只做一次带梯度的流匹配前向。序列之间清空 Transformer 历史。

| 运行 | 可训练参数 | 时间上下文 |
|---|---:|---|
| [独立块](https://swanlab.cn/@qiaoba/shiyan-video/runs/juvub9e1) | 31,117,061 | 无 |
| [时间因果](https://swanlab.cn/@qiaoba/shiyan-video/runs/ecu78ucu) | 31,482,629 | 当前块和最多 127 个历史块 |

## 训练

在包含 experiments 和 wispell_video 的 Python 搜索路径中运行。两卡必须位于同一主机，第一轮的共享内存潜变量缓存约 30 GiB。

```sh
torchrun --standalone --nproc-per-node=2 experiments/train_audio_flow.py \
  --sequence 128 --span 257 --batch 512 --tokenizer "$QWEN_MUSIC_TOKENIZER" \
  --codec "$CODEC" --manifests "$MANIFEST_ARGS" --audio-set "$MIXED" --out "$NEW_RUN"
```

每段读取至多 256 个目标块，另取一块左侧上下文预热连续编码器。每条序列最多 128 块，遇到新片段或缺失块会重新开始。序列尾部不足时可以接下一段，不能跨边界读历史。末批填充不参与损失。顺序和读取跨度与独立块版不同，速度需在相同缓存阶段比较。

## 数据流

编码器第一层和流匹配解码器第三层之后各插入一次时间注意力。按槽位沿时间轴读历史，其余层在块内混合槽位。解码历史包含已保留的 FSQ 值、可见标志和连续潜变量。训练中并行读取严格更早的真实潜变量，推理中读取已生成的潜变量。窗口中每项带相对时间偏置。

MusicMarkers 从方案 B 的 added_tokens.json 读取控制 ID，训练时从数据边界构造控制序列并转换为两路共用的掩码。流式 AudioStream.control 接收 music_start 和 music_end，encode 和 decode 接收 music_frame。控制 ID 不占 FSQ 词表，也不作为声学特征。每个独立流使用独立实例，首块无需等待未来帧。

## 对照口径

probe 使用首个固定的 16 块训练片段、种子 71、8 步采样。时间因果模型逐块用自己的输出续接。该片段不覆盖完整 128 块的长程效果。训练吞吐统计有效块，包含读数据、编码和分布式等待。bench_causal_audio.py 单卡合成张量测试仅计训练核心。

## G 加随机历史起点，双卡 1000 轮

[正式训练曲线](https://swanlab.cn/@qiaoba/shiyan-video/runs/ywekfnbv)。冻结连续 Codec，随机初始化 35,677,445 个可训练参数。每块以 25% 概率使用全零输入和模式标记直接回归干净潜变量，其余使用均匀时间采样的流速监督。两种模式均增加权重 0.2 的多尺度 log-Mel 误差。前缀长度以 75% 概率从 1～32 均匀抽取，另有 25% 概率保留全部。每块以 1/12 概率额外重置历史，同时切换至冷启动的连续编码结果。

在 model/wispell-video 下运行。REFS 指向包含 1-ref.wav、2-ref.wav 和 3-ref.wav 的目录，每段为 24 kHz 单声道 8 秒。全量缓存需要约 87 GiB 共享内存，另需为数据加载器预留空间。

```sh
PYTHONPATH="$PWD:$PWD/experiments:$PYTHONPATH" torchrun --standalone --nproc-per-node=2 experiments/train_audio_flow.py \
  --codec "$CODEC" --manifests "$MANIFEST_ARGS" --audio-set "$MIXED" --out "$NEW_RUN" \
  --tokenizer "$QWEN_MUSIC_TOKENIZER" --sequence 128 --span 257 --batch 1024 --accum 5 \
  --epochs 1000 --warmup 2000 --peak-lr 0.0006 --save 500 --log-every 10 --seed 41 \
  --workers 8 --id-embedding --prefix-mix --schedule det --reset-prob 0.08333333333333333 \
  --mel-weight 0.2 --monitor-gpu --sweep-refs "$REFS"
```

每次更新通常覆盖 10240 块，尾批按有效块数归一化。每 1000 步评估固定短片段，每 10000 步评估三首歌的 1～32 个前缀和后缀打乱对照。训练脚本将数值写入 metrics.jsonl，服务器另行同步至 SwanLab。仓库不含服务器凭证、原声或权重。
