# Wispell Audio Tokenizer 时间因果对照

## 当前音频 Flow 基线 · F4

[训练与验证曲线](https://swanlab.cn/@qiaoba/shiyan-video/runs/4r1rsdw4) · [启动脚本](launch_flow_stage.sh) · [训练实现](train_audio_flow.py)

F4 固定使用 Direct128 第 10 轮结束时的编码器与 Direct（105,470 步，196 个张量）。在训练根目录下，原件为 `causal20/direct128kh/Direct128-1kh-10ep-halfLR-clip3/epoch-10.pt`，启动时的 `latest.pt` 与其为同一文件。实验目录 `causal20/flow48F4` 中保留了独立父权重副本、代码快照和 `run.sh`。Flow 从第 0 步随机训练，种子 41，使用全新的 AdamW 和 EMA。

- 每块 32 个 Direct 条件位置和 32 个生成位置。Flow 在第 3 层读取同段过去最多 16 个块，仅输出生成位置的全潜变量速度。
- 每块独立采样 `t ~ Uniform(0, 1)`。输入为 `(1-t) * eps + t * z`，速度目标为 `z - eps`，在估计终点上加权 0.05 的 Mel 损失。
- 4 个进程，每卡 512 块（4 条 128 块序列），每次前向后更新一次，合计 2,048 块。峰值学习率 5e-5，预热 3,000 步，裁剪 1.5，EMA 0.999，共 10 轮。
- 启动开关为 `FLOW_F4=1`，设置独立的 `RUN_NAME`，按顺序传入四张卡的 UUID 列表、上述 Direct 检查点和训练数据快照。续训时使用该实验的 `latest.pt` 和原有四卡配置。
- 对比 1、2、4、8、16 步流式推理与同一评测中的零步 Direct。F3 使用第 25,000 步的上游权重，F3 与 F4 的差异同时包含上游版本及时间分布的变化。

[304M Flow 四卡训练与 Direct Mel 梯度对照](../../../docs/experiments/wispell-video/audio-encoder-mel.md) · [启动脚本](launch_audio_flow304.sh)

## 正式音频 Tokenizer 训练的 SwanLab 标准

所有 64 子 Token 残差实验沿用同一套图表，包括扩容版。训练启用 `--monitor-fsq`、Mel 监督和每 500 步保存。由一个进程在训练工作目录运行 `bash experiments/audio_standard_monitor.sh "$OUT" "$TORCHRUN_PID"`，使用启动训练的 Python 环境和模块路径。不要再同时启动旧版标量同步脚本。每次续训使用同一输出目录的 `trends.id` 和 `trends.step`。

- 横轴统一为优化器更新步数。每张分组图显示 1、2、4、8、16、32、64 个子 Token 七条曲线。缺失数据留空。
- `train` 记录总损失、轮次、学习率、每秒块数、活跃 ID 数、FSQ 熵和饱和率。
- `loss` 共 8 张图。有历史 context 和无历史 local 分别记录 Direct 和 Flow 的 MSE、Mel。首次更新及每 100 步将所有卡和累积批次的有效块按组统计，按实际块数取均值。各项显示加权前的损失。
- 训练使用随机重置时，local 统计序列和各段首块，context 统计同段中有前序的块。两组来自不同样本。双历史训练按实际执行的两个分支统计。两种训练的 loss 不宜直接相减来估计历史收益。
- `snr` 和 `mel` 共 12 张图。独立 CPU 进程对保存的检查点使用同一段音频、相同编码 ID 和固定噪声，分别开关解码历史，比较 Direct、Flow 1 步、Flow 8 步。点位取检查点步数。SNR 越高越好，Mel 越低越好。

## 早期实验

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

## Dual64 第 40000 步冻结对照与独立诊断

使用原 Dual64 的训练命令，更换独立输出目录，追加 `--flow-only-from "$DUAL/sweep-40000.pt" --max-steps 50000`。使用双卡、全局 2048 块、相同的 100 轮学习率日程和随机历史重置。恢复 AdamW，按原轮内进度跳过已用数据。旧检查点未保留 RNG，训练时的噪声与掩码会不同。仅更新 flow、dec_read 和 base_condition。每次检查对照权重时逐项核对其余参数与起点完全一致。

独立评估进程 `audio_flow_diagnostics.py --refs "$REFS" --codec "$CODEC" --baseline "$DUAL/sweep-40000.pt" small="$DUAL" big="$LARGE" frozen="$FLOW_ONLY"` 使用独立诊断目录。每个训练目录旁需有同名 .pid。评估端读取 latest.pt，也可在诊断目录提供按步数命名的检查点硬链接。将各组的 diag.jsonl 以 diagnostics.jsonl 为名软链接到对应的训练目录，由同一个 sync_audio_dual.py 合入原训练 run。禁止另开诊断 run。若结束步已知，将结束步数写入训练目录的 diagnostics.last，使最后一次日志最多等 10 分钟收齐检查点评估。panel_snr、panel_mel 使用固定 8 段样本，与原短片 snr、mel 区分。

固定 8 段 24 kHz 单声道 8 秒音频（0-ref.wav 到 7-ref.wav，前四段训练、后四段验证），使用两组固定噪声和生成历史。每张图对应 7 种前缀长度。评估用整段 Mel，训练使用每块 Mel。每 1000 步评估，间隔不匹配时不报漂移。

- ID 变化率统计前 K 个位置与上次的差异。熵按固定样本所有 64 个 ID 计算。old_id_mse 用上次 ID 和本次 Direct 重建。
- 残差目标为冻结 Codec 潜变量减 Direct。target_drift 为两次残差差的范数除以上次残差范数。target_cosine 衡量目标稳定性。
- gain_8_vs_* 为对应方法的 Mel 减去 8 步 Mel，正值表示 8 步更好。win_8_vs_* 为两种噪声取均值后 8 段音频中的胜率。
- condition_gain 只把 Flow 的当前 ID 换成另一段的 ID，固定正常 8 步生成的历史、Direct 和初始噪声。错配 Mel 减正确 Mel，正值表示使用正确 ID 有益。replay_rmse 用于核对固定历史回放的数值误差。
- noise_cosine 和 target_cosine_pred 比较 8 步修正与初始噪声、实际所需残差。seed_sensitivity 为两次重建波形差的 RMS 除以原声 RMS。相关性不能直接解释为噪声残留率。

### 指标方向

新建 SwanLab 训练 run 默认在图名末尾标注 ↑ 或 ↓。Mel 和误差越低越好，SNR 和吞吐越高越好。多步收益大于 0 表示改善，胜率用 0～1 小数表示。漂移类箭头只代表稳定程度。随机性、熵、学习率等无单一最优方向的量标为观察。续训保留原 run 的命名版本，原始 JSON 指标键不变。

### 冻结对照结果

[正式组](https://swanlab.cn/@qiaoba/shiyan-video/runs/85jpj8mo)和[仅训练 Flow](https://swanlab.cn/@qiaoba/shiyan-video/runs/afr0e6o1)从第 40000 步比较到第 50000 步。冻结组完成 10000 次更新，最终核对冻结权重完全一致。第 44000～50000 步每千步的 7 个配对检查点，固定 8 段音频、两组噪声、64 个子 Token，8 步 Mel 均值分别为 0.5450 和 0.5359。两组的 8 步 Mel 均在 7 个检查点全部优于 1 步与 4 步。16 个子 Token 时只有 4/7 和 3/7 次同时胜出。

第 50000 步扩大到 12 个初始噪声复测 64 个子 Token。每行按 1、4、8、16、32 步排列。

| 组 | Mel ↓ | SNR ↑ dB |
|---|---|---|
| 联合 | 0.5502 / 0.5488 / 0.5321 / 0.5453 / 0.5625 | 8.14 / 7.45 / 6.73 / 6.19 / 5.86 |
| 冻结 | 0.5462 / 0.5401 / 0.5285 / 0.5489 / 0.5658 | 7.97 / 7.23 / 6.53 / 5.99 / 5.66 |

冻结有微弱的频谱收益，未证明模型容量不足。按原声功率归一化，冻结组 8 到 32 步的波形均方误差从 0.2380 增至 0.2938，跨随机种子的无偏样本方差从 0.0823 增至 0.1386。该方差包含合理的随机细节，不能当作可听噪声强度。固定样本数量有限。

### B 三段音乐冻结对照

从小模型 40000 步分叉。冻结 Encoder、Direct、连续 Codec，只更新 10,206,208 个 Flow 分支参数。用 compare20/final 的 1–3 号原声各 8 秒共 144 块重复训练。保留原码率混合、随机历史重置、每步 2048 块和全量组学习率时钟（--overfit-ref-clock 3835216）。[SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/o34mgx3x) 日志止于 46000，停止时末次写盘没有完成，使用 flow3b/B-ThreeSongs/sweep-45500.pt。eval_audio_three_songs.py 验证冻结权重逐张量相等。64 子 token、种子 71–76，按片段和种子平均。验证音乐取 listen10 的 4、6、7 号，组 ID 与训练清单不交叉。

| B 采样步数 | 训练 Mel ↓ | 训练 SNR ↑ dB | 验证 Mel ↓ | 验证 SNR ↑ dB |
|---|---:|---:|---:|---:|
|1|0.3120|11.28|0.7109|1.69|
|4|0.2110|15.30|0.7482|0.99|
|8|0.2045|15.79|0.7664|0.66|
|16|0.2148|15.75|0.7719|0.62|
|32|0.2297|15.69|0.7724|0.59|

8 步时起点训练/验证 3.52/5.58 dB，全量仅训 Flow 50000 步检查点为 3.91/5.93 dB。两组加训预算不同。B 可适应新噪声，验证曲目重建退化。生成残差与目标的余弦相似度在训练片段为 0.971，在验证片段仅 0.071。小样本结果不支持直接归因为容量不足。
