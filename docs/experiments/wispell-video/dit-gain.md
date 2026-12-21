# Wispell Omni 视觉头的学习效率

2026-12-15。四层 4096 维 Micro 使用配置初始化，未加载语言模型权重。五组共用随机种子 1981 和相同的 codec 结构初始化。启动日志打印引入 D 组标量前的公共权重 SHA-256。所有评估只针对训练样本，包含当前块的条件，采用两步采样。

| 组别 | 视觉目标 | 训练曲线 |
| --- | --- | --- |
| A | 基础网格加 0.05 倍修正 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/ugmf4lot) |
| B | 基础网格加 0.2 倍修正 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/82wc8x67) |
| C | 基础网格加 1 倍修正 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/hfd4npf5) |
| D | 以 0.05 初始化可学习的全局系数 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/n14civmp) |
| E | 去掉基础网格，直接预测流速 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/noxysp6x) |

A–D 采用从噪声一步到 t 的停止梯度轨迹和加权终点损失。E 改用噪声与真值直线插值，目标为真值减噪声，记录在原脚本的 train/grid_mse。E 同时改变了训练状态与输出参数化。五组均保留 MS-STTD、0.05 LPIPS、抽样直解和音频损失。

固定序列按 4 张图片、4 块音乐、4 块有声视频、4 块无声视频拼接。每步更新全部 16 个位置，独立抽取时间和噪声，直解按 1/8 抽样。每 64 步固定条件和噪声做两步评估。基础画面通过同一权重的基础网格单独解码。独立的连续数据短测保留前 64 个不同的真实训练包，每包 128 个位置，图像沿用原采样倍率 8，固定评估前 4 包。两个实验都用 4096 步日程，预热 128 步。短测只覆盖预热期。

## 复现

在训练环境中把 model、model/wispell-video 及其 experiments 目录加入 PYTHONPATH，指定 EXP 为 experiments 的绝对路径。按顺序传入感知模型缓存和四份训练清单。每次只在独立目录运行。

```bash
python "$EXP/prepare_dit_gain.py" fixed "$CACHE" "$IMAGE" "$MUSIC" "$AV" "$SILENT"
python "$EXP/prepare_dit_gain.py" fresh64 "$CACHE" "$IMAGE" "$MUSIC" "$AV" "$SILENT" --stream
for arm in A B C D E; do
  (cd fixed && python "$EXP/compare_dit_gain.py" "$arm" --out "$arm" --offline)
  (cd fresh64 && python "$EXP/compare_dit_gain.py" "$arm" --stream --stop-after 64 --out "$arm" --offline)
done
(cd fixed && python "$EXP/audit_dit_gain.py" A/checkpoint.pt B/checkpoint.pt C/checkpoint.pt D/checkpoint.pt)
```

固定组每 512 步原子替换 checkpoint.pt。如需复核第 1024 步梯度，在覆盖前保留该步文件。诊断在同一批数据的 8 组噪声与时刻上，把流和画面联合损失回传到每个位置的 4096 维条件，按基础网格和 DiT 两路分解。此处的范数不代表优化器实际参数更新量。

第 1024 步 A/B 图片为 31.88/31.89 dB，视频为 36.02/36.54 dB。两路梯度余弦在 −0.045 到 0.020 之间。单批数据的结果不足以判断新样本学习效率。

## 4096 步与持续换样本的结果

[完整的 340 行评估数据](dit-gain.tsv)。两组实验分别核对了全部五个模型的共同权重哈希、逐步模态数量、直解个数、零时刻数量和学习率，全部一致。固定组前 512 步取第 64 步起的八次评估均值。下表每格依次为图片 / 视频 PSNR，单位 dB。

| 组 | 前 512 步均值 | 第 4096 步 | 64 个新包后固定前四包两步重建 | 全部新包训练端点 |
|---|---|---|---|---|
| A | 26.61 / 29.53 | 33.13 / 39.80 | 21.83 / 19.71 | 22.54 / 18.81 |
| B | 26.83 / 29.76 | 33.13 / 39.85 | 21.83 / 19.69 | 22.51 / 18.84 |
| C | 25.88 / 28.04 | 33.07 / 39.59 | 21.54 / 19.55 | 22.37 / 18.89 |
| D | 26.67 / 29.61 | 33.11 / 39.80 | 21.81 / 19.71 | 22.54 / 18.81 |
| E | 10.30 / 13.16 | 23.31 / 23.94 | 8.03 / 8.89 | 10.51 / 10.64 |

每组 64 个新包均含 402 张次图片、6426 个视频块和 1364 个音乐块。训练端点是在随机训练时刻计算的，不能当作固定两步重建。A、B 首次连续三次达到图片 30 dB 和视频 33 dB 都始于第 512 步。B 的最终视频比 A 高 0.045 dB，图片高 0.006 dB。D 的增益最终为 0.0634。B 的第 4096 步音乐和同期声分别为 12.43 和 36.98 dB，E 分别为 12.67 和 39.66 dB。单曲、单视频不足以判定音频整体表现。

第 1024 步各分支的梯度诊断如下。每列依次为图片、有声视频和无声视频。用 8 组噪声和时刻，汇总全部格点对应条件的内积和平方范数。

|组|两路梯度余弦|DiT 与基础路径梯度范数比|
|---|---|---|
|A|0.014 / 0.020 / 0.006|0.052 / 0.066 / 0.042|
|B|−0.021 / −0.044 / −0.014|0.056 / 0.102 / 0.078|
|C|0.006 / 0.006 / 0.005|0.068 / 0.153 / 0.131|
|D|−0.007 / −0.015 / 0.001|0.055 / 0.078 / 0.049|

共享条件受到基础路径的影响更大，未见两路整体强烈抵消。B 的视频基础网格在固定训练末尾仅 20.22 dB，A 为 20.72 dB。基础网格单独退化会放大表观 DiT 增益。放大到 1 虽然使回传比例增加，早期画质却降低。当前选择 B 做全量验证，依据为固定组前期和最终画质略高，且新包短测接近 A。单种子未证明 B 在大数据上更快，保留 A 默认值。

## 单卡全量验证

[5 号卡 B 组 20 轮](https://swanlab.cn/@qiaoba/shiyan-video/runs/68me7u7l)。独立从随机初始化开始，未接续小样本。每 128 步保存并用相同的前四个混合训练包评估。使用上文的清单环境变量和独立目录，恢复时保留相同配置及目录并追加 --resume。

```bash
python "$EXP/prepare_dit_gain.py" full20 "$CACHE" "$IMAGE" "$MUSIC" "$AV" "$SILENT" --stream
cd full20
python "$EXP/compare_dit_gain.py" B --full --out B --epochs 20 --steps 96252 --memory-gib 26 --eval-every 128
```

--epochs 按真实内容位置计算步数。固定组和全量组分别保存最新权重，短测只保留指标。运行输出保留在训练机。
