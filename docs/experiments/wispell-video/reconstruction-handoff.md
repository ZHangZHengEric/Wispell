# 全模态重建实验交接 · 2026-12-16

## 先看结论

**没有一个检查点同时达到三项 85% 门槛。** 当前阶段仅研究无时间主干的重建。输入为 4096 维，按正式全量数据分布联合训练图片、有声视频、无声视频、视频同期声和纯音乐。所有参数从第一步起端到端更新。正式组至少训练 1024 步，不用四帧平均池化或等价初始化。暂不做自回归。

[完整成绩表](reconstruction-scores.tsv)收录 15 组第 1024 步和 3 组第 4813 步的联合验证。每行来自同一模型、同一检查点、两次 DiT 调用、853 个来源、10668 个窗口和 41042 个位置。视觉列为重建 PSNR 除以同批 Codec PSNR，两者均用 dB 值。验收还保留图片 27.77、有声视频 34.60、无声视频 31.17 dB 的下限，防止通过降低 Codec 得分达标。声音列为 SNR，独立报告。

| 方案 | 步数 | 图片 | 有声视频 | 无声视频 | 同期声 dB | 纯音乐 dB |
|---|---:|---:|---:|---:|---:|---:|
| 共享幅度加运动补偿 `frame_rank_motion` | 1024 | 81.98% | 71.24% | 88.65% | 17.45 | 36.63 |
| 再给首层 FFN 已传系数和位置 `frame_evidence` | 1024 | 82.01% | 71.32% | 88.65% | 17.44 | 36.24 |
| 逐位置网格监督 `frame_cell` | 4813 | 77.75% | 69.03% | 88.54% | 18.79 | 40.23 |

优先跟踪 `frame_rank_motion` 的续训。额外 FFN 输入的视觉净收益很小，音乐下降 0.389 dB。逐位置组跑完第一轮后，固定窗口单步移除 Transformer 使三类画面分别损失 0.056、0.801、1.070 dB。多步提升仍很小，图片条件变弱时仅 4/512 张的种子差异增大。声音头的 FP32、坐标校正和滑动平均均单独报告，不计入上表。

**归档时新增的固定窗口结果**　`frame_rank_local` 已完成 1024 步。与 `frame_rank_motion` 逐步核对，两组训练配置、各模态计数、学习率和流时间分组计数一致，共 131072 个位置。853 个来源各取一个固定窗口，完整模型减去独立训练的局部模型，图片 +0.002、有声视频 −0.011、无声视频 +0.021 dB，三类差距都很小。同期声 −0.002、纯音乐 −0.132 dB。暂未证明 Transformer 在这一预算下有明显的独立画质收益。[配对结果及置信区间](rank-motion-paired.tsv)中见 `rank_local` 对 `rank_motion` 的 `matched` 行。此组仍待完整留出集验证。

## 换机后查看服务器

在新电脑拉取仓库后，从仓库根目录运行以下命令。需要能通过 SSH 别名 `rcrai-4090` 连接原训练机。脚本只读训练记录，无需 PyTorch 或 GPU。

```bash
ROOT=/gfs/zhangzheng/wispell/runs/dit-flow-1215-axpXWa
EXP=model/wispell-video/experiments
ssh rcrai-4090 "python3 - $ROOT/spatial-full20" < "$EXP/snapshot_reconstruction.py"
ssh rcrai-4090 "python3 - $ROOT/spatial-full20 --scores" < "$EXP/snapshot_reconstruction.py"
```

[训练清单](reconstruction-runs.tsv)中的路径相对于 `$ROOT/spatial-full20`。每行的 `logged_step` 来自最后一条完整的 `metrics.jsonl` 记录。它不保证对应步已落盘，也不代表任务仍在运行。`checkpoint_bytes` 为该目录中 `checkpoint.pt` 的大小，横线表示没有这个文件。快照和验证日志位于该训练目录的父目录，续训两行可共享同一份文件清单。已中止的短跑也保留在清单中，不能据此判断模型优劣。

以下路径相对于 `$ROOT/spatial-full20/paired`。12 月 16 日 07:25（北京时间）归档时，1 号卡上的任务和排队脚本均保留。换机后先查日志和 PID，避免重复启动。

| 目录 | 训练日志 | 接下来核对 |
|---|---|---|
| `rank_motion/balanced` | `V.log`、`full.log` | 从 1024 步续训到第一轮。声音头另存衰减率 0.98 的 EMA，评估脚本在 `ema-training/balanced` |
| `local/balanced` | `F.log`、`full.log` | 与 `cell/balanced` 在同一步数比较，判断完整模型能否胜过独立重训的局部模型 |
| `rank_local/balanced` | `RL.log` | 与 `rank_motion/balanced` 对比，保留空间投影、入口 FFN 和局部卷积，移除 Transformer |
| `tiles/balanced` | `HH.log` | 对比更细空间粒度的注意力和 FFN |
| `feedback/balanced` | `runner.log`、`FB.log` | 归档时已排队。等待前两组的固定窗口验证和可用显存。比较 `two` 和 `no_feedback`，再复核 1、2、4、8、16 步 |

每组先看 `verify-组名.log`。固定窗口结果在 `matched1024.log`，模块消融在 `all代号1024.log`，完整留出集在 `whole1024.log`。续训组使用 `verify-full.log`、`full步数.log`、`whole4813.log`。脚本只将有最终报告且四类来源、窗口、位置数全部匹配的两步联合验证收入成绩表。首轮完整覆盖的证据见 [epoch-coverage.json](epoch-coverage.json)。1024 步使用全量数据池，尚未遍历完一轮。

## 在训练机复核一个检查点

仓库保留[模型及评估代码](../../../model/wispell-video/experiments/)、[模型配置](../../../model/wispell-video/experiments/direct-reconstruction/config.json)和[正式训练参数](../../../model/wispell-video/experiments/direct-reconstruction/train_args.json)。训练数据、依赖环境、检查点、优化器状态、原始日志及逐窗口 JSONL 留在训练机。配置文件按原始字节保存，模型配置哈希参与检查点校验。下例在训练机的仓库根目录执行，先只读比较两个已有结果。

```bash
REPO="$PWD"
EXP="$REPO/model/wispell-video/experiments"
ROOT=/gfs/zhangzheng/wispell/runs/dit-flow-1215-axpXWa
cd "$ROOT"
source env.sh
export PYTHONPATH="$EXP:$REPO/model/wispell-video:$REPO/model:$PYTHONPATH"
P="$ROOT/spatial-full20/paired"
python "$EXP/compare_full_split.py" \
  "$P/rank/balanced/quality-frame_rank-1024-whole-2.jsonl" \
  "$P/rank_motion/balanced/quality-frame_rank_motion-1024-whole-2.jsonl"
```

如需在 1 号卡重新评估，先确认资源可用。接续上面的环境，用新目录保存输出，避免覆盖现有结果。

```bash
OUT=$(mktemp -d "$ROOT/recheck.XXXXXXXX")
cd "$OUT"
cp "$EXP/direct-reconstruction/config.json" "$EXP/direct-reconstruction/train_args.json" .
CK="$P/rank_motion/balanced/rank_motion1024.pt"
python "$EXP/audit_reconstruction_target.py" "$CK" --packs 15 --whole --calls 2 > whole1024.log
python "$EXP/audit_all_sources.py" "$CK" --packs 15 > allV1024.log
```

## 结果和代码入口

| 问题 | 实验记录 | 代码或数据 |
|---|---|---|
| 早期残差和流匹配问题 | [五组对照](dit-gain.md)、[流匹配诊断](flow-probe.md) | [消融](flow-probe-ablation.tsv) |
| 有时间主干的历史对照 | [前 500 步](spatial-500.md)、[视觉与声音头](aligned-heads.md) | [固定验证](spatial-fixed.tsv)、[验证曲线](aligned-heads.tsv) |
| 当前无主干结构与复现 | [完整研究记录](direct-reconstruction.md) | [实验组装](../../../model/wispell-video/experiments/aligned_heads.py)、[训练入口](../../../model/wispell-video/experiments/compare_dit_gain.py) |
| 视觉头是否补回缺失信息 | [同预算重训](trained-heads.tsv)、[误差分解](update-alignment.tsv) | [固定窗口消融](adaptive-projection.tsv)、[运动补偿对照](rank-motion-paired.tsv) |
| 全模态重建与梯度竞争 | [1024 步](whole-reconstruction.tsv)、[第一轮](first-epoch.tsv) | [分模态梯度](head-gradients.tsv)、[声音目标梯度](sound-objective-gradients.tsv) |
| 多步、随机性与声音 | [相邻步数](sampling-steps.tsv)、[条件随机性](condition-spread.tsv) | [声音头增益](sound-gains.tsv)、[声音 EMA](wave-ema.tsv) |
