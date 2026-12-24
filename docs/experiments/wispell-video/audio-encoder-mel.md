# Direct Mel 梯度与音频码本坍塌

**在这套 304M Flow 配置中，保留 Direct Mel 到离散编码器的梯度。** 第 500 步，恢复这条梯度的模型激活了 3,434 个 ID，码本熵为 8.98 bit。阻断这条梯度的模型只激活了 69 个 ID，熵为 0.56 bit。

[阻断组记录](https://swanlab.cn/@qiaoba/shiyan-video/runs/5vrxsswv) · [恢复组记录](https://swanlab.cn/@qiaoba/shiyan-video/runs/3fssfj9x) · [原始指标摘录](audio-encoder-mel.tsv) · [历史实验与指标定义](../../../model/wispell-video/experiments/audio_flow_causal.md)

## 如何判断编码器有没有学到东西

两组都计算了 Mel 损失。唯一改变的训练选项是 `--decoder-only-mel`，它控制 Direct 分支的 Mel 梯度能否经当前和历史的量化特征传回 Encoder。两组从相同随机权重出发，初始化哈希相同，首步总损失均为 2.46046，首批熵均为 8.2005 bit。

下表取第 201～300 步间每 10 步记录一次的 10 个观测值的中位数。每个观测覆盖当次优化更新的有效块。

| 训练指标 | Encoder 仅接收 Direct MSE | Encoder 同时接收 Direct Mel |
|---|---:|---:|
| Direct 潜变量 MSE | 0.96166 | 0.96414 |
| Flow 速度 MSE | 1.27959 | 1.28620 |
| 两分支混合的未加权 log-Mel 误差 | 1.30323 | 1.16441 |
| 批内码本熵（bit） | 2.10 | 9.66 |
| 批内活跃 ID 数 | 369.5 | 4,001.5 |
| Encoder 裁剪前梯度范数 | 0.01498 | 0.12724 |
| 量化前绝对值超过 4 的比例 | 2.53% | 0.70% |

两个 MSE 接近时，编码器的表现已经明显分化。只看平均回归误差会漏掉这个信号。量化前激活进入 tanh 饱和区时，回传梯度会衰减。阻断组在第 1,160 步只使用一个 ID，饱和比例达到 72.56%，第 1,280 步停止。现有对照无法确定是解码器先忽略 ID，还是编码器先饱和。

| 优化步 | 阻断组熵（bit） | 恢复组熵（bit） | 120M 参考组熵（bit） |
|---:|---:|---:|---:|
| 100 | 3.94 | 7.65 | 7.32 |
| 300 | 0.99 | 10.23 | 6.08 |
| 500 | 0.56 | 8.98 | 6.86 |

120M 的模型规模和训练配置不同，只作参考。两个 304M 组的共同观察区间截至第 500 步，使用一个随机种子。该结果支持早期码本利用率改善。长期稳定性、音质提升和视觉任务上的适用性仍需分别验证。

## 模型和训练

冻结连续音频 Codec。每块包含 4,000 个 24 kHz 单声道采样点，编码后得到 32 × 128 的连续潜变量。离散编码器输出最多 64 个子 Token，FSQ 共享 8,192 个 ID。Direct 估计潜变量，Flow 学习真实潜变量减去 Direct 估计的残差。Flow 采用 24 层、宽度 1,024，共 304,294,468 个参数，模型共 346,340,433 个可训练参数。

每块等概率选择一个分支，按全局有效块数平均。下表为恢复组的梯度路径。

| 分支 | 该块损失 | 更新模块 |
|---|---|---|
| Direct | 2 × 潜变量 MSE + 0.2 × Mel | Encoder、Direct |
| Flow | 速度 MSE + 0.05 × Mel | 仅 Flow |

Mel 项将预测的干净潜变量恢复尺度，经冻结的 Codec 解码，比较多尺度 log-Mel 频谱的 L1 误差。Flow 使用随机时刻的速度估计终点。它的训练 Mel 与从纯噪声多步采样得到的评估 Mel 口径不同。

- 全量训练目标 100 轮，种子 41，学习率峰值 3e-4，预热 3,000 步。每卡 128 块，四卡累积 4 次，每次更新通常覆盖 2,048 块。
- 序列长 128 块，每层历史读取最多访问同段前 16 块。每块额外重置历史的概率为 1/12。
- [四卡启动脚本](../../../model/wispell-video/experiments/launch_audio_flow304.sh)使用服务器的训练目录布局和外部数据。需将脚本、同目录训练与监控模块及 wispell_video 包放入独立实验目录。为复现阻断组，使用全新目录并在训练参数中追加 `--decoder-only-mel`，保留 `--isolate-flow`。不要覆盖已有输出目录。
- [梯度与历史测试](../../../model/wispell-video/experiments/test_causal_audio.py)检查两个分支的梯度范围和滑窗边界。启动脚本会对两种 Mel 开关状态分别检查。

## 复核指标

TSV 中的 `304M_mse`、`304M_mse_mel` 指 Encoder 接收的监督，`120M_reference` 是参考组。各组保留首步及每 10 步的训练日志，截止第 500 步。熵按当批实际保留的子 Token 统计，理论上限为 13 bit。高熵本身不能证明 ID 携带了有用内容，还要结合打乱 ID 后的重建变化、固定样本的 Mel、SNR 和听感判断。

在仓库根目录复核中位数可运行以下命令。

```sh
python3 - <<'PY'
import csv
from statistics import median

with open("docs/experiments/wispell-video/audio-encoder-mel.tsv") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
for run in ("304M_mse", "304M_mse_mel", "120M_reference"):
    group = [r for r in rows if r["run"] == run and 200 < int(r["step"]) <= 300]
    assert len(group) == 10
    print(run, {k: median(float(r[k]) for r in group) for k in group[0] if k not in ("run", "step")})
PY
```
