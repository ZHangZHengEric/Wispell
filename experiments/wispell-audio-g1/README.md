# G1 无时间编码音频 Flow · 30 分钟 / 50,000 步

这里保留 `FlowG1-NoTime-15L-30min-50k` 相对 [F4](../../model/wispell-video/experiments/audio_flow_causal.md) 的 7 个专用源码和启动文件。两个版本的 Direct 条件布局相同，Flow 的时间模块、训练入口和检查点结构有差别。请在独立目录使用 G1，保持主线 F4 可用。

## 从 Git 还原源码

在仓库根目录执行以下命令。输出目录由 `mktemp` 新建，不会启动训练。训练机上已有实验时，直接查看下面的运行目录即可。

```bash
set -eo pipefail
out=$(mktemp -d)
git archive a0bc105d830937ea1b863d329129e471604390e1:model/wispell-video wispell_video experiments | tar -x -C "$out"
cp -R experiments/wispell-audio-g1/experiments experiments/wispell-audio-g1/wispell_video "$out/"
cp experiments/wispell-audio-g1/run_g1.sh "$out/"
echo "$out"
```

使用完整的 Git 历史以便读取基线提交。进入输出目录后可运行 `PYTHONPATH=.:experiments python3 experiments/train_audio_flow.py --help` 检查 PyTorch 环境和训练入口。

## 接续训练机上的实验

以下位置相对训练机上的 `wispell-audio-fsq/`。模型权重、数据、日志和访问凭据均在 Git 之外。

- G1 源码目录为 `causal20/flowG1-30m-15L-noTime-50k/`。其下的 `FlowG1-NoTime-15L-30min-50k/` 存放 `latest.pt`、`metrics.jsonl` 和 SwanLab 同步状态。先检查已有进程和最近的日志，避免重复启动。若确需继续尚未完成的任务，确认原任务退出并保留父检查点后，从训练根目录运行 `bash causal20/flowG1-30m-15L-noTime-50k/run_g1.sh --resume`。脚本按原配置检查 0、1、2、4 号卡。
- Direct128 使用 `causal20/direct128kh/Direct128-1kh-10ep-halfLR-clip3/epoch-10.pt`。原脚本检查其与 `latest.pt` 为同一文件。
- 训练集为 `causal20/overfit30m-F6B-200ep/data/` 的 10,800 个块。同级的 `source.pt` 为 F6-B 第 73,500 步，仅校验冻结参数与配置。Flow 随机初始化。
- 原有 F4、F5、F6-B 分别位于 `causal20/flow48F4/`、`causal20/flow48F5/`、`causal20/flow48F6B/`。启动还依赖训练机上的 Codec 环境、权重和 tokenizer，路径见 [启动脚本](experiments/launch_g1_stage.sh)。SwanLab 使用训练机已有登录状态。

## 实验口径

- 15 层、宽度 512，普通 LayerNorm。每块用 32 个 Direct 条件位置和 32 个生成位置，最多读取前 16 块。均匀采样的时间只参与构造插值和估计终点，Flow 网络不读取时间。
- 四卡，每卡 512 块，梯度累积 1。每轮 6 次更新，以 50,000 次更新为上限。前 1,000 步线性预热至 5e-5，之后按步数余弦衰减。每 500 步保存，EMA 系数 0.999。
- 使用混合码长。速度 MSE、Mel、波形 MSE、多分辨率 STFT、周期损失的权重分别为 1、0.05、40、1、0.04。周期损失使用选定位置的八步推理结果。
- 时间回归诊断保存在训练机 G1 源码目录的 `time-probe-eight-step/`。回归值来自隐藏特征，仅用于对照真实插值与自生成状态。EqM 仍是讨论中的备选方案。
