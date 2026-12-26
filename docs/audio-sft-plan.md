# Wispell 音频生成 SFT 首批下载清单

首轮按有效音频时长分配采样权重，目标为中文歌曲 30%、英文歌曲 10%、配乐 30%、环境音 20%、短音效 10%。这是试验配比，实际数量以验收结果为准。先核对标注，再按需取音频。大小为十进制，不含解压、转码及训练缓存。

| 用途 | 数据源与文件 | 下载量 |
| --- | --- | ---: |
| 中文歌曲 | [Muse](https://huggingface.co/datasets/bolshyC/Muse/tree/main) 的 train_cn.jsonl 和 cn_part01_of_25.tar | 约 9.98 GB |
| 英文歌曲 | [Udio](https://huggingface.co/datasets/blanchon/udio_dataset) 的 data/0000.tar | 约 2.2 GB |
| 配乐 | [MusicBench](https://huggingface.co/datasets/amaai-lab/MusicBench/tree/main) 的 MusicBench_train.json 和 MusicBench.tar.gz | 约 16.89 GB |
| 环境音 | [Clotho v2.1](https://zenodo.org/records/4783391) 的 clotho_audio_development.7z、clotho_captions_development.csv 和 clotho_metadata_development.csv | 约 4.5 GB |
| 短音效 | [SFX Kit](https://huggingface.co/datasets/wyzowl/sfx-kit/tree/main) 全库 | 约 69 MB |

合计约 33.64 GB。只下载一个歌曲分片时，按包内文件名和标注实际匹配，不能假设对应标注前若干行。Muse 文件名以仓库目录为准。下载时记录版本、文件名及校验值。各源独立保存，暂不对外发布混合音频。Udio 的 CC0 仅针对汇编，训练用途需另核实权利。未核清前英文歌曲可暂缓，权重转给中文歌曲。

## 组织与验收

每条记录保存 source、source_id、group_id、task、language、prompt、lyrics、audio_path、start_s、end_s、split、license。歌词缺失时用 null。保留原音频，训练时按 Wispell Video 的 24 kHz 单声道读取。先按原曲或原录音分组切分，再做切段、增强及提示词改写。优先沿用官方划分，无划分的来源按原曲留出验证集。跨源检查重复音频，隔离疑似重复组。

- Muse 使用 style 和 sections 中的 text、startS、endS、desc。先抽听段落边界并核验歌词，再按整段切分。无歌词段不进入指定歌词任务。
- Udio 仅取英文、有有效歌词、提示词非空且人声与歌词相符的样本。缺少时间戳时保留整曲，不能把整首歌词分配给任意短片段。
- MusicBench 用 main_caption 和 location，按原录音合并多个增强版本。先筛纯音乐候选，再检查人声与描述是否一致。
- Clotho 同一录音的五条描述轮换采样。SFX Kit 保留用途和音色信息。剔除静音、解码失败及明显错配的样本。
- 分来源报告匹配率、有效时长、重复率和抽听结果。短音效素材不足时降低采样占比，避免反复训练少数样本。

第二批按缺口补充 [WavCaps AudioSet_SL](https://huggingface.co/datasets/cvssp/WavCaps/tree/main/Zip_files/AudioSet_SL)（36.1 GB，仅学术研究）及 [ProgrammaticAudio](https://huggingface.co/datasets/laion/ProgrammaticAudio/tree/main)（46.75 GB）。MusicCaps 与 MusicBench 来源重叠，首轮跳过。

## 服务器执行记录（2026-12-14）

训练机 GPU 服务器 上的独立目录为 `$WISPELL_ROOT/audio-sft-v1`。Zenodo 在该机返回 403，改用 [gijs/clotho](https://huggingface.co/datasets/gijs/clotho) 的 6 个训练分片（3,839 条、16 kHz，含五条描述，不含原始许可 CSV）。五源共 340 个文件，31,806,698,849 字节。镜像和原版未验证逐样本一致。转换为 24 kHz 不恢复原音频缺失的高频。数据限内部核验，未确认商业使用权。

- `raw/` 为原始文件，`*.tree` 保存下载时的文件名和校验值。初次下载写入 `ranges.log`。后续任务在 `pipeline.log` 记录复核、构建与验收。下载中断后可用同一入口重跑，已完成的文件按 Git blob SHA-1 或 LFS SHA-256 校验。
- `preview5/sample/` 是五类联调样本，使用尚未完整下载的包片段和 Clotho 预览接口的 3 条音频。不能拿预览估算正式语料分布。
- `mixed-v1/` 仅在完整文件校验、构建与抽样回读通过后出现。含 train.jsonl、validation.jsonl、audio/ 和 report.json。以原曲或录音 ID 的稳定哈希约留出 5%，Clotho 仅使用镜像 train，其他官方评估包不参与。采用完整 PCM 哈希去除精确重复，未排除跨源近重复。歌词语言、纯音乐和分段边界仍需听审。
- 每行包含 tools、messages 和独立的音频引用。user.content 为提示词，assistant 使用 content_type=audio、content=<|audio|> 和 reasoning_effort=off。训练用 [load_audio_example](../model/wispell/audio_sft.py) 渲染原版 Agent 模板，在助手的结束标记前绑定保留音频 ID，同时读取 4,000 点一块的单声道波形和有效位。普通纯文本 SFT 不读取音频，不能直接用于声音生成训练。
- [sample_epoch](../model/wispell/audio_sft.py) 按 sample_weight 有放回抽取训练行，权重为目标时长份额除以该来源训练总秒数。每次抽中 Clotho 时随机选择一个描述。短音效只有约五分钟，正式长训练前需要检查重复次数。验证集按原分布逐条读取。

服务器复跑命令（目录内已部署模板、脚本和独立依赖）：

```bash
cd $WISPELL_ROOT/audio-sft-v1
export PATH="$HOME/.local/share/wispell/train-env/bin:$PATH"
export TOKENIZER="$PWD/../runs/micro-4096-z3-1214/init"
bash scripts/audio_sft/run.sh
```

[下载脚本](../scripts/audio_sft/download.py) · [制备脚本](../scripts/audio_sft/build.py) · [验收脚本](../scripts/audio_sft/check.py)

## 第二批音频与中英文 TTS 下载记录

训练机 `rcrai-4090` 的 `/gfs/zhangzheng/wispell/audio-sft-v2` 已启动独立下载。清单共 43 个文件、112,198,898,499 字节，包含说明和标注。未并入第一批训练集。

| 来源 | 范围 | 下载量 | 使用说明 |
| --- | --- | ---: | --- |
| [WavCaps](https://huggingface.co/datasets/cvssp/WavCaps) | AudioSet_SL 分卷、as_final.json 和排除清单 | 36.15 GB | 仅限学术研究，单独存放 |
| [ProgrammaticAudio](https://huggingface.co/datasets/laion/ProgrammaticAudio) | train 下的 26 个 tar | 46.75 GB | CC0，合成音频 |
| [AISHELL-3](https://www.openslr.org/93/) | data_aishell3.tgz，普通话多人朗读，含汉字和拼音 | 19.06 GB | Apache 2.0 |
| [LibriTTS](https://www.openslr.org/60/) | train-clean-100、dev-clean、test-clean | 10.25 GB | CC BY 4.0，保留署名信息 |

TTS 单独保留原文、规范化文本（如有）、语言和说话人 ID，沿用官方划分，开发集和测试集不参加训练。待解包、核对音文匹配及有效时长后再定采样权重。

在上述服务器目录查看 `manifest.json` 和 `ranges.log`。Hugging Face 文件按固定版本及上游哈希校验，OpenSLR 包检查长度和 gzip 完整性，另存本地 SHA-256。下载脚本仅部署在该目录。中断后可在该目录执行以下命令，文件锁防止重复启动。

```bash
nohup flock -n download.lock python3 -u ranges.py >> ranges.log 2>&1 </dev/null &
```

以日志末尾的 `DONE` 和全部 43 个文件的校验结果确认下载完成。

## 普通话参考音色与情感语音

复用 [AISHELL-3](https://www.openslr.org/93/) 的 train 和 test。按官方划分和说话人分组，在组内为目标音频选择转写不同、PCM 哈希不同的参考音频。找不到配对的样本跳过。训练机上的 preview-voice 只用于检查官方测试集片段，不能并入训练。

新增 [CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS/tree/19498e62e6745cf9ec9b69a44b826caa467eac31)，8 个 Parquet 分片，约 3.08 GB。按 [NOTICE](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS/blob/19498e62e6745cf9ec9b69a44b826caa467eac31/NOTICE) 将整批隔离为研究用途。按说话人排序每五人留一人验证。情感与参考音色清单共享音频，统计时只计一次。首轮验证说话人泛化，未按文本隔离。

训练机 audio-sft-v2 下的 voice_queue.py 等待 AISHELL-3 校验完成，再启动其配对和情感数据下载。进度见 voice.log。以下命令供原始文件校验后单独重建，需 numpy、soundfile、soxr 和 pyarrow，输出目录须尚不存在。

```bash
python3 prepare_voice.py AISHELL-3 tts/93/data_aishell3.tgz reference-aishell3
python3 prepare_voice.py CSEMOTIONS research/CSEMOTIONS research/CSEMOTIONS/prepared
```

[制备脚本](../scripts/audio_sft/prepare_voice.py) 输出 24 kHz 单声道 FLAC 和分任务 JSONL。reference_audio_path 为条件输入，audio_path 为目标，均相对输出目录。情感标签来自原始标注。清单未接入音乐训练脚本。
