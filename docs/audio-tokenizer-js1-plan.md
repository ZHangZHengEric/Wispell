# js1 音频 tokenizer 数据计划

2026-12-25 盘点。源目录为 js1 的 /data2/remm_train_raw_data/raw_data_for_asr。目标为 rcrai-4090 的 /gfs/zhangzheng/wispell/audio-tokenizer-js1-v1，暂未创建。当前仅 CSEMOTIONS 正在传至 audio-sft-v2/research/js1/CSEMOTIONS。保留原始标注和许可，不制作指令，不启动训练。

## 首轮选择

除 AISHELL-3 位于 data1_raw_data/aishell3 外，下表目录都相对 raw_data_zhangzheng。每个来源抽取 24 个 WAV 读取头部，样本采样率不代表全库。容量采用十进制。优先级体现声学覆盖和传输成本，许可仍须分别核实。

| 顺序 | 目录 | 盘点 | 选择与用途 |
|---|---|---|---|
| 0 | CSEMOTIONS | 4,160 条，3.52 GB，抽样 48 kHz | 真实情感语音、气声和音高变化。研究隔离。核验后复用已有复制件 |
| 0 | AISHELL-3 | 63,262 train、24,773 test，CSV 路径全部匹配 | 本地缺说话人字段，样本为 44.1 kHz。官方包已在下载，首轮只取一个版本，test 不用于训练 |
| 1 | OpenDataLab___VocalSound/data_44k | 21,024 条，8.24 GB，抽样 16/44.1/48 kHz | 优先原生高采样率，笑声、咳嗽、喷嚏等短促非语言声音。保留人员分组及许可 |
| 1 | UrbanSound8K/OpenDataLab___UrbanSound8K/audio/UrbanSound8K | 8,732 条，7.09 GB | 交通、机械、警报，保留官方 fold 和原始录音 ID，部分文件需用 libsndfile 确认 |
| 1 | OpenDataLab___ESC-50/ESC-50-master | 2,000 条，0.88 GB，抽样 44.1 kHz | 优先作为固定评测，保持整库不训练，按原录音排除其他来源重复，整库非商业限制 |
| 1 | OpenDataLab___MUSAN/audio/musan/noise | 930 条，0.72 GB | 稳态和非稳态噪声，保留 LICENSE，限制窄带样本 |
| 2 | MECAT-Caption | 38,406 条，抽样 WAV 均为 16 kHz | 对比同名 FLAC 的有效频宽，保留较好版本，按混合类型先取最多 10 小时 |
| 2 | audioset-with-grounded-captions | 1,764,133 行，目录约 209 GiB | 与 MECAT、WavCaps 按视频 ID 和时间段去重，再分层抽取最多 20 小时，先不整库传 |
| 2 | OpenDataLab___MUSAN/audio/musan/music 和 speech | 660 和 426 条 | 窄带补充，已有音乐丰富，首轮不传 |
| 2 | ASCEND、librispeech_asr、data1_raw_data/aishell4 | ASCEND 12,314 条，LibriSpeech clean 训练清单 132,553 条 | 按需补充中英混说、英语、远场会议。LibriSpeech 与 LibriTTS 保留同源隔离 |

MECAT、AudioSet、ASCEND、LibriSpeech 各核对清单头部 128 个重映射路径，未全量解码。暂缓用户录音、车内业务数据、来源或许可不明的音频。多个 VAD、滑窗和转码版本不重复引入。第二阶段根据首轮失真选择，不按库大小排序。

## 执行与验收

1. 首轮四项新增 WAV 约 16.93 GB。先用 256 MB 测速，两台机器的共享盘账号映射不同，沿用已授权的 SSH 双端管道，不调整目录权限。按小包传输，逐文件记录来源、大小和 SHA-256，失败只重传缺失或损坏项。训练盘原有文件不覆盖。
2. 独立维护来源目录、许可、原始 ID、分组、时长、声道、采样率、解码结果。先按原录音、说话人或会话隔离，再切块。按官方划分保留测试集，无划分的按组确定性留出验证集。跨集冲突优先保留评测；对照现有 mixed-v1、视频音轨和钢琴清单去重。
3. 解码检查截幅、静音、非有限值、异常时长和左右相消，保留自然响度。按需转 24 kHz 单声道 FLAC；保存原始频宽标识。按 4,000 采样点计有效块，单独报告不足一块和尾部丢弃量。保留短音效起音，不无缝拼接无关文件。
4. 独立输出 train.jsonl 和 validation.jsonl，含 split、audio_path、start_s、end_s。使用 train_standalone_codec.sources/load 和 train_audio_flow.Clips 实读验证。按总有效块控制混合，统计原有 manifests 中视频和钢琴贡献，不能仅改 SFT 权重。每份数据仅引用一次，避免参考音色清单和情感清单双计。
5. 同初始化、随机种子、码率、步数和有效音频预算对比原配方与新增配方。首轮按可用量取最多 20% 新数据，单一短音效来源不超过总块数 5%，不足回填基线。固定盲听片段并逐类报告多分辨率 STFT、Mel 误差、波形信噪比、起音拖尾、分块接缝。高频误差仅对原生带宽足够的录音统计。优先检查新场景改善及歌曲、钢琴和语音退化，出现明显回退先调整比例再扩量。
