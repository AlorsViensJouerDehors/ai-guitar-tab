<div align="center">

# 🎸 ai-guitar-tab

**面向强多模态大模型（Multimodal LLM）的 AI 扒吉他谱 Agent Skill 与声学探针工具链（直出 `.gp5`）**

[English](./README.md) | [**简体中文**](./README.zh-CN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](./requirements.txt)
[![Agent Skill](https://img.shields.io/badge/Agent_Skill-SKILL.md-8A2BE2.svg)](./SKILL.md)
[![Output](https://img.shields.io/badge/Output-Guitar_Pro_5_(.gp5)-success.svg)](./references/tab_json_schema.md)

</div>

---

`ai-guitar-tab` 是一个将 **Agent Skill 工作流（`SKILL.md`）** 与 **5 个 Python 声学探针 / 指板规划 / Guitar Pro 编译工具**合体开源的 AI 扒谱项目，目标是从原曲音频（`.flac` / `.mp3` / `.wav`）产出真正能放进 TuxGuitar / Guitar Pro 练琴的 **`.gp5` 吉他谱与贝斯谱**。

---

## ⚠️ 写在最前面（项目边界）：为什么单靠算法精准测出吉他和弦依然是“天方夜谭”？

先把真实边界摊开说透：**直到今天，想靠纯算法从混音原曲里“一键完美还原”吉他按的是什么和弦、用的什么把位，依然近乎天方夜谭。**

如果你试过市面上各种音频转 MIDI 或自动扒谱工具，一定踩过吉他声学最致命的三个物理坑：

1. **过载 / 失真 / 合唱效果器的泛音灾难**：电吉他一挂上过载、失真或浓重的 Chorus（例如后朋克、独立摇滚、金属），二倍频（高八度 `+12` 半音）和三倍频（纯五度 `+19` 半音）的能量经常比基频 $f_0$ 还要猛！纯音高检测算法极易产生严重的**八度错觉（Octave Error）**，或把泛音误判成真实按弦音。
2. **六根弦的“同音异位”灾难（指板简并性）**：钢琴上一个 `E4` 只对应唯一琴键；但在吉他指板上，同一个 `E4` 可以是 **1 弦空弦、2 弦 5 品、3 弦 9 品、4 弦 14 品、5 弦 19 品**！算法就算测对了音高，也不知道手能不能按得过来、更不知道原曲到底是高把位封闭和弦还是低把位开放空弦共鸣。
3. **高湿混响与分轨串音**：大混响会把拨弦起音（Onset）糊成一片，导致自动量化切出满屏碎十六分噪点；同时重失真吉他的高频经常被 `Demucs` 甩一部分进 `other` 轨。

### 本项目的核心哲学：强烈推荐用「多模态能力极强的大模型」来驱动

* **明确边界**：本项目**不是**一个“敲一行命令就能直接拿去发表完美曲谱”的黑盒神仙脚本。如果不接入多模态大模型、只跑自动转写初稿，你拿到的依然只是一份粗糙草稿。
* **真正挑大梁的是多模态大模型本身**：我们强烈推荐使用**原生多模态感知能力极强的模型**（必须能够**原生直接听 `.wav` 音频切片**、**直接看翻弹手型截图/视频帧**，例如 Antigravity 中的高阶 Gemini 多模态模型等）来运行本 Skill。
* **这套工具链解决什么问题**：纯大模型没法凭空算准毫秒级鼓轨节拍回归、没法肉眼看穿 48-bin 频谱泛音比，也没法手搓二进制 `.gp5` 文件。`ai-guitar-tab` 相当于给顶级多模态大模型装上了 **“声学显微镜 + Viterbi 指板动态规划器 + 声明式 `.gp5` 编译器 + 左右耳立体声 A/B 复听质检台”**——让大模型像真正的人类扒谱师一样：**慢放精听 → 探针消歧 → 结构化写谱 → 合成对轨 → 听出八度/错音并自我修正**。

---

## ✨ 闭环工作流架构

```mermaid
flowchart LR
    A["原曲音频 (.flac/.mp3/.wav)"] --> B["1. audio_prep.py\nDemucs 六分轨 + 0.01 BPM 线性拟合\n+ 4 小节重复段落结构图"]
    B --> C["2. transcribe_notes.py\nBasic Pitch ONNX + SwiftF0 F0\n(初稿数据雷达，左右双通道)"]
    B --> D["3. 多模态精听 + 声学显微镜\n0.7x 不变调带节拍器切片\n+ 48-bin chord-probe 和弦探测"]
    C --> E["4. 多模态大模型结构化写谱\n声明式 tab.json\n(patterns + arrangement)"]
    D --> E
    E --> F["5. fretboard_solver.py + gp_tool.py\nViterbi 指板指法求解\n-> 编译校验 .gp5"]
    F --> G["6. 双指标量化 + 立体声 A/B 终验\nChroma & 八度 CQT + onset/roll F1\n左耳原曲 / 右耳合成谱复听"]
    G -- "触发八度告警或听感不咬合" --> D
```

### 内置 5 把核心 CLI 武器（`scripts/`）

| 脚本工具 | 为多模态大模型提供的核心能力 |
| :--- | :--- |
| **`audio_prep.py`** | • **`separate` / `analyze`**：内置 `htdemucs_6s` 六分轨分离（独立拆出 `guitar`、`bass`、`drums`、`other` 等并自动落盘缓存；缓存键含 `--shifts`/`--overlap`/`--segment`/后端，改参不会静默命中旧缓存），基于**纯鼓轨活跃区连续节拍线性回归**消除帧量化误差（达 `0.01` BPM 精度），自动提示降调调弦并聚类全曲 4 小节重复段落（`A/B/C...`）。可选 `--beat-backend beat-this` 接入 **Beat This!**（CPJKU，代码与权重 MIT，权重不打包、用户自装 `pip install beat-this rotary-embedding-torch`，`small0` 约 8MB 首次自动下载）做节拍/重拍跟踪，装不上自动回退内置 librosa 网格并在报告中注明原因。<br>• **`listen`**：扒谱听音神器！切出 `<=35s` 的 22kHz 轻量 WAV（确保多模态模型 100% 完整读取不截断），支持**不变调慢放（`--speed 0.7`）**、**叠加节拍器 Click** 以及混入 `other.wav` 泄露吉他。<br>• **`chord-probe`**：**精确八度和弦探测仪**！将多遍重复小节做 48-bin（`E2–D#6`）CQT 频谱平均，用理想泛音模板对高/低八度候选和弦打分排名（`--harmonic-profile geom|clean|distorted` 默认 `geom`，`--bank core|full` + 复杂度先验，可选 `--bass-audio` 贝斯根音软先验），输出按（根音，品质）去重并给出 top1–top2 **margin 三档置信**（`<1` 不可判 / `1–4` 候选集 / `>=4` 可采信），专治 `A5` vs `Asus4`、`D` vs `Dm` 与高低八度归属疑难杂症。 |
| **`transcribe_notes.py`** | 基于 **Spotify Basic Pitch (ONNX)** 提取复音初稿并自动过滤 `+12/+19/+24` 半音失真泛音幽灵；`--f0` 单音追踪默认 **SwiftF0**（MIT，132KB ONNX，懒加载、TorchCREPE 回退）并将音符置信融合进初稿；`--channel both|auto` 左右声道分别转写再合并去重（硬声像双吉他不再被 mono 混音塌缩）；`--multi-grid` 按小节在八分/十六分/三连音/swing 网格间选格；`--engine muscriptor|external` 可选用户自装后端（不打包权重）。 |
| **`fretboard_solver.py`** | **Viterbi 动态规划指板指法优化器**：综合把位移动代价、`<=4` 品跨度限制与空弦偏好自动分配最佳弦品；支持一键在不同调弦（`standard`、`drop_d`、`eb_standard`、`d_standard` 等）或目标把位间重新编配指法（`revoice`）。 |
| **`gp_tool.py`** | • **`build` / `inspect` / `validate` / `ascii`**：将大模型极易读写精修的声明式 `tab.json`（`patterns + arrangement`）编译为 100% 兼容 TuxGuitar / Guitar Pro 5~8 的 `.gp5`，内置每小节拍数严格校验、多语种曲名防乱码转写与清晰的 6 线 ASCII 谱预览。<br>• **`render` / `verify`**：自动探测本地 FluidSynth + `.sf2` 音色库渲染真音色（未安装时自动无缝切换内置物理拨弦合成器兜底），输出 **`12-bin Chroma`（音名吻合度）+ `48-bin Octave-CQT`（含八度精确吻合度）** 双指标、辅助 **`onset_f1` / `roll_f1`**（抓漏扫弦/多音）、active-only 双报与 **左耳原曲 / 右耳合成谱立体声 A/B WAV**。verify 是烂谱过滤器不是好谱证明：音名对但高/低一个八度抛 `[!] OCTAVE WARNING`，对齐滞后 `>100ms` 抛 LAG WARNING，静音小节剔除不计 0 分。<br>• **`export`**：零新依赖导出 **MIDI**（弦=通道版，string/fret 可往返恢复；`--track-channels` 出播放版）、**MusicXML 4.0**（TAB 谱表 + `technical string/fret` + 和弦 `harmony` 标签）与 **alphaTex**（alphaTab 文本格式）。<br>• **`preview`**：单文件 HTML 谱面预览（离线可开）：逐小节 **confidence 色条 + 低置信过滤**、和弦/段落标签、点击小节 WebAudio 拨弦试听、整轨播放高亮跟随、40–160% 变速。<br>• **`practice`**：慢练音频生成：`--bars 81-88 --tempo 0.5,0.7,1.0 --repeat 2` 按谱面重渲染（音高天然准确），带节拍器 click、预备拍与速度爬坡 loop，可 `--split` 按速度分文件。 |
| **`tab_pipeline.py`** | 一键串联分轨、节拍结构分析、初稿转写、`.gp5` 编译、双指标 A/B 对轨与 ASCII 预览，快速拉起单曲扒谱工作台。 |

---

## 🆕 新功能说明（双通道、导出、HTML 预览、慢练、verify 解读）

这些都是围着同一条闭环的工具，不是“一键扒谱”的新承诺。自动初稿依然只是草稿；让它变成谱的，依然是上面的多模态精听 + 探针 + A/B 复听闭环。

### 双通道转写（硬声像双吉他）

mono 混音会把左右硬声像的两把吉他塌缩成一份糊涂草稿——在我们内部测试素材里，这是双吉他副歌段最大的召回损失。`transcribe_notes.py --channel both` 左右声道分别转写再合并去重；`--channel auto`（`tab_pipeline.py` 的默认）在**任一 4 小节窗**立体声强分离（L/R 相关 `<0.6` 或 side/mid `>-6dB`）时触发——全曲相关会被短双吉他段稀释。摘要里的 `dual_guitar_gate` 按 0.5 拍 slot（slot8）音符集合逐窗分级：独占占比 `>=0.45` 且 `>=12` 音/小节**再加**立体声确认才是*强*拆轨建议（`split_suggested_bars`）；独占/密度过线但立体声不强只是*弱提示*（`weak_hint_bars`，人工复核、不要自动拆）。校准警告：阈值只来自两首歌（1 个双吉他副歌的 4 个阳性窗 + 1 首近 mono 歌），是最大间隔规则而非统计校准——强/弱两级就是为第三首歌留的缓冲。单独跑 `transcribe_notes.py` 时默认仍是 `--channel mono`，需要显式传 `both|auto`。

### 导出：MIDI / MusicXML / alphaTex（零新依赖）

```bash
python scripts/gp_tool.py export "final.tab.json" --format all -o "final"
```

MIDI 默认一弦一通道（按轨+弦分配），string/fret 指法可往返恢复；`--track-channels` 出播放版。MusicXML 4.0 带 TAB 谱表 + `technical string/fret` + `harmony` 和弦标签。alphaTex 输出 `fret.string.duration` token（和弦标签/推弦以注释形式）。逐小节 confidence 在这三种格式里都没有标准位置；`--include-confidence` 只在你显式要求时以非标准 direction words 写进 MusicXML。

### HTML 预览（单文件、离线可开）

```bash
python scripts/gp_tool.py preview "final.tab.json" -o "final-preview.html"
```

单个自包含 HTML、无外部引用：逐小节 confidence 色条 + 低置信过滤、段落/和弦标签、点击小节 WebAudio 试听、整轨播放高亮跟随、40–160% 变速。想保留 confidence 数据就喂 `tab.json`（不要喂 `.gp5`）。它是审谱界面，不是 Guitar Pro 替代品。

### 慢练音频（按谱面重渲染）

```bash
python scripts/gp_tool.py practice "final.tab.json" \
  --bars 81-88 --tempo 0.5,0.7,1.0 --repeat 2 -o "practice_81-88.wav"
```

按谱面重渲染，每个速度下音高都天然准确（不是把原曲做变速拉伸）。带节拍器 click、重音预备拍（`--count-in`、`--no-click`）、速度爬坡 loop，`--split` 或 `-o` 里写 `{tempo}` 可按速度分文件。tempo 接受倍率、百分比或 BPM。

### 怎么读 `verify`：它是烂谱过滤器，不是好谱证明

我们在自有素材上做的扰动实验把话说得很直白：5–10% 音高错可以测不出来、和弦品质全错只掉几分、漏 30% 扫弦 Chroma 几乎不动、把位和力度它根本看不见、全局半拍错位会被 `--auto-align` 吸收。分数过关只代表“没测出系统性错误”，永远不代表“这谱是对的”。新加的辅助指标就是为此存在的——要合起来读：

| 信号 | 抓什么 | 怎么读 |
| :--- | :--- | :--- |
| `Pitch/Chroma (12-bin)` | 音名/和弦根音错 | 只是头条分；漏扫弦会被平均掉 |
| `Octave-CQT (48-bin)` + shift | 八度归属错 | `[!] OCTAVE WARNING` 要求逐小节 shift 众数恰为 `+-12` 半音且占比 >=60%（逐小节 shift 是 0/-12 双峰，均值无意义）；无此一致性时 gap 大多半是明亮音色 vs 合成器的差别——先跑 `+12`/`-12` 变体对照再决定移不移八度 |
| `onset_f1`（precision/recall） | 多音/漏音的起音 | precision 低 = 谱里多了起音；recall 低 = 漏了起音；两者都 `>=0.8` 但 Chroma 一般 = 节奏对、音高错 |
| `roll_f1` | 音高+时间占用 | Chroma 的帧级补充；roll 低 + Chroma 高 = 音对、位置/时值错 |
| active-only vs 头条分 | 整小节缺失/多余 | 头条低 + active-only 高 = 查 `missing_bars`/`extra_bars`，不是每个音都错。静音小节剔除计分，永不记 0 分 |
| lag / tuning 告警 | 对齐与调弦漂移 | `\|lag\| > 100ms` 抛 LAG WARNING（对照 `onset_corr_zerolag` 与 `onset_corr`）；逐小节 shift 众数恰为 `+-1` 半音且占比 >=60% 抛 TUNING SHIFT WARNING（报告分布，只报告、绝不静默补偿） |

左右耳 A/B 复听依然是必选项。指标负责便宜地过滤烂谱，耳朵负责拍板。

### 可选后端与许可证（不打包任何额外权重）

本仓库不 vendoring 任何第三方权重、GPL 或非商用代码。可选后端一律用户自装、懒加载，适用处带显式回退：

| 后端 | 启用方式 | 许可证 / 打包情况 |
| :--- | :--- | :--- |
| SwiftF0（默认 F0） | `requirements-f0.txt` / `pip install swift-f0` | MIT，132KB ONNX；TorchCREPE 为回退（CPU `full` 约 6 倍实时——优先 SwiftF0/`tiny`，`full` 只跑 solo 段） |
| Beat This! 节拍/重拍 | 先 `pip install beat-this rotary-embedding-torch`（官方 PyPI `beat-this>=1.1`，另需 torch>=2/torchaudio（beat-this 顶层 import，装它会把 torchaudio 拉回且与 torch 版本强绑定）/einops/soxr），再 `audio_prep.py analyze --beat-backend beat-this`（pipeline 同名参数透传） | CPJKU，代码与权重 MIT；权重**不打包**（`small0` 约 8.1MB / `final0` 约 78MB 首次自动下载，也可传本地 `.ckpt` 离线用）；装不上回退 librosa 网格并记录 `beat_backend_fallback`（`--beat-strict` 让显式 beat-this 失败直接非零退出）。`--beat-backend auto` 以 librosa 网格为主、Beat This! 只作交叉校验，BPM 差 >1% 或 downbeat 相位差 >=1 拍报警（实测 small0 两首歌相位都错 +2 拍——不要设为默认）。作者 caveat：部分训练文件为版权/有限 CC 音乐，需自行评估对使用场景的影响。danmor/guitab 里的 int8 ONNX 是第三方转制、非 CPJKU 官方发布。默认仍是 librosa |
| Harmonica | `--engine harmonica --channel both` + 你的 wrapper（`AI_GUITAR_TAB_HARMONICA_CMD`；`--model-size medium` 默认，`large` 攻失真墙） | 非官方复现（harmonica-amt / z-huang/harmonica），代码与权重**均无授权**，训练语料含非商用数据集——仅个人非商用、自担风险，勿分发权重。自行安装下载（`pip install harmonica-amt`），**本仓库不打包、不代下载**。opt-in，默认引擎仍是 Basic Pitch。2026-12-25 四首真 GT 基准（Teen Spirit / Crazy Train / Slow Dancing / Scar Tissue，F1@110）medium 双通道 macro .551 为最强单引擎，large 只赢失真墙（Chorus .808）；清音分解和部分 Solo 仍是 Basic Pitch 占优——没有全域最强 |
| MuScriptor | `--engine muscriptor` + 你自己的 wrapper（`AI_GUITAR_TAB_TRANSCRIBER_CMD`） | 权重 CC BY-NC 4.0 且在 Hugging Face 上 **gated**（先在 MuScriptor/muscriptor-small\|medium\|large 模型页接受许可，再 `hf auth login` / 设 `HF_TOKEN`）；仅非商用，**本仓库不打包、不代下载**，也不直接调用其 API（桩）——把你的安装包装成输出协议 v1 JSON，默认按 `--backend-instrument guitar` 过滤 |
| guitab | `--engine guitab` + 你自己的 wrapper（`AI_GUITAR_TAB_TRANSCRIBER_CMD`） | 代码 MIT，权重 CC BY-NC-SA 4.0（danmor/guitab）——非商用**且 share-alike**，分发的衍生作品可能继承 SA 义务；权重自行下载，输入域是 solo guitar（喂隔离吉他轨），输出带 `string`/`fret` 指法才不会丢 |
| 外部转写 / 分离器 | `--engine external`（`AI_GUITAR_TAB_TRANSCRIBER_CMD`）/ `separate --backend external`（`AI_GUITAR_TAB_SEPARATOR_CMD`） | 你自己的命令模板（例如你自行取得的 RoFormer 分离器），**不经 shell** 执行；本仓库不附带此类权重——网上流传的吉他分离权重不少是许可证不明或非商用，这正是它们只做 external 的原因 |

**外部转写协议 v1**（`scripts/external_backend.py`）：wrapper 命令模板须含 `{input}`（WAV 路径）与 `{output}`（要写的 JSON 路径），含空格路径安全。输出为裸列表或 `{"protocol": 1, "backend": "...", "notes": [...]}`；每音必需 `start`/`end`（秒，end>start）与 `pitch`（MIDI 整数），可选 `amp`/`confidence` 0–1 或 `velocity` 1–127、`string`+`fret`（成对出现；整 slot 一致时覆盖指法求解器）、`instrument`、`technique`（bend/slide/hammer/pull/mute/harmonic/vibrato → 草稿标记）、`bend_semis`；别名 `onset`/`offset`/`midi` 可用。输出先校验再进草稿——坏 span/音高直接可行动报错，不会静默错谱。`--weights`/`--model-size` 只做存在性校验与记录，永不下载。缺 wrapper/权重或 Beat This! checkpoint 拼写错误都在**分轨前 preflight** 失败。各后端专属 wrapper 变量（`AI_GUITAR_TAB_HARMONICA_CMD`、`AI_GUITAR_TAB_EXTERNAL_CMD` 等）优先于通用变量，`--vote` 靠它实现：Basic Pitch + Harmonica + external 三路 2-of-3 多数投票融合（默认关；基准上唯一跨曲稳定增益的融合，并集/交集普遍亏）。开启 `--vote` 时还会同步生成**逐小节投票分歧雷达**（写入 `draft.tab.json` 的 `measure.vote` / `vote_radar` 及 `vote_radar.json`）：保留 1/3 落选分歧音符与来源引擎，将每小节分为 `TRUST`（绿灯全票）/ `CHECK`（黄灯）/ `CONFLICT`（红灯严重分歧），在 `gp_tool.py ascii` 与 HTML `preview` 中高亮 `[!]` / `[?]`，并在流水线结尾自动输出红灯小节的 `listen` / `chord-probe` 排查命令，让多模态大模型把听音算力集中砸在真正有分歧的疑难小节上。段落路由暂为文档建议而非自动化：失真墙 → Harmonica large，清音分解 → Basic Pitch，Solo → `--vote`，用 `--start/--end` 切段逐段选。可用自带 mock 试通：`AI_GUITAR_TAB_TRANSCRIBER_CMD="python3 scripts/mock_external_backend.py {input} {output}" python3 scripts/transcribe_notes.py guitar.wav -o draft.tab.json --engine external`。

### 尚未进入本仓库的实验（诚实状态）

一个合成数据训练的小 CNN 转写器做过离线探索（域随机化合成训练）。第二首歌零样本结论：音高*排序*有用（recall@4 约 0.90），但固定阈值概率**不能跨歌迁移**（同一 0.70 阈值 F1 0.730 → 0.553，稀疏织体被 +12 八度泛音误报灌水），所以它只做**接口层**（`scripts/synth_cnn.py`：`pitch_probs(stem, beat_grid)` → 逐拍 37 音高概率、top-k + 逐曲阈值校准），**默认关、不打包权重、无 CLI 参数**，也不作 Basic Pitch 过滤器。权重由用户自备/自训练（只能纯合成训练——背景混音版权重含真实录音成分、不可分发）；torch 是 TorchScript runner 的懒加载可选依赖。更多歌曲零样本验证 + 耳验参照之前不会成为默认。同样，钢琴转写模型与商业转写服务只做过可迁移思路的调研——都不是依赖、也不是打包后端。`--help` 里没有的能力，就是产品里没有的能力。

---

## 🚀 快速上手

### 1. 安装环境

推荐使用 **Python 3.10 – 3.12**（支持 NVIDIA CUDA / Apple Silicon MPS GPU 加速，无独显也可使用 CPU 运行）：

```bash
git clone https://github.com/AlorsViensJouerDehors/ai-guitar-tab.git
cd ai-guitar-tab

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt   # 完整流水线（下面各档除 optional 外全装）
# 最小模式（仅改谱/编译/校验/导出/预览，约 0.5MB）：
# pip install -r requirements-core.txt
```

依赖已拆档，用到哪档装哪档：

| 文件 | 覆盖 |
| :--- | :--- |
| `requirements-core.txt` | `build`/`validate`/`ascii`/`inspect`/`export`/`preview`/`revoice`（仅 PyGuitarPro，约 0.5MB） |
| `requirements-dsp.txt` | `analyze`/`chord-probe`/`listen`/`verify`/`render`（librosa 栈） |
| `requirements-transcribe.txt` | Basic Pitch ONNX 初稿转写（`basic-pitch[onnx]`——这个 extra 不能省，裸 `basic-pitch` 在部分平台会拉 TensorFlow） |
| `requirements-separation.txt` | Demucs 六分轨（torch；故意不含 `torchaudio`——没有任何脚本用它） |
| `requirements-f0.txt` | SwiftF0（默认 F0）+ TorchCREPE 回退 |
| `requirements-optional.txt` | `static-ffmpeg`（仅系统无 ffmpeg 时）与注释形式的 Beat This! |
| `requirements.txt` | 以上除 optional 外全部 |

*（可选增强：高拟真 `.sf2` 音色渲染）*：如果电脑装有 [TuxGuitar](https://www.tuxguitar.app/) 或 [FluidSynth](https://www.fluidsynth.org/)，`gp_tool.py` 会自动探测其动态库与 `.sf2` 音色文件（也可将任意 `.sf2` 放进 `./soundfonts/` 或设置环境变量 `AI_GUITAR_TAB_SF2`）。即便完全没装外部合成器，脚本也会自动启用内置拨弦合成器完成 `render` 与 `verify` 闭环。

### 2. 作为 AI Agent Skill 安装使用（强烈推荐）

直接把仓库克隆到你使用的多模态 Agent 工作区技能目录（兼容 **Antigravity**、**Codex**、**Cursor**、**Kimi Code** 等支持 `SKILL.md` 的智能体环境，`MITNC-1.0` 下拒绝 Claude）：

```bash
git clone https://github.com/AlorsViensJouerDehors/ai-guitar-tab.git .agents/skills/ai-guitar-tab
```

然后直接用自然语言指挥你的多模态大模型：
> *“用 `ai-guitar-tab` 帮我把这首 `song.flac` 扒成可弹的 `.gp5` 吉他谱。先跑初稿摸清节拍和段落结构，再按段落切 0.7 倍速带节拍器音频亲自精听，拿不准的和弦跑 `chord-probe`，最后过一遍 Chroma + 48-bin 八度双指标和左右耳 A/B 复听确认无误再交给我。”*

### 3. 命令行直接体验

实战扒一首真实歌曲的常用 CLI 组合：

```bash
# 1. 一键跑出分轨缓存、0.01 精度 BPM、4 小节结构表、初稿 .gp5 与立体声 A/B 试听文件
python scripts/tab_pipeline.py "/path/to/song.flac" --grid 8 --verify-bars 1-16

# 2. 切出 16 秒 0.7x 不变调慢放 + 节拍器对齐切片，供大模型或人耳精听细节
python scripts/audio_prep.py listen ".cache/stems/<song_hash>/guitar.wav" \
  --start 0:12 --duration 16 --speed 0.70 --click-bpm 130 --click-offset 0.42

# 3. 对重复出现的疑难小节（如第 3,7,11,15 小节）做 48-bin 精确八度泛音模板探测
python scripts/audio_prep.py chord-probe ".cache/stems/<song_hash>/guitar.wav" \
  --bpm 130 --bar1-offset 0.42 --bars 3,7,11,15 --beat-range 0-3.5 --roots A,D,G

# 4. 双指标（12-bin Chroma + 48-bin 八度 CQT）+ 左原曲/右扒谱立体声 A/B 终验
python scripts/gp_tool.py verify "final.gp5" \
  --ref ".cache/stems/<song_hash>/guitar.wav" \
  --bar1-offset 0.42 --bpm 130 --bars 1-16 --auto-align --ab-out "ab_check.wav"

# 5. 导出 MIDI / MusicXML / alphaTex（string/fret 全部保留，零新依赖）
python scripts/gp_tool.py export "final.tab.json" --format all -o "final"

# 6. 单文件 HTML 预览（confidence 色条、低置信过滤、点击试听）
python scripts/gp_tool.py preview "final.tab.json" -o "final-preview.html"

# 7. 慢练音频：81-88 小节 50%→70%→100% 爬坡 loop，带节拍器与预备拍
python scripts/gp_tool.py practice "final.tab.json" \
  --bars 81-88 --tempo 0.5,0.7,1.0 --repeat 2 -o "practice_81-88.wav"
```

---

## 📂 仓库目录结构

```text
ai-guitar-tab/
├── SKILL.md                          # 标准 Agent Skill 工作流规范与防踩坑铁律
├── README.md                         # 英文主页（默认展示，顶部可切换中文）
├── README.zh-CN.md                   # 简体中文主页（顶部可切换英文）
├── requirements.txt                  # 完整安装（core+dsp+transcribe+separation+f0）
├── requirements-core.txt             # 最小档（约 0.5MB）……另有 -dsp/-transcribe/
│                                     #   -separation/-f0/-optional 分档文件
├── tests/                            # unittest 回归测试（python -m unittest discover -s tests）
├── references/
│   ├── tab_json_schema.md            # tab.json 声明式中间格式与演奏技巧标记规范
│   └── tunings_and_chords.json       # 常用吉他/贝斯调弦、GM 音色编号与开放和弦指型库
└── scripts/
    ├── audio_prep.py                 # Demucs 六分轨缓存、0.01 BPM 拟合、慢放带节拍器切片、chord-probe
    ├── transcribe_notes.py           # Basic Pitch ONNX 多音转写 + 泛音幽灵过滤 + SwiftF0/CREPE F0、左右双通道、多网格量化
    ├── fretboard_solver.py           # Viterbi 动态规划指板指法求解与调弦重编配
    ├── gp_tool.py                    # GP3/4/5 解析、ASCII 谱、编译校验、渲染/双指标 A/B 质检、MIDI/MusicXML/alphaTex 导出、HTML 预览、慢练音频
    └── tab_pipeline.py               # 一键初稿与对轨流水线入口
```

---

## 📜 许可证

本项目采用 [MIT + NO CLAUDE 许可证（`MITNC-1.0`）](./LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）——对除 **Anthropic, PBC**（及其关联方、爬虫、训练/评测管线与 Claude 系列模型/产品）以外的所有人保持 MIT 级别的宽松自由授权。
