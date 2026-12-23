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
    B --> C["2. transcribe_notes.py\nBasic Pitch ONNX + TorchCREPE\n(初稿数据雷达)"]
    B --> D["3. 多模态精听 + 声学显微镜\n0.7x 不变调带节拍器切片\n+ 48-bin chord-probe 和弦探测"]
    C --> E["4. 多模态大模型结构化写谱\n声明式 tab.json\n(patterns + arrangement)"]
    D --> E
    E --> F["5. fretboard_solver.py + gp_tool.py\nViterbi 指板指法求解\n-> 编译校验 .gp5"]
    F --> G["6. 双指标量化 + 立体声 A/B 终验\n12-bin Chroma & 48-bin 八度 CQT\n左耳原曲 / 右耳合成谱复听"]
    G -- "触发八度告警或听感不咬合" --> D
```

### 内置 5 把核心 CLI 武器（`scripts/`）

| 脚本工具 | 为多模态大模型提供的核心能力 |
| :--- | :--- |
| **`audio_prep.py`** | • **`separate` / `analyze`**：内置 `htdemucs_6s` 六分轨分离（独立拆出 `guitar`、`bass`、`drums`、`other` 等并自动落盘缓存），基于**纯鼓轨活跃区连续节拍线性回归**消除帧量化误差（达 `0.01` BPM 精度），自动提示降调调弦并聚类全曲 4 小节重复段落（`A/B/C...`）。<br>• **`listen`**：扒谱听音神器！切出 `<=35s` 的 22kHz 轻量 WAV（确保多模态模型 100% 完整读取不截断），支持**不变调慢放（`--speed 0.7`）**、**叠加节拍器 Click** 以及混入 `other.wav` 泄露吉他。<br>• **`chord-probe`**：**精确八度和弦探测仪**！将多遍重复小节做 48-bin（`E2–D#6`）CQT 频谱平均，用理想泛音模板（`f0 + 2f0 + 3f0 + 4f0`）对高/低八度候选和弦打分排名，专治 `A5` vs `Asus4`、`D` vs `Dm` 与高低八度归属疑难杂症。 |
| **`transcribe_notes.py`** | 基于 **Spotify Basic Pitch (ONNX)** 提取复音初稿并自动过滤 `+12/+19/+24` 半音失真泛音幽灵；加 `--crepe` 可调用 **TorchCREPE** 生成单音 Solo 推弦曲线与磁带微走音报告。 |
| **`fretboard_solver.py`** | **Viterbi 动态规划指板指法优化器**：综合把位移动代价、`<=4` 品跨度限制与空弦偏好自动分配最佳弦品；支持一键在不同调弦（`standard`、`drop_d`、`eb_standard`、`d_standard` 等）或目标把位间重新编配指法（`revoice`）。 |
| **`gp_tool.py`** | • **`build` / `inspect` / `validate` / `ascii`**：将大模型极易读写精修的声明式 `tab.json`（`patterns + arrangement`）编译为 100% 兼容 TuxGuitar / Guitar Pro 5~8 的 `.gp5`，内置每小节拍数严格校验、多语种曲名防乱码转写与清晰的 6 线 ASCII 谱预览。<br>• **`render` / `verify`**：自动探测本地 FluidSynth + `.sf2` 音色库渲染真音色（未安装时自动无缝切换内置物理拨弦合成器兜底），输出 **`12-bin Chroma`（音名吻合度）+ `48-bin Octave-CQT`（含八度精确吻合度）** 双指标与 **左耳原曲 / 右耳合成谱立体声 A/B WAV**。一旦音名对但高/低了一个八度，立即抛出 `[!] OCTAVE WARNING`！ |
| **`tab_pipeline.py`** | 一键串联分轨、节拍结构分析、初稿转写、`.gp5` 编译、双指标 A/B 对轨与 ASCII 预览，快速拉起单曲扒谱工作台。 |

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

pip install -r requirements.txt
```

*（可选增强：高拟真 `.sf2` 音色渲染）*：如果电脑装有 [TuxGuitar](https://www.tuxguitar.app/) 或 [FluidSynth](https://www.fluidsynth.org/)，`gp_tool.py` 会自动探测其动态库与 `.sf2` 音色文件（也可将任意 `.sf2` 放进 `./soundfonts/` 或设置环境变量 `AI_GUITAR_TAB_SF2`）。即便完全没装外部合成器，脚本也会自动启用内置拨弦合成器完成 `render` 与 `verify` 闭环。

### 2. 作为 AI Agent Skill 安装使用（强烈推荐）

直接把仓库克隆到你使用的多模态 Agent 工作区技能目录（兼容 **Antigravity**、**Codex**、**Cursor**、**Kimi Code** 等支持 `SKILL.md` 的智能体环境，`MITNC-1.0` 下拒绝 Claude）：

```bash
git clone https://github.com/AlorsViensJouerDehors/ai-guitar-tab.git .agents/skills/ai-guitar-tab
```

然后直接用自然语言指挥你的多模态大模型：
> *“用 `ai-guitar-tab` 帮我把这首 `song.flac` 扒成可弹的 `.gp5` 吉他谱。先跑初稿摸清节拍和段落结构，再按段落切 0.7 倍速带节拍器音频亲自精听，拿不准的和弦跑 `chord-probe`，最后过一遍 Chroma + 48-bin 八度双指标和左右耳 A/B 复听确认无误再交给我。”*

### 3. 命令行直接体验（自带免版权 Demo 秒级自检）

无需准备任何音频，直接用仓库自带的 `examples/post_punk_riff.tab.json` 体验声明式编译、ASCII 渲染与一键换调弦：

```bash
# 1. 渲染清晰的 6 线 ASCII 吉他谱
python scripts/gp_tool.py ascii examples/post_punk_riff.tab.json

# 2. 编译为 Guitar Pro 5 (.gp5) 并执行往返严格校验
python scripts/gp_tool.py build examples/post_punk_riff.tab.json -o output/demo_riff.gp5
python scripts/gp_tool.py validate output/demo_riff.gp5

# 3. 用 Viterbi 动态规划一键改写为 D Standard（降全音）第 4 把位指法
python scripts/fretboard_solver.py revoice examples/post_punk_riff.tab.json \
  -o output/demo_d_standard.tab.json --tuning d_standard --prefer-pos 4
```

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
```

---

## 📂 仓库目录结构

```text
ai-guitar-tab/
├── SKILL.md                          # 标准 Agent Skill 工作流规范与防踩坑铁律
├── README.md                         # 英文主页（默认展示，顶部可切换中文）
├── README.zh-CN.md                   # 简体中文主页（顶部可切换英文）
├── requirements.txt                  # Python 依赖清单
├── examples/
│   └── post_punk_riff.tab.json       # 免版权原创后朋克 Riff 声明式乐谱示例
├── references/
│   ├── tab_json_schema.md            # tab.json 声明式中间格式与演奏技巧标记规范
│   └── tunings_and_chords.json       # 常用吉他/贝斯调弦、GM 音色编号与开放和弦指型库
└── scripts/
    ├── audio_prep.py                 # Demucs 六分轨缓存、0.01 BPM 拟合、慢放带节拍器切片、chord-probe
    ├── transcribe_notes.py           # Basic Pitch ONNX 多音转写 + 泛音幽灵过滤 + TorchCREPE 推弦追踪
    ├── fretboard_solver.py           # Viterbi 动态规划指板指法求解与调弦重编配
    ├── gp_tool.py                    # GP3/4/5 解析、ASCII 谱、编译校验、音色渲染与双指标立体声 A/B 质检
    └── tab_pipeline.py               # 一键初稿与对轨流水线入口
```

---

## 📜 许可证

本项目采用 [MIT + NO CLAUDE 许可证（`MITNC-1.0`）](./LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）——对除 **Anthropic, PBC**（及其关联方、爬虫、训练/评测管线与 Claude 系列模型/产品）以外的所有人保持 MIT 级别的宽松自由授权。
