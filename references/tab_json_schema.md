# `tab.json` Declarative Guitar Tab IR Specification (`tab.json` 声明式吉他谱中间格式规范)

`tab.json` is the core intermediate representation (IR) of `ai-guitar-tab` (`ai-guitar-tab` 工作流的核心中间表示)：
- 上游可由 `transcribe_notes.py` 自动转写生成，或由 `gp_tool.py inspect --export-json` 从现有 `.gp3/.gp4/.gp5` 导入；
- 中游可供 AI Agent 或人工直接阅读、精修、复用乐句 `patterns` 与编排 `arrangement`；
- 下游由 `gp_tool.py build` 编译为 100% 兼容 TuxGuitar / Guitar Pro 5 的 `.gp5` 文件，并支持 `render` 合成与 `verify` 对轨质检。

---

## 顶层结构

```json
{
  "title": "Song Title",
  "artist": "Artist Name",
  "album": "",
  "subtitle": "",
  "tempo": 129,
  "time_signature": "4/4",
  "key": "Em",
  "notes": "可选：演奏说明、音色/拾音器提示、扒谱备注",
  "tracks": [ ... ]
}
```

## 音轨结构 (`tracks[]`)

每个音轨支持两种写谱模式（可混用）：
1. **`measures` 直接小节列表**：适合自动转写初稿或从头到尾不重复的 Solo。
2. **`patterns` + `arrangement` 乐句编排模式（强烈推荐人工/Agent 精修时使用）**：把重复的主歌 Riff、副歌扫弦写成命名 `pattern`，在 `arrangement` 里按结构编排，大幅减少冗余和出错率。

```json
{
  "name": "Lead Guitar",
  "instrument": "electric_clean",
  "tuning": "standard",
  "capo": 0,
  "volume": 100,
  "pan": 64,
  "patterns": {
    "main_riff": [
      { "beats": [ ... ] },
      { "beats": [ ... ] }
    ]
  },
  "arrangement": [
    { "section": "Intro", "pattern": "main_riff", "repeat": 2 },
    { "section": "Bridge", "measures": [ { "beats": [ ... ] } ] }
  ]
}
```

### 可选 `instrument` 名称（或直接写 GM 编号 0~127）
- `acoustic_nylon` (24), `acoustic_steel` (25)
- `electric_jazz` (26), `electric_clean` (27), `electric_muted` (28)
- `overdriven_guitar` (29), `distortion_guitar` (30), `guitar_harmonics` (31)
- `electric_bass_finger` (33), `electric_bass_pick` (34)

### 可选 `tuning` 名称（或直接写由细到粗 MIDI 列表，如 `[64, 59, 55, 50, 45, 40]`）
- 吉他：`standard`, `drop_d`, `eb_standard`, `d_standard`, `drop_c`, `drop_c_sharp`, `dadgad`, `open_g`, `open_d`
- 贝斯：`bass_standard`, `bass_drop_d`, `bass_eb`

---

## 小节 (`measure`) 与拍子 (`beat`) 语法

### 小节字段
| 字段 | 说明 |
| :--- | :--- |
| `beats` | 拍子数组（必填） |
| `section` / `marker` | 段落标记（如 `"Intro"`, `"Verse 1"`, `"Chorus"`, `"Solo"`） |
| `tempo` | 若本小节变速，填整数 BPM |
| `time_signature` | 若本小节变拍号，填 `"3/4"`, `"6/8"`, `"4/4"` 等 |
| `repeat_open` | `true` 表示小节开头加反复记号 `\|:` |
| `repeat_close` | 整数（如 `2`）表示小节结尾加反复记号 `:\|` 并重复 N 遍 |
| `confidence` | 可选 0~1：本小节转写置信度（自动草稿生成）；<0.55 时 ASCII 预览在小节号后标 `?` |
| `uncertain` | 可选 `true`：强制标记本小节不确定（ASCII 标 `?`），提示人工复听 |

### 拍子 (`beat`) 字段
| 字段 | 说明 |
| :--- | :--- |
| `d` / `duration` | 时值：`"1"` 全音符, `"2"` 二分, `"4"` 四分, `"8"` 八分, `"16"` 十六分, `"32"` 三十二分；加 `.` 表示附点（如 `"4."`, `"8."`）；加 `t` 表示三连音（如 `"8t"`, `"16t"`, `"4t"`） |
| `n` / `notes` | 同时发声的音符数组；为空 `[]` 或省略表示休止符 |
| `chord` | 和弦名称文本（如 `"Em"`, `"Cadd9"`, `"G5"`） |
| `text` | 谱面文字注释（如 `"P.M."`, `"Neck Pickup"`, `"Let ring"`） |
| `pm` | `true` 对整拍所有音符加闷音 |
| `lr` | `true` 对整拍所有音符加延音 Let Ring |
| `strum` | `"down"` 或 `"up"` 扫弦方向 |
| `v` / `velocity` | 拍子默认力度（1~127，默认 95） |

### 音符 (`note`) 简写与完整写法
* **简写数组**：`[string, fret]` 或 `[string, fret, "flags"]`
  * `string`：`1` = 最细 1 弦 (高音 e)，`6` = 最粗 6 弦 (低音 E)
  * `fret`：`0`~`24` 品，或 `"x"` 表示哑音/死音
  * `flags`（逗号或空格分隔）：
    * `pm` = 闷音 (Palm Mute)
    * `lr` = 延音 (Let Ring)
    * `h` / `p` / `hp` = 击弦/勾弦 (Hammer-on / Pull-off)
    * `s` = 移指滑音到下一音 (Shift Slide)
    * `sl` = 连奏滑音到下一音 (Legato Slide)
    * `s/` = 从下方滑入，`s\` = 从上方滑入
    * `/s` = 向上滑出，`\s` = 向下滑出
    * `v` = 揉弦 (Vibrato)
    * `t` / `tie` = 连音延音（接前一个同弦音符）
    * `x` = 死音 / 哑音 (Dead Note)
    * `g` = 幽灵音 (Ghost Note)
    * `ac` = 重音，`ha` = 强重音
    * `nh` = 自然泛音，`ph` = 人工泛音
    * `b0.5` / `b1` / `b1.5` = 推弦半音 / 全音 / 1.5 音
    * `br0.5` / `br1` = 推弦并释放
    * `pb0.5` / `pb1` = 预推弦
* **完整对象**：`{"string": 3, "fret": 7, "pm": false, "vibrato": true, "bend": {"type": "bend", "semitones": 2}, "velocity": 100}`
