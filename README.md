# LocalJarvis（智能管家）

一个**极简轻量、私有可控、带人格与长期记忆及本人声纹门禁**的个人多端实时语音 AI 管家系统。

采用**“一主多端（Hub-and-Spoke）”**架构：由一台常驻后端主机作为统一大脑与控制中枢，通过 EasyTier 私有组网连接你的多台电脑、远程服务器、手机、摄像头与智能家居设备；平时无界面后台常驻（支持外放强力回声消除与随时插嘴打断），后续在有屏设备上可按需挂接 2D（Live2D）/ 3D 角色演出皮肤。

---

## v0.1 已实现核心能力

- **统一中控后端 (`hub/`)**：
  - `hub/server.py`：单进程 FastAPI，提供全双工 WebSocket (`/ws/client/{client_id}`)、多设备 500ms 唤醒防抢答锁，以及面向 iPhone 快捷指令的 `POST /api/voice` 接口。
  - `hub/brain.py`：复刻 AstrBot 的静态 `system_prompt` + 不落盘 `begin_dialogs` + 动态 `system_reminder` 架构，默认直连 `gemini-3.5-flash-lite` 音频直入流式输出纯文本，支持 `[emotion]` / `[sleep]` 流式剥离与快慢双脑工具回调。
  - `hub/memory.py`：单文件 SQLite 仅保存纯文本对话历史（支持打断时截断为实际已播内容）+ 异步长期记忆提炼。
  - `hub/audio_gate.py`：后端集中式 `Silero VAD` 切句打断（未下模型时自动降级为自适应 RMS VAD）+ 阿里 3D-Speaker `CAMPPlus` 多模板本人声纹验证。
  - `hub/tts.py`：可插拔 `TTSProvider` 抽象 + `TTSTaskManager` 并发合成严格保序队列；内置零配置 `EdgeTTSProvider` 兜底，并预留 `HttpCloneTTSProvider` 直连本地算力机克隆 TTS（GPT-SoVITS v4 / CosyVoice 3 / IndexTTS 2 / OpenAudio S1）。
  - `hub/tools.py`：L1 只读 / L2 常规控制 / L3 高危二次口头确认 + 严格声纹复验（内置时间、主机监控、EasyTier SSH 白名单运维、在线电脑应用启停、智能家居 Webhook）。
- **无界面电脑端侧 (`client/`)**：
  - `client/macos_aec_bridge.swift`：原生 macOS `AVAudioEngine` (`VoiceProcessingIO`) 硬件级外放消回声桥接程序（支持 `<20ms` 硬件级打断清空）。
  - `client/audio_io.py`：自动优先使用 macOS 原生硬件 AEC，Windows/Linux 自动回退至跨平台 `sounddevice`。
  - `client/daemon.py`：后台待机/通话双态守护进程（`sherpa-onnx` 自定义中文离线唤醒词 + 全局热键 `Ctrl+Option+Space` + 终端文本/回车快捷调试 + 兼任受控节点）。

---

## 项目目录结构

```text
LocalJarvis/
├── hub/                        # 统一常驻中控后端
│   ├── server.py               # FastAPI + WebSocket 全双工网关 + /api/voice
│   ├── brain.py                # Gemini 音频直入流式大脑 + 人格装配 + 工具调用
│   ├── audio_gate.py           # 后端集中 Silero VAD + CAMPPlus 本人声纹门禁
│   ├── tts.py                  # 可插拔 TTS（Edge 兜底 / 本地克隆适配器）+ 保序并发队列
│   ├── memory.py               # 单文件 SQLite 短期纯文本历史 + 长期记忆
│   ├── tools.py                # L1/L2/L3 分级 Agent 工具总线（SSH / 桌面 / Webhook）
│   └── config.py               # 配置加载器（支持 .env 与 YAML）
├── client/                     # 轻量无界面端侧
│   ├── daemon.py               # 端侧守护进程（离线唤醒 + 热键 + 音频收发 + 本地受控）
│   ├── audio_io.py             # 全双工音频抽象（自动优选 macOS 硬件 AEC）
│   └── macos_aec_bridge.swift  # macOS 原生 VoiceProcessingIO 硬件级外放 AEC 源码
├── config/                     # 配置模板（真实配置均已 gitignore 防泄漏）
│   ├── settings.example.yaml
│   ├── persona.example.yaml
│   ├── devices.example.yaml
│   └── keywords_raw.txt        # 自定义中文唤醒词源文件
├── scripts/
│   ├── build_macos_aec.sh      # 编译 macOS 硬件级外放 AEC 桥接程序
│   ├── download_models.py      # 一键下载 sherpa-onnx 离线模型 (~38MB) 并生成唤醒词
│   └── enroll_voiceprint.py    # 30 秒交互式录入主人声纹模板
├── docs/
│   └── architecture.md         # 总体架构设计蓝图（v0.1）
└── tests/
    └── test_hub.py             # 自动化单元与端到端测试
```

---

## 快速开始（Mac 本地体验 v0.1）

### 1. 安装依赖与编译 macOS 原生外放 AEC
```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,ssh,hotkey]"

# macOS 强烈建议编译原生硬件级 AEC（电脑外放防自打断）
./scripts/build_macos_aec.sh
```

### 2. 配置密钥与人格
```bash
cp .env.example .env
cp config/settings.example.yaml config/settings.yaml
cp config/persona.example.yaml config/persona.yaml
cp config/devices.example.yaml config/devices.yaml
```
编辑 `.env`，填入你的 `GEMINI_API_KEY`（注意 `.env` 与 `config/*.yaml` 均已加入 `.gitignore`，不会被提交到仓库）。

### 3. （推荐）下载离线语音模型并录入你的专属声纹
```bash
# 下载 Silero VAD + 3D-Speaker 声纹 + 中文自定义唤醒词 (~38MB, 纯 CPU)
.venv/bin/python scripts/download_models.py

# 录制 4 句自然说话，生成 data/owner_voiceprint.npy（开启仅限本人激活）
.venv/bin/python scripts/enroll_voiceprint.py
```
> 修改中文唤醒词：编辑 `config/keywords_raw.txt` 后运行 `.venv/bin/python scripts/download_models.py --rebuild-keywords` 即可生效，无需重新训练模型。

### 4. 启动统一后台与电脑端侧
在**终端 1** 启动统一后台：
```bash
.venv/bin/python -m hub.server
```
在**终端 2** 启动电脑无界面端侧守护进程：
```bash
.venv/bin/python -m client.daemon
# 如需纯文字调试大脑和工具（不开麦）：
# .venv/bin/python -m client.daemon --text-only
```
启动后可直接喊唤醒词（如「智能管家」）、按全局快捷键 `Ctrl+Option+Space` 或在终端按 `Enter` 切换进入通话态，支持外放随时插嘴打断。

### 5. 接入你本地显卡（PRO 6000）的克隆音色 TTS
调研并跑起本地克隆 TTS 服务（GPT-SoVITS v4 / CosyVoice 3 / IndexTTS 2 / OpenAudio S1）后，只需修改 `config/settings.yaml` 中的 `tts` 段落即可无缝切换（算力机关机时自动降级回 `edge-tts`）：
```yaml
tts:
  provider: "http_clone"
  clone_url: "http://10.144.144.10:9880/tts"
  clone_engine: "gpt_sovits" # 或 "generic" / "openai"
  fallback_to_edge: true
```

### 6. 运行自动化测试
```bash
.venv/bin/pytest -v
```

---

## 演进路线

- [x] **Phase 0**：确立项目定位与「一主多端」总体架构蓝图
- [x] **Phase 1 (v0.1 MVP)**：统一后端 + 端侧 macOS 硬件 AEC + `sherpa-onnx`（唤醒 / VAD / 声纹）+ 人格记忆 + 可插拔 TTS + L1/L2/L3 分级工具框架
- [ ] **Phase 1.5**：完成本地声音克隆模型选型并与 PRO 6000 算力节点联调
- [ ] **Phase 2 (Agent 深化)**：接入真实 EasyTier 远程服务器 SSH、电脑截屏识图、RTSP 摄像头抓帧
- [ ] **Phase 3 (多端延伸)**：iPhone 快捷指令 / Siri 接入、智能音箱主动播报与 ESP32 硬件适配
- [ ] **Phase 4 (视觉演出)**：基于后端已预留的 `emotion` / `state` 事件流，按需挂接 Live2D / 3D 角色展示页
- [ ] **Phase 5 (趣味陪伴扩展)**：引入好感度/心情演化系统，高好感度时通过 SVC/SVS（`RVC` / `So-VITS-SVC` / `Seed-VC` / `DiffSinger`）随机挑歌用角色声线演唱（支持随时插嘴打断）
