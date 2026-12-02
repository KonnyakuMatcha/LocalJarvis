# LocalJarvis（智能管家）总体架构设计蓝图（v0.1）

> 本文档用于确立 **LocalJarvis（智能管家）** 项目的整体定位与「一主多端」顶层架构，后续将随本地克隆音色选型、端侧 AEC 验证、通信协议与受控设备清单的讨论持续演进。

---

## 1. 项目定位与核心设计原则

**项目定位**：一个**极致轻量、私有可控、带专属灵魂（人格 + 记忆）与本人声纹门禁**的多端实时语音 AI 管家——平时无感驻留后台、支持外放随时插嘴打断，既能自然闲聊陪伴，又能作为统一中枢调度你的多台电脑、远程服务器、摄像头与智能家居；在有屏设备上可随时挂接 2D（Live2D）/ 3D 角色演出皮肤。

### 五大核心原则
1. **一主多端、极简轻后端**：唯一常驻中控机仅跑 **1 个核心 Python 异步服务（FastAPI）+ 1 个 SQLite 文件**，所有设备作为极轻的端侧通过 EasyTier 内网接入，不强绑重型容器全家桶。
2. **外放优先的强力回声消除（AEC）**：电脑日常以**外放喇叭**为主，将端侧强力 AEC 作为零号前提，彻底杜绝 AI 声音回灌麦克风引发自打断。
3. **本人专属安全门禁**：`唤醒词 + Silero VAD + 3D-Speaker 声纹验证` 全本地 CPU 离线运行（0 费用），确保只有本人声纹能激活并调度高危设备权限。
4. **推理与中控解耦**：中控机负责 24 小时低功耗常驻调度；重算力推理（本地克隆 TTS / 本地大模型）部署在 RTX PRO 6000 等算力节点上，通过 EasyTier 内网按需调用，离线自动降级兜底。
5. **演出与大脑解耦**：后端仅输出标准音频流 + 轻量控制事件（`emotion` / `state` / `subtitle`），无屏端纯语音运行，有屏端后期可自由热插拔 Live2D 或 3D 展示页。

---

## 2. 系统总体分层拓扑（一主多端）

```mermaid
flowchart TD
    subgraph ClientLayer["1. 多端接入层（EasyTier 私有内网）"]
        PC["电脑端无界面守护进程<br/>(Mac / PC · 外放强力 AEC + 离线中文唤醒 + 本地受控)"]
        Mobile["iPhone 移动端<br/>(快捷指令一键/Siri 入口 · 后续支持 PWA)"]
        HW["无屏语音硬件（可选）<br/>(ESP32-S3 小智 / 智能音箱)"]
        WebUI["有屏演出皮肤（延后阶段）<br/>(Web Live2D / 3D VRM 可选展示页)"]
    end

    subgraph HubLayer["2. 统一常驻中控后端（1 个核心服务进程）"]
        GW["实时语音网关<br/>(WebSocket 全双工流 + HTTP 单轮接口)"]
        AudioGate["音频安全门禁（全本地 CPU）<br/>Silero VAD 切句打断 + CAMPPlus 本人声纹"]
        Soul["灵魂与记忆中枢<br/>persona.yaml (人设/示范对话) + memory.db (SQLite)"]
        Brain["快慢双脑调度器<br/>快脑：低延迟语音对话 / 慢脑：异步耗时工具执行"]
        TTSMgr["TTS 流式保序调度器<br/>(按标点切句并发合成 · 序号保序 · 异常自动降级)"]
    end

    subgraph ComputeLayer["3. 算力推理层（按需插拔 · EasyTier 互联）"]
        LLM["大脑模型接口<br/>(Gemini 3.5 Flash-Lite 音频直入 / 3.8 Live / 本地 LLM)"]
        CloneTTS["本地克隆 TTS 算力节点（PRO 6000）<br/>(GPT-SoVITS v4 / CosyVoice 3 / IndexTTS 2 / OpenAudio S1)"]
        FallbackTTS["兜底 TTS<br/>(Edge-TTS / 云端 API)"]
    end

    subgraph DeviceLayer["4. Agent 设备控制总线（tools.py / 后续可扩展 MCP）"]
        SSH["远程服务器 SSH<br/>(查 GPU / 日志 / 启停服务)"]
        Desktop["多台电脑桌面控制<br/>(截屏给多模态看 / 启停应用 / 状态)"]
        Cam["摄像头视觉抓帧<br/>(RTSP / USB 抓图识别)"]
        IoT["智能音箱与家居<br/>(HTTP / Home Assistant 桥接)"]
    end

    PC <-->|"WebSocket 长连接"| GW
    Mobile <-->|"HTTPS / POST"| GW
    HW -.->|"WebSocket"| GW
    WebUI -.->|"WebSocket + 状态事件"| GW

    GW --> AudioGate
    AudioGate --> Brain
    Soul <--> Brain
    Brain <--> LLM
    Brain --> TTSMgr
    TTSMgr --> CloneTTS
    TTSMgr -.->|"算力机离线时降级"| FallbackTTS
    TTSMgr --> GW

    Brain --> SSH
    Brain --> Desktop
    Brain --> Cam
    Brain --> IoT
```

### 多端角色划分
1. **交互端（耳朵和嘴巴）**：Mac / PC / iPhone / 无屏硬件 / Live2D 网页。自身不存记忆、不跑大脑，仅负责 AEC 采音、本地离线唤醒与播音。
2. **受控端（手和眼睛）**：
   - 个人电脑复用同一条长连接兼任交互端与桌面受控端；
   - 远程服务器、摄像头、智能家居无需安装端侧程序，由统一后台经 EasyTier 内网通过 SSH / RTSP / HTTP 直接调度。
3. **算力端（可选外挂显卡）**：若常驻后台是低功耗主机，可将重型克隆 TTS 或本地大模型挂在 PRO 6000 节点上按需调用；若常驻主机本身带显卡，则与后台合二为一。

---

## 3. 核心交互与音频链路设计

### 3.1 电脑外放场景的强力 AEC 架构（关键重点）

| 运行端 | 外放 AEC 方案 | 抗外放效果与说明 |
| :--- | :--- | :--- |
| **macOS 无界面守护端** | **首选：macOS 原生 `AVAudioEngine` (`VoiceProcessingIO`)** | 与 FaceTime / 微信语音同源的系统级硬件 AEC + 降噪。用极简 Swift 音频采集桥输出干净 16kHz PCM 给 Python 主循环，外放高音量依然能精准插嘴。 |
| **Windows / Linux 无界面端** | **跨平台：`pywebrtc-audio` (WebRTC AEC3)** | 同步全双工音频流，将播放参考帧与麦克风采集帧实时送入 WebRTC AEC3 引擎抵消回声。 |
| **有屏网页端（后续）** | **浏览器原生 WebRTC / `echoCancellation: true`** | 依赖浏览器底层音频引擎，配合单常驻 `AudioWorklet` 解决 iOS Safari 连续播放限制。 |

### 3.2 端侧唤醒、声纹门禁与通话状态机

WebSocket 长连接平时保持极轻心跳（支持后端主动告警播报与下发本地控制指令），待机态不上传任何环境音频：

```mermaid
stateDiagram-v2
    [*] --> Standby: 启动常驻（WebSocket 心跳保活，0 音频上传）

    Standby --> VerifyOwner: 本地 sherpa-onnx KWS 命中中文唤醒词
    Standby --> Talking: 按下全局快捷键（默认信任本人）

    VerifyOwner --> Talking: CAMPPlus 声纹匹配 >= 阈值（进入连续对话）
    VerifyOwner --> Standby: 非本人声音（静默忽略）

    Talking --> Talking: 后端 Silero VAD 检测到本人插嘴 → 20ms 清空播音并打断
    Talking --> Standby: 静默超时 (30-45s) / 口头告别 / 再按快捷键
```

- **无缝连说防吞字**：唤醒词命中瞬间开启音频上行缓冲；若 0.5 秒内仍在连续说话，跳过“我在呢”提示音直接听完执行；若停顿，则播本地预缓存应答音。
- **多设备防抢答**：统一后台维护 500ms 唤醒去重锁，多台同场设备同时唤醒时只激活信号最强/最先接入的一台。

### 3.3 实时打断与“快慢双脑”时序

```mermaid
sequenceDiagram
    participant User as 你（电脑外放）
    participant Client as 端侧守护进程 (AEC + 唤醒)
    participant Server as 统一后台 (VAD + 声纹 + 双脑)
    participant LLM as 大脑模型 (Gemini / 本地)
    participant TTS as 本地克隆 TTS (PRO 6000)
    participant Dev as 受控设备 (SSH / 摄像头)

    User->>Client: 喊唤醒词并提问：“帮我查下 2 号机显卡占用”
    Client->>Server: 推送经 AEC 处理的干净 PCM 帧
    Server->>Server: Silero VAD 断句 + CAMPPlus 验证本人声纹
    Server->>LLM: 音频直入 + 人格/记忆上下文 + 工具列表
    LLM-->>Server: 触发工具调用 ssh_exec(host="node2") + 过渡语
    Server->>TTS: 立刻合成过渡语：“好嘞，我这就连过去瞅一眼~”
    TTS-->>Client: 返回音频流并播放
    par 异步执行耗时任务
        Server->>Dev: EasyTier 内网 SSH 执行 nvidia-smi
        Dev-->>Server: 返回显存占用数据
    end
    Server->>LLM: 喂回工具结果，生成口语化汇报
    LLM-->>Server: 流式吐字（含 [happy] 情绪标签，按标点切句）
    Server->>TTS: 并发合成各分句并按序号保序推送
    TTS-->>Client: 播放最终结果

    Note over User,Client: 若播报中途直接插嘴打断
    User->>Client: “行了，顺便重启一下那个容器”
    Client->>Server: 干净人声进入 VAD (>350ms)
    Server->>Client: 下发 clear 指令（20ms 停播）
    Server->>Server: Cancel 旧 LLM/TTS 任务，记录实际已播进度并开启新轮
```

---

## 4. 关键子系统设计摘要

### 4.1 灵魂与记忆模块
- **`persona.yaml`（静态配置，利于命中前缀缓存）**：包含 `system_prompt`（性格、口癖、禁 Markdown 规则）、`begin_dialogs`（2~3 组不落盘的 Few-shot 示范对话防 OOC）、`emotions`（标准情绪标签集）。
- **`memory.db`（单文件 SQLite）**：短期历史表仅存纯文本（绝不重复发历史音频，打断时仅保存实际已播内容）；长期记忆表每隔 N 轮后台异步提炼个人偏好与设备别名，以临时 `system_reminder` 注入。

### 4.2 可插拔本地克隆 TTS 层
统一后台只定义标准化 `TTSProvider` 接口（输入：分句文本 + 情绪标签；输出：流式 PCM），按标点切句并发合成并严格按序号发送：
- 候选本地模型池（PRO 6000 算力节点）：`GPT-SoVITS v4`、`OpenAudio S1 / S1-Mini`、`IndexTTS 2`、`Fun-CosyVoice 3.0`。
- 降级兜底：算力节点离线或超时自动切换至 `edge-tts` 或云端 API。

### 4.3 Agent 设备控制与安全分级
| 权限级别 | 典型设备动作 | 执行与鉴权策略 |
| :--- | :--- | :--- |
| **L1 只读查询** | 查服务器 GPU/日志、看桌面截图、抓摄像头画面问答、查传感器 | 本人声纹验证通过即可直接异步执行并语音汇报。 |
| **L2 常规控制** | 打开指定电脑应用、开关智能灯/空调、音箱主动播报提醒 | 本人声纹 + 白名单校验后执行。 |
| **L3 高危变更** | 重启/关闭服务器、重启关键服务容器、执行写操作脚本 | **强制口头二次确认**：AI 复述操作对象与命令，等待明确语音确认并再次过严格声纹阈值才放行。 |

---

## 5. 待拍板的开放决策点

1. **本地声音克隆选型**：调研对比后确定主力模型（GPT-SoVITS v4 / OpenAudio S1 / IndexTTS 2 / CosyVoice 3 / Qwen3-TTS / VoxCPM2）及微调/零样本方案。
2. **统一后台宿主机形态**：确定 24 小时常驻中控机的硬件与系统，以及与显卡算力机的分工关系。
3. **主力大脑策略**：日常采用 `Silero VAD + gemini-3.5-flash-lite` 音频直入，还是在 PRO 6000 上常驻本地大模型全离线运行。
4. **首批受控设备清单与安全边界**：确定首批接入的电脑、SSH 服务器、摄像头协议及工具白名单。

---

## 6. 后续趣味特性规划（Idea Backlog）

### 6.1 好感度演化与高好感随机唱歌（SVC / SVS）
- **核心玩法**：
  - 在单文件 `memory.db` 中扩展轻量的 `affection`（好感度）与 `mood`（当前心情）状态字段，随日常对话与陪伴自然变化。
  - 当好感度达到设定阈值且处于轻松闲聊、主动问候或陪伴闲暇时段（或用户主动点歌）时，管家会随机从歌单里挑一首歌用自己的声线清唱或伴奏演唱一段。
  - 唱歌过程中仍完全复用实时打断机制（插嘴立刻停唱回应），并向有屏端下发 `state: "singing"` 驱动后续 Live2D / 3D 轻快摇摆演出。
- **歌声合成技术路线（PRO 6000 算力端）**：
  - **首选路线 A（歌声转换 SVC：`RVC` / `So-VITS-SVC` / `Seed-VC` 零样本）**：将曲库歌曲通过人声伴奏分离（Demucs / UVR5）提取原唱干声，转换为目标角色音色后再与伴奏混音——音准、节奏、气口最自然，不跑调。
  - **备选路线 B（端到端歌声合成 SVS：`DiffSinger`）**：直接基于乐谱（MIDI）与歌词驱动角色即兴清唱/哼唱几句。
  - **延迟优化**：算力机可在空闲时段按角色预转换并缓存常听歌曲/副歌片段至本地 `cache/songs/`，高好感随机触发时零延迟流畅播放。

