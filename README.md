# Novel-LoRA：三轴正交模块化中文小说 LoRA 热插拔与逐词 Logits 融合系统

![Base Model](https://img.shields.io/badge/Base-Qwen3--8B--Base-6366f1)
![Hardware](https://img.shields.io/badge/Local_GPU-RTX_4060_8GB-76b900)
![Budget](https://img.shields.io/badge/New_Cash_Cost-0_CNY-10b981)
![Engine](https://img.shields.io/badge/Inference-GGUF_Hot--Swap_%7C_Logits_Fusion-0ea5e9)
![Hygiene](https://img.shields.io/badge/Eval-Author_Isolated_%2B_Zero--Shot_T2%C3%97S1-f59e0b)

> **一句话定位**：针对中文长篇小说生成中的**“AI 味公文腔 / 反禁词表反噬”**与**“消费级 8GB 单卡多风格解耦调控”**两大核心痛点，基于 `Qwen3-8B-Base` 构建一套 **0 元新增现金预算**、支持**三轴正交 LoRA 实时热插拔（做法 A）**与**解码期逐词 Logits 融合归因（做法 B）**的开源创作与评测引擎。

**快速导航**：[离线交互回放与盲评 Demo](web_demo/index.html) · [硬核工程复盘长文](docs/TECHNICAL_BLOG_DRAFT.md) · [算法 / LLM 工程面试 10 题](docs/INTERVIEW_QA_10.md)

---

## 为什么做 Novel-LoRA？

在实际长篇网文生产中，直接用通用旗舰大模型（或堆叠“反 AI 禁词表”）会遇到三个结构性死结：

1. **反 AI 禁词表触发“二次 AI 味反噬”**：在某长篇奇幻网文测试集的早期实战中，强行在 Prompt 中封杀浅层套词（如“嘴角微扬/不禁/宛如”）后，模型为规避禁词把中文自然逻辑连接词一刀砍废——**连词密度从真人基线 `19.74 / 千字` 断崖跌至 `2.81 / 千字`**，同时用机械动作介词填空（`顺着 / 往 / 把` 飙升至 `0.86 / 4.76 / 3.51 / 千字`，真人仅 `0.09 / 0.52 / 1.01`），虚词分布 Jensen-Shannon 散度恶化至 **`JS = 0.2531`**，读起来沦为干瘪的“镜头动作清单”。
2. **8B 开源小模型的能力边界（闸门 0 实证）**：实测微调后的 8B 基础层（`C0@v1`）能很好习得网文短段呼吸与活人口语，但无法在 100 字骨架下自行推演几十章跨度的人物动机与复杂伏笔。强行让 8B 端到端“既想剧情又写文笔”注定逻辑塌方。
3. **单权重合训耦合、不可解释**：传统合训 LoRA 无法在不重训的前提下自由切换“题材 × 文风 × 去 AI 味强度”，且权重叠加对每个词的贡献完全是黑盒。

**Novel-LoRA 的破局路径**：
- **双轨解耦分工**：上游旗舰模型配合**物理清空上下文隔离排戏（`T10`）**专攻长程剧情、伏笔与多方博弈；本地 RTX 4060 8GB 上的 `Qwen3-8B-Base` **零剧情负担**，只专职 300–600 字微块的正向语感重铸与正交风格注入。
- **三轴正交模块化 LoRA**：全部专项分支锚定在**同一份永久冻结的公共底层 `C0@v1`** 上独立训练，按 **题材轴（`T1/T2`）× 风格轴（`S1/S2`）× 任务去味轴（`R_deai`）** 正交拼装，由清单硬门禁 `manifest_validator.py` 阻断双挂 `C0`、互斥冲突与哈希漂移。
- **双推理范式并存**：提供 **做法 A（GGUF 权重热插拔，面向生产吞吐）** 与 **做法 B（逐词 `delta_residual` Logits 融合，面向动态调度与每字可解释归因）**。

---

## 核心架构：三轴正交模块化与双引擎推理

```mermaid
flowchart TD
    subgraph U["上游宏观控制层（旗舰模型 · 零风格负担）"]
        T10["T10 物理清空上下文隔离排戏 · context_isolated_runner.py"]
        SKEL["中性可见事件骨架 / 300-600字微块切分 · microblock_deai_runner.py"]
        T10 --> SKEL
    end

    subgraph M["三轴正交 LoRA 模块库（全员锚定冻结 C0@v1）"]
        BASE["冻结基座 Qwen3-8B-Base (rev: 49e3418f...)"]
        C0["公共底盘 C0@v1 (r=16, alpha=32) · 网文呼吸与骨架服从"]
        AX1["轴 1 · 题材槽位 (r=8) · T1 西方奇幻 / T2 东方仙侠"]
        AX2["轴 2 · 风格槽位 (r=4/8) · S1 日轻轻快 / S2 冷峻克制"]
        AX3["轴 3 · 去味任务槽位 (v1 r=8 / v2 SFT+ORPO r=16) · R_deai 双病灶自然回译微块重铸"]
        BASE --> C0
        C0 --> AX1
        C0 --> AX2
        C0 --> AX3
    end

    GATE["挂载前硬门禁 manifest_validator.py · 防双挂C0 / 核验SHA1 / 互斥拦截 / 倍率边界"]

    SKEL --> GATE
    AX1 --> GATE
    AX2 --> GATE
    AX3 --> GATE

    subgraph E["双范式本地推理引擎（RTX 4060 8GB）"]
        PA["做法 A · 权重空间实时热插拔 · convert_qwen3_lora_gguf.py (2.35s 零依赖) + llama-server"]
        PB["做法 B · 解码期逐词 Logits 融合 · LogitsFusionEngine (delta_residual) + 留一法逐词归因"]
    end

    GATE --> PA
    GATE --> PB

    subgraph G["运行态质量护栏与评测闭环"]
        BO2["Best-of-2 本地生成 + 7 项语言指纹初筛 · metrics_dashboard/analyzer.py"]
        REF["异族纯事实守恒裁判 · 仅输出 A / B / KEEP_ORIG（严禁抢笔重写）"]
        WEB["离线交互回放与 5 路盲评面板 · evaluation/ & web_demo/"]
        BO2 --> REF
    end

    PA --> BO2
    PB --> WEB
```

---

## 两大推理范式对比：做法 A vs 做法 B

| 对比维度 | 做法 A：权重空间热插拔（Weight Hot-Swap） | 做法 B：解码期逐词 Logits 融合（Token-Level Fusion） |
|---|---|---|
| **融合公式** | $W_{\text{eff}} = W_{\text{base}} + \sum_k s_k \frac{\alpha_k}{r_k} B_k A_k$ | $z_{\text{fused}} = z_{C_0} + \sum_{k \neq C_0} w_k (z_k - z_{C_0})$（`delta_residual`，另含 `convex_linear` 对照） |
| **推理后端** | `llama.cpp` (`llama-server` + `Q4_K_M` GGUF + f16 LoRA) | `PeftMultiBranchLogitsBackend`（单份 4-bit NF4 基座 + 多分支前向） |
| **实测速度（16 题均速）** | **已实测（RTX 4060 8GB）**：裸基座 `44.4–48.8 tok/s`，`C0@v1` `36.4 tok/s`，**做法 A 三插件 `29.5 tok/s`（`26.7s/千字`）** | **已实测（云端 A10 24GB `bf16`）**：T13 诊断 `3.29 tok/s`，16 题均速 **`3.38 tok/s`（`189.7s/千字`）**，未过 `90s/120s` 延迟门禁 |
| **显存占用特征** | **极低**：4060 挂 5 插件常驻 `6,624 MiB` / 峰值 `6,735 MiB`（`T2×S1` 4 插件峰值 `6,822 MiB`） | 支持 3 种 KV 策略：`per_branch_isolated`（精确，本次实测所用）、`offload_branch_kv_to_cpu`、`shared_c0_prefix_approx` |
| **动态粒度调控** | 请求级 / 微块级热切换（`POST /lora-adapters` 零重启，全零 6 位对数概率无损回退） | **Token 级动态调度**：内置 `DialogueNarrationWeightScheduler` 按引号对白/叙述状态实时调权 |
| **可解释性** | 黑盒叠加（仅可见最终输出、对数概率与吞吐） | **白盒归因**：逐字输出 `contrib_share`、留一法反事实 `prob_lift`、`dominant_module` 与 Top-5 概率分布 |
| **T17 实证定案** | **生产主力定案**：盲评质量（`1.89` vs `1.44`, `p=0.0012**`）与吞吐（快 `7.1×`）全面胜出 | **研究与可解释引擎定案**：专注逐词归因、动态调度研究与前端交互回放（不进日常生产链路） |

---

## 已实测硬指标与实验总账

> 所有指标均 100% 源自真实训练清单、本机 RTX 4060 `E09` 验货单、云端 A10 `T13` Trace 与 `T15–T17` 正式终测解盲报告；未采集项（如无外部真人参考语料时的 `JS 散度`、尚未叠加的人工盲评抽检及商业模式实装验收）均如实标注，绝不编造数字。

### 1. 已验证系统与工程硬指标（100% 实测）

| 模块 / 验收项 | 核心实测结果 | 工程说明与证据锚点 |
|---|---|---|
| **公共底座 `C0@v1` 收敛曲线** | `eval_loss` **7 连降**：`2.85589 → 2.83510 → 2.81930 → 2.81205 → 2.81034 → 2.80898 → 2.80854`（`best_step=70`，`final_train_loss=2.63632`） | `r=16, alpha=32, lr=5e-5, max_seq_length=3072`，零过拟合，`sha1=b023699081d6e5fb`，`manifest_validator.py` 验证 `ok: true` |
| **显存极限优化（`ChunkedLMHeadTrainer`）** | 16GB T4 稳定跑满 `max_seq_length=3072` 零 OOM（`lm_chunk_size=256`） | 将 Qwen3 `151,936` 词表 LM Head 峰值显存从 `~3.5–4.3 GiB` 压至单块 `~148 MiB`（降幅 >10×），与全量 CrossEntropy 数学等价 |
| **RTX 4060 8GB 基准吞吐（`llama-bench`）** | Prefill (`pp256`) **`1,213.45 tok/s`** ｜ Decode (`tg64`) **`48.80 ± 0.12 tok/s`** | `Qwen3-8B-Base.i1-Q4_K_M.gguf`（`4.68 GiB`），`-ngl 99` 全层卸载，CUDA 12.4 |
| **RTX 4060 多插件热插拔与无损回退（`E09`）** | 5 插件常驻（`C0/T1/S1_r8/S2/R_deai_v1`，未挂 `T2`）峰值 **`6,735 MiB`**，0→3 插件 `44.4→30.6 tok/s`；Group 1 四插件去味对照峰值 `6,632 MiB`（`17/17` 断言通过）；Group 2 `C0+J` 峰值 `6,500 MiB`（双 `r16` `32.1–32.8 tok/s`，`14/14` 断言通过）；重入与全零回退 **64 token 逐字符且 6 位小数对数概率零误差一致** | `llama-server b13792 -ngl 99 -c 2048`，对应本机 `E09` 五插件及 `R_deai_v2` / `J_v1` 验货实测记录 |
| **`R_deai_v2_orpo` 治愈 `v1` 长块照抄（`E09`）** | 公开合成微块同进程对照（`T1=T2=0.0`）：最大连续照抄 LCS **`117 → 21` 字**（均值 `28.2% → 9.6%`），全候选启发式真人分 **`57.69 → 87.78`**，`顺着/往/把` 降 **`77%`**（`35.30 → 8.06/千字`） | 两阶段训练：SFT 最佳 step 66（`eval_loss=2.19731`）→ ORPO `val_pref_acc 0.0%→100.0%`、`val_log_odds_margin -3.0747→+2.9125`；同步证实离线启发式选优需配硬锚点与事实裁判防漂移（不替代商业验收） |
| **零依赖 PEFT → GGUF v3 转换** | 全部 10 枚计划 LoRA 均已无损转 f16 GGUF（`r16` `83.28 MiB` / `r8` `41.66 MiB` / `r4` `20.85 MiB`，504 张量耗时 **`2.35 s`**） | `hotswap_engine/convert_qwen3_lora_gguf.py` 纯 Python 标准库实现，零 PyTorch/Transformers 依赖，Qwen3 NeoX RoPE 零置换 |
| **`T13` 做法 B 真实 PEFT 诊断 Trace** | 云端 A10 `bf16`（`C0_v1 + T1_v1 + S1_r8_v1`，`delta_residual` + `per_branch_isolated`）：128 步耗时 `38.90s`（**`3.29 tok/s`**），平均绝对残差 `T1=0.1690` / `S1_r8=0.1272`，通过 `v2.3-token-trace-1.0` Schema 校验 | 完整通过 `v2.3-token-trace-1.0` Schema 校验（交互回放样例见 `web_demo/sample_traces.json`） |
| **`R_deai` 双病灶多源回译数据集** | **`244 / 340` PASS**（`71.8%`，训 `206` / 作者隔离验 `38`）；均值原文连续重合 **`2.08` 字**；信号分 **`4.77 / 5.0`** | 4 族异源教师混源 + 异族裁判；50/50 混合公文三明治腔与零连词清单腔；与 390 场骨架库 **0 行重合、0 处 12-gram 重合**，`T2×S1=0` |
| **`T10` 物理清空上下文隔离排戏** | 4 轮多方博弈实测 **0 泄密**（单窗全知基线泄密 1 处隐藏角色/秘密实体） | 每轮启独立临时进程 `--ephemeral --no-read-memories`，内置 SHA-256 字节级防串台断言 |
| **工程回归与安全门禁** | 自动化单测 **`50 / 50` PASS**（`evaluation 27` + `hotswap_engine 23`）；只读隐私门禁扫描 **`0` 命中** | `evaluation/run_5way_benchmark.py` 内置双锁 `T2×S1` 封存门禁、`evaluation/run_codex_blind_judge.py` 内置零泄密盲审断言 |
| **全项目累计新增现金成本** | **`0 元`** | 免费 Kaggle `GPU T4 ×2` + 云端 A10 试用/学生券 + 本地 RTX 4060 8GB |

### 2. `R_deai` 输入（自然 AI 草稿）vs 目标（纯真人原笔）7 项语言指纹实测鸿沟

| 语言指纹指标 | 历史反禁词反噬稿（极端病灶） | `R_deai` 输入端（4 族旗舰盲写） | `R_deai` 目标端（100% 真人原笔） | 学习方向 |
|---|---:|---:|---:|---|
| 连词密度（`/千字`） | `2.81` | `8.88` | **`19.74`** | 恢复自然逻辑衔接 |
| 介词口癖 `顺着 / 往 / 把`（`/千字`） | `0.86 / 4.76 / 3.51` | `0.71 / 2.49 / 1.94` | **`0.09 / 0.52 / 1.01`** | 消除机械镜头清单感 |
| ≥40 字长句占比 | — | `0.082` | **`0.234`** | 恢复长短句交替呼吸 |
| 平均段落字数 | — | `75.4` | **`33.1`** | 对齐网文轻快短段节奏 |
| 对白字符占比 | — | `0.0826` | **`0.2205`** | 消除“转述压缩对白”惯性 |
| 虚词分布 JS 散度（越低越近真人） | `0.2531` | `0.1032` | **`0.0000`** | 正向分布对齐 |

### 3. 全量 10 枚模块训练总账与 T15–T17 五路消融实测成绩

| 槽位 | 角色定位 | 秩 / α / lr | 步数与父模式 | 已验清单与实测结果（全部已转 f16 GGUF） |
|---|---|---|---|---|
| **`C0@v1` (L1)** | 公共中文网文语感与骨架服从底盘 | `r=16, α=32, 5e-5` | `76` 步 · `raw_base` | ✅ `best_step=70`, `eval_loss=2.80854`（7 连降）, `sha1=b023699081d6e5fb`, `83.28 MiB` |
| **`T1@v1` (L2)** | 西方奇幻题材轴 | `r=8, α=16, 6e-5` | `26` 步 · `frozen_stack(C0)` | ✅ `best_step=18`, `eval_loss=2.80644`, `sha1=a5b639ff2ae4f411`, `41.66 MiB` |
| **`T2@v1` (L3)** | 东方仙侠题材轴 | `r=8, α=16, 6e-5` | `26` 步 · `frozen_stack(C0)` | ✅ `best_step=24`, `eval_loss=2.80759`, `sha1=0caf701480fddf29`, `41.66 MiB` |
| **`S1_r4@v1` (L4)** | 日轻轻快风格轴（秩消融对照基线） | `r=4, α=8, 6e-5` | `26` 步 · `frozen_stack(C0)` | ✅ `best_step=24`, `eval_loss=2.80662`, `sha1=25aed2a7bd6302ca`, `20.85 MiB` |
| **`S1_r8@v1` (L5)** | 日轻轻快风格轴（同种子优胜秩） | `r=8, α=16, 6e-5` | `26` 步 · `frozen_stack(C0)` | ✅ `best_step=18`, **`eval_loss=2.80611`**（优于 `S1_r4`）, `sha1=9586dbe3347233f8`, `41.66 MiB` |
| **`S2@v1` (L6)** | 冷峻克制风格轴（继承优胜秩 `r=8`） | `r=8, α=16, 6e-5` | `26` 步 · `frozen_stack(C0)` | ✅ `best_step=18`, `eval_loss=2.80733`, `sha1=badcf48e95446896`, `41.66 MiB` |
| **`J@v1` (L7)** | 单一合训对照基线（四专项合并） | `r=16, α=32, 5e-5` | `100` 步 · `frozen_stack(C0)` | ✅ 单程无续跑重训，`c0_frozen_verified=true`, `best_step=80`, `eval_loss=2.80037`, `sha1=c32018b23909e278`, `83.28 MiB` |
| **`R_deai@v1` (L8)** | 微块去 AI 味重铸 v1（基线对照） | `r=8, α=16, 5e-5` | `104` 步 · `frozen_stack(C0)` | ✅ `best_step=104`, `eval_loss=2.46034`, `sha1=91d5f32881331b92`, `41.66 MiB`（长块易照抄，留作对照） |
| **`R_deai@v2_sft` (L8)** | 微块去 AI 味重铸 v2 一阶段 SFT | `r=16, α=32, 1e-4` | `132` 步早停 · `frozen_stack(C0)` | ✅ `best_step=66`, `eval_loss=2.19731`, `sha1=e54b0631f58c4f86`, `83.28 MiB` |
| **`R_deai@v2_orpo` (L8)** | 微块去 AI 味重铸 v2 二阶段 ORPO | `r=16, α=32` | 承接 v2 SFT · `frozen_stack(C0)` | ✅ `val_pref_acc 0.0%→100.0%`, `margin -3.0747→+2.9125`, `sha1=17e2ea4037c32a61`, `83.28 MiB`（E09 治愈长块照抄） |

**T15–T17 五路消融（`F / P / J / A / B`）× 16 题终测卷（共 80 篇，含唯一解封零样本 `T2×S1` 4 题）实测总表**：

> **盲评裁判与锁分口径（全透明披露）**：正式盲评包 `pack_id=03958b3bff6f5dde`（16 题 × 5 匿名候选 = 80 条，零方法/模型/`T2×S1` 标识）由**第三方异族盲审裁判**（OpenAI Codex CLI `0.180.0` / `gpt-6.3-astra`，`effort=medium`，非 Qwen、非 Gemini；每题独立物理空目录隔离，0 重试、0 Schema 降级）先盲评锁分至 `codex_blind_scores.json`（SHA-256 `edf6c8b1719e399098934bccff12bd2ba990d34df6a34f47ba1026d0d8d31763`），锁分后方以隔离的 `unblind_key.json` 解盲统计（2000 次 Bootstrap 95% CI + 精确符号翻转 DP 配对 Wilcoxon）。本表为异族盲审裁判单评结果，**尚未叠加真人抽检**（`blind_eval_pack.json` 完整保留原貌，可供后续人机一致率盲检）。

| 对照路 | 方法说明 | 虚词 JS 散度¹ | 连词密度 (`/千字`) | `顺着/往/把` (`/千字`) ↓ | 对白占比 | 叙事故障率 ↓ | 硬事实留存率 ↑ | 全量盲评均分 [95% CI] | 零样本 `T2×S1` 盲评 (`n=4`)² | 每千字延迟 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **F** | 旗舰 Prompt 基线（`Gemini-Medium-Flagship`） | — | `4.2` | `0.73/1.24/3.00` (`4.97`) | `12.2%` | `6.2% (1)` | **`100.0%`** | **`4.39` `[4.28, 4.50]`** | **`4.06` `[4.00, 4.19]`** | 云端旗舰 API |
| **P** | `C0@v1` + Prompt 控风（4060 本地） | — | `14.4` | `0.00/0.39/2.96` (`3.35`) | `18.2%` | **`0.0% (0)`** | `92.2%` | `1.89` `[1.58, 2.25]` | `2.06` `[1.38, 2.81]` | `21.6s` (`36.4 tok/s`) |
| **J** | `C0@v1` + 单一合训 `J@v1`（4060 本地） | — | `11.0` | `0.09/2.30/2.48` (`4.87`) | `18.6%` | **`0.0% (0)`** | `98.4%` | `1.89` `[1.70, 2.08]` | `1.88` `[1.56, 2.31]` | `24.5s` (`32.5 tok/s`) |
| **A** | **做法 A**：GGUF 热插拔（`C0+T+S`，4060 本地） | — | `12.5` | `0.09/0.18/2.54` (`2.82`) | **`18.9%`** | `6.2% (1)` | `92.2%` | `1.89` `[1.70, 2.08]` | `1.69` `[1.31, 2.25]` | **`26.7s`** (`29.5 tok/s`) |
| **B** | **做法 B**：逐词 `delta_residual`（云端 A10 `bf16`） | — | **`20.2`** | **`0.00/0.13/1.06`** (`1.20`) | `18.6%` | **`0.0% (0)`** | `56.2%` | `1.44` `[1.31, 1.59]` | `1.56` `[1.12, 2.06]` | `189.7s` (`3.38 tok/s`) |

- ¹ **缺失项说明**：全量 16 题自动体检（`ablation_16_full_out`）未传入外部真人参考语料 `--reference-text`，故虚词 JS 散度列如实标 `—`，不作外推或编造。全部 5 路 × 16 题 = 80 份生成稿**跨题材串词均为 `0`（100.0% 零串词）**。
- ² **小样本统计边界**：`T2×S1` 零样本专项仅 `n=4` 题，双向精确 Wilcoxon 最低理论 `p = 2 / 2^4 = 0.125`（该子集内 8B 各路两两对比 `p >= 0.50` 均未达显著）。

#### T17 核心配对检验与 4 条硬核实证结论
1. **实证砸实“闸门 0”能力边界**：端到端多约束骨架扩写任务上，旗舰 `F`（`4.39`，续读率 `100.0%`，重大错误率 `18.8%`）碾压全部四路 8B 端到端方案（`P/J/A 1.89`、`B 1.44`；`A vs F` 与 `B vs F` 均 `0W/0T/16L`, `p=0.000031***`, `Cliff's δ = -1.000`）。**8B 严禁端到端扛复杂多约束剧情推进**。
2. **同步抓实旗舰 `F` 的“AI 干瘪腔”病灶，印证双轨解耦架构**：即使 `F` 事实守恒最好（`4.38/5`、硬事实 `100%`），其自动语言指纹仍暴露典型 AI 书面压扁腔——连词密度塌陷至 **`4.2 / 千字`**（`T2×S1` `5.0`），`顺着/往/把` 仍达 **`4.97 / 千字`**（`T2×S1` `6.30`），对白仅 `12.2%`；而本地 8B LoRA 全面恢复自然连词（`11.0–20.2 / 千字`）与对白占比（`18.2–18.9%`），`A` 路将 `顺着/往/把` 压至 `2.82 / 千字`（`T2×S1` 仅 **`0.82 / 千字`**）。这从数据上钉死了 **“旗舰出剧情/硬事实 + 本地 8B `R_deai_v2_orpo` 微块去味 + 异族纯事实裁判”** 的最优分工。
3. **做法 A vs 做法 B 架构定案**：做法 A（`1.89`，`26.7s/千字`）在盲评质量（`B vs A`: `-0.453`, `p=0.0012**`, `Cliff's δ = -0.613`, `1W/3T/12L`；`genre_fit` `-1.12, p=0.000122***`）与吞吐（快 **`7.1×`**）上全面胜出；做法 B 在三路残差放大下硬事实留存跌至 `56.2%`（`T2×S1` `37.5%`）且延迟 `189.7s/千字` 击穿 `90s/120s` 门禁。**结论：生产主力定案做法 A，做法 B 专职逐词归因研究与离线回放。**
4. **模块化热插拔 `A` vs 单一合训 `J`**：盲评四维总均分完全打平（`1.89` vs `1.89`, `p=0.9985`, `Cliff's δ = -0.019`, `6W/4T/6L`；按 4 个独立故事组聚类 `A` 为 **`2W/1T/1L`** 不败率 `75%`），零跨界串词（`100%`），且 `A` 的 `顺着/往/把` 显著更低（`2.82` vs `4.87 / 千字`；`T2×S1` `0.82` vs `6.56 / 千字`）、篇幅达标率更高（`37.5%` vs `25.0%`；`T2×S1` `50.0%` vs `0.0%`），同时保留免重训在线热切优势。

---

## 快速开始（Quick Start）

### 1. 零依赖将 Qwen3 PEFT LoRA 转为 GGUF v3（2 秒级，无需 PyTorch）

```bash
python hotswap_engine/convert_qwen3_lora_gguf.py \
  ./adapters/C0_v1/best_adapter \
  --outfile ./models/gguf_loras/C0_v1.gguf \
  --outtype f16
```

### 2. 挂载前清单硬门禁校验（防双挂 `C0` / 哈希漂移 / 互斥冲突）

```bash
python hotswap_engine/manifest_validator.py \
  --manifests ./adapters/C0_v1 ./adapters/T1_v1 ./adapters/S1_v1 ./adapters/R_deai_v1 \
  --expected-base Qwen/Qwen3-8B-Base \
  --expected-revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4
```

### 3. 做法 A：RTX 4060 启动 `llama-server` 多 LoRA 实时热插拔

```bash
llama-server \
  -m ./models/gguf_base/Qwen3-8B-Base.i1-Q4_K_M.gguf \
  -ngl 99 -c 2048 --port 8080 \
  --lora-scaled ./models/gguf_loras/C0_v1.gguf:1.0 \
  --lora-scaled ./models/gguf_loras/R_deai_v1.gguf:0.75 \
  --lora-scaled ./models/gguf_loras/T1_v1.gguf:0.45 \
  --lora-scaled ./models/gguf_loras/S1_v1.gguf:0.35
```

运行期间可直接通过 `POST http://127.0.0.1:8080/lora-adapters` 动态调整任意槽位倍率（设为 `0.0` 即零重启无损回退）。

### 4. 做法 B：零 GPU 离线体验逐词 Logits 融合与每字归因 Trace

```bash
python hotswap_engine/logits_fusion_engine.py --mock-demo
```

### 5. 16GB T4 训练防 OOM 离线预检 & 5 路消融评测演练

```bash
# 训练前门禁预检（核验 R10 封存红线 T2×S1=0、步数排期与冻结 C0 指纹，不加载 PyTorch）
python train_lora/t08_train_modular_lora.py \
  --slot T1 \
  --train-data ./data/T1_train.jsonl \
  --val-data ./data/val.jsonl \
  --c0-mode frozen_stack \
  --c0-adapter ./adapters/C0_v1/best_adapter \
  --out-dir ./outputs/T1_v1 \
  --dry-run-check

# 5 路消融评测 + 盲评打包 + 非参数解盲统计全链路演练
python evaluation/ablation_runner.py --dry-run
```

---

## 仓库目录结构

```text
novel-lora/
├── configs/                 # 基线配置、推理/解码协议与领域词表 (project_baseline.yaml, inference_spec.yaml)
├── data_pipeline/           # 语料台账、作者物理隔离切分、反向抽骨与双病灶 R_deai 回译装配管线
├── upstream_isolation/      # T10 物理清空上下文隔离排戏引擎 (context_isolated_runner.py)
├── train_lora/              # T08 模块化训练 (ChunkedLMHeadTrainer)、T08b ORPO 轻量对齐与 Kaggle Runbook
├── hotswap_engine/          # 零依赖 GGUF 转换器、manifest_validator 门禁、做法 B Logits 引擎与微块去味执行器
├── metrics_dashboard/       # 7 项中文真人语言指纹体检器与 JS 散度分析引擎
├── evaluation/              # 叙事故障探针、5 路消融批跑管线与双盲打分解盲系统
├── web_demo/                # 逐词模块贡献度交互回放与盲评静态展示数据
├── public_examples/         # 经逐项脱敏审查的最小可复现合成示例
└── docs/                    # 项目文档、硬核工程复盘博客与算法/LLM 工程面试题库
```

---

## 开源合规与数据隔离声明

- **严格版权与隐私隔离**：本公开仓库仅包含训练/推理代码、评测框架、协议配置与完全脱敏的合成示例；任何受版权保护的原书语料、未发表大纲、个人私有权重及封存终测题库均通过 `.gitignore` 物理隔离，绝不进入公开版本控制。
- **严谨实验纪律**：所有训练与验证集均遵循 **8 训 2 验作者级物理隔离**；未见组合 **`T2×S1`（东方仙侠 × 日轻轻快风）** 在训练加载器层硬拦截，仅在终测解封用于验证真正的跨轴零样本组合外推能力。
