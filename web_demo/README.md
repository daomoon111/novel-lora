# Novel-LoRA · 交互式可解释性回放与求职作品集在线展示 Demo（T14 + T18）

> **零后端 · 零构建工具链 · 无外部 CDN 硬依赖**
>
> 双击 `index.html` 即可离线查看内置示例。对外展示前，按第五节核对本次发布的样例、内联数据和页面内容。

---

## 一、核心功能一览

1. **Tab 1 · 逐字模块贡献度交互回放器（`T14` 核心亮点）**
   - 兼容 `trace_schema_version = "v2.3-token-trace-1.0"` JSON，支持拖拽或点击导入经审查的 Trace。
   - 内置两组西幻示例，固定 `C0 + T1 + R_deai`，分别展示 S1 和 S2 的效果。
     - 《石炉酒馆的龙鳞讨价》（`C0 + T1 + S1 + R_deai`）
     - 《雨夜磨坊的空匣交割》（`C0 + T1 + S2 + R_deai`）
   - **逐字热力着色与播放**：按主导模块（`C0` 灰蓝、`T1/T2` 琥珀金、`S1/S2` 翡翠绿/靛紫、`R_deai` 珊瑚红）显示柔和底色与残差强度下划线；支持单一模块过滤、倍速逐字播放、进度滑块与键盘快捷键（`←`/`→`/`Space`/`Esc`）。
   - **交互式 Token 检验面板**：悬停预览 / 点击锁定任意词元，实时展示 ① 各模块 Logit 残差贡献瀑布图；② Top-5 候选词融合后概率 vs 纯 `C0` 原概率对比（标注被抑制的 AI 套词与跨界串词）；③ 实时熵值、置信边际与模块权重快照。
   - **演示权重沙盒**　拖动 `w_T / w_S / w_R`，前端按词元重算 `z_fused = z_C0 + w_T·Δ_T + w_S·Δ_S + w_R·Δ_R` 与 Softmax 分布，标出选词翻转（Flip）的位置。`Σw ≤ 1.80` 仅为 Demo 的演示护栏。
   - **微块去 AI 味重铸**　生产重铸模式固定 `T1=T2=0.0`，单块任务权重之和不超过 `1.25`，冻结的 C0 单计。演示沙盒参数仅用于可视化回放。

2. **Tab 2 · 五路消融对比与盲评打分台（`T15 / T17`）**
   - 内置 5 路示例（`F 旗舰直出 / P 纯提示词 / J 单一合训 / A 做法 A 叠权 / B 做法 B 融合`），支持导入 `blind_eval_pack.json`。
   - **演示解盲**　用内置示例练习盲评。页面打乱顺序并显示 `方案 α / β / γ / δ / ε`。完成 4 个维度的 1–5 分打分后，可导出评分 JSON 或解盲查看示例排名。
   - **正式评测**　遵循 [项目总览](../README.md) 严格执行 **先锁分，再解盲**。评审者只接收匿名包，评审期间不得使用页面解盲。收齐并锁定评分 JSON 后，由保管映射的人员统一解盲。演示排名和分数不得写入正式评测结论。
   - **7 项真人指纹指标横向对比**：纯 SVG 分面条形图 + 数值矩阵表，带真人参照基线虚线标尺（连词密度、空间动作介词 `顺着/往/把`、AI 套词数、句长标准差、段长呼吸均值、对白占比、虚词 JS 散度）。

3. **Tab 3 · 工程实测与架构看板（`T08 / T10`）**
   - 纯 SVG 交互式绘制 **`C0@v1` 真实训练与验证损失 7 连降曲线**（`step 10→70: 2.85589 → 2.80854`，`best_adapter_sha1 = b023699081d6e5fb`）。
   - 纯 SVG 三轴正交端到端系统架构图、`ChunkedLMHeadTrainer` 显存降压原理与 T4 15GB 显存对比图（`~15.9 GB OOM → 10.44 GB PASS`），以及 `T10` 在指定测试样本上的上下文隔离结果。

---

## 二、目录文件清单

| 文件 | 作用 |
|---|---|
| `index.html` | 单页应用入口（支持暗色 / 亮色一键切换） |
| `styles.css` | 双主题样式系统（无任何外部字体/CSS CDN 依赖） |
| `app.js` | 前端实时 Logits 融合计算引擎、盲评打分状态机、纯 SVG 图表渲染器 |
| `sample_traces.json` | `v2.3-token-trace-1.0` 示例 Trace，可拖入测试或用于对齐 Schema |
| `sample_blind_eval_pack.json` | 标准 `v2.3-blind-eval-1.0` 五路盲评示例包 |
| `sample_data.js` | 与上述两份 JSON 及真实 `C0@v1` 数值曲线同步的内联镜像，确保直接双击 `file://` 打开零 CORS 报错 |
| `README.md` | 本使用与零成本部署说明 |

---

## 三、本地运行（零安装）

### 方式 1：直接双击打开（离线零依赖）
直接双击 `web_demo/index.html` 用 Chrome / Edge / Firefox / Safari 打开即可完整体验全部交互功能（无需联网、无需 npm/Node/Python）。

### 方式 2：本地静态 HTTP 预览（可选）
```bash
cd web_demo
python -m http.server 8080
# 浏览器访问 http://127.0.0.1:8080
```

---

## 四、零成本一键部署上线（GitHub Pages / 阿里云 OSS）

### 方案 A · GitHub Pages（完全免费，推荐求职简历直链）
1. 推送前逐项核对待发布文件，只发布已经审查的公开内容。`.gitignore` 无法排除已经被 Git 跟踪的文件。
2. 若希望直接以 `web_demo/` 为站点根目录，可在仓库新建 `.github/workflows/pages.yml`（使用官方 `actions/upload-pages-artifact` 将 `path: './web_demo'` 发布至 Pages），或在仓库 **Settings → Pages → Source** 选择主分支 `/root` 并访问 `https://<your-username>.github.io/<repo-name>/web_demo/`。
3. 生效后约 1–2 分钟即可获得全球 HTTPS 永久展示链接，直接贴入简历项目经历即可。

### 方案 B · 阿里云 OSS 静态网站托管（国内访问极速，学生券近似 0 元）
1. 在阿里云对象存储 OSS 控制台创建一个标准存储 Bucket（地域选华东/华北，读写权限设为**公共读**，或在绑定自有域名后开启静态托管）。
2. 将 `web_demo/` 下 6 个运行文件上传至 Bucket 根目录：
   - `index.html`、`styles.css`、`app.js`、`sample_data.js`、`sample_traces.json`、`sample_blind_eval_pack.json`
   - 命令行示例（使用 `ossutil`）：
     ```bash
     ossutil cp -r ./web_demo/ oss://<your-bucket-name>/ --exclude "README.md"
     ```
3. 在 OSS 控制台进入 **数据管理 → 静态页面**，将「默认首页」设为 `index.html` 并保存。
4. 绑定已备案自定义域名（可选开启 HTTPS 免费证书与 CDN 缓存），整站体积仅约 `380 KB`，常规简历访问流量费趋近于 `0 元/月`。

---

## 五、脱敏范围与发布核对

- **示例数据**　核对 `sample_traces.json` 中的提示、正文和候选词，以及 `sample_blind_eval_pack.json` 中的题面和五路候选。比对 `sample_data.js` 的内联副本，避免只更新外部 JSON。
- **页面与指标**　检查 `index.html`、`app.js` 和 `styles.css` 中的展示内容、注释与资源引用。训练曲线、显存和隔离测试只展示可公开的数值和测试条件，结论限于对应实验。
- **发布边界**　逐项排查原书片段、未发表稿件、账号、凭据、私有路径和解盲映射。发布包不带模型权重。核对结果只适用于本次审查的文件版本，后续导入的 Trace、盲评包、评分导出及替换样例需另行审查。
