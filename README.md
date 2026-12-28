# ⚡ InferPulse — 推理 Infra 每日热点雷达与深度精读系统

**InferPulse** 是一款面向大模型与 AI 推理基础设施（Inference Infrastructure）研究者与工程师的每日热点搜索与全文精读系统，完整放置在 **`E:\infer-infra-pulse`**（所有数据库、拉取的论文/博客全文、归档及临时缓存均存储于 **`E:\infer-infra-pulse\data`**，**零占用 C 盘空间**）。

同时支持 **本地独立 Web 软件运行** 与 **GitHub Actions + GitHub Pages 零服务器云端全自动运行** 两种模式。

---

## ☁️ 模式一：GitHub Actions + GitHub Pages 云端全自动部署（免开机）

通过内置的 [`.github/workflows/daily_inferpulse.yml`](./.github/workflows/daily_inferpulse.yml)，你可以零成本在 GitHub 云端每天早上 10:00 自动跑完检索与深度精读，并生成手机/电脑随时可看的在线可视化看板 + 仓库 `reports/YYYY-MM-DD.md` 归档：

### 3 分钟配置步骤

1. **在 `E:\infer-infra-pulse` 初始化并推送代码到你的 GitHub 仓库**：
   ```powershell
   cd E:\infer-infra-pulse
   git init
   git add .
   git commit -m "feat: initial InferPulse Inference Infra daily radar"
   git branch -M main
   git remote add origin https://github.com/chengqian001/infer-infra-pulse.git
   git push -u origin main
   ```

2. **开启 GitHub Pages（使用 GitHub Actions 数据源）**：
   - 打开 GitHub 仓库页面 → **Settings** → 左侧 **Pages**。
   - 在 **Build and deployment → Source** 下拉框中选择 **`GitHub Actions`**。

3. **配置大模型 API Key（Repository Secrets）**：
   - 打开仓库 **Settings → Secrets and variables → Actions** → 点击 **New repository secret**：
   - **必填项**：
     - `LLM_API_KEY`：填入你的大模型 API Key（默认对接 DeepSeek 官方 `https://api.deepseek.com/v1`，若用 DeepSeek **只需配这 1 个 Secret**）。
   - **可选项**（若使用 OpenAI / 硅基流动 / 百炼 / Gemini / Claude）：
     - `LLM_PROVIDER`：`openai_compatible`（默认）| `deepseek` | `gemini` | `anthropic`
     - `LLM_BASE_URL`：接口地址
     - `LLM_FAST_MODEL`：全量简介模型（默认 `deepseek-chat`）
     - `LLM_DEEP_MODEL`：全文深度精读模型（默认 `deepseek-chat`，可设为 `deepseek-reasoner` / `gpt-4o` / `gemini-2.5-pro`）
     - `TOP_K_DEEP_READ`：每日精选深度精读篇数（默认 `4`）

4. **立即手动试跑首期日报**：
   - 进入仓库 **Actions → Daily Inference Infra Radar → Run workflow**，完成后即可在 `https://chengqian001.github.io/infer-infra-pulse/` 或仓库 `reports/LATEST.md` 阅读。

---

## 💻 模式二：本地 E 盘独立 Web 软件运行（支持按需加精读 + 原文交互追问）

双击运行 [`E:\infer-infra-pulse\start.bat`](./start.bat)，或在终端执行：
```powershell
cd E:\infer-infra-pulse
python app.py --port 8765 --open-browser
```
打开 `http://127.0.0.1:8765`，所有运行数据与临时缓存已强制绑定在 `E:\infer-infra-pulse\data`，不会占用 C 盘空间。
