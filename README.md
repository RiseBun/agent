# AI PC Agent MVP

核心原则：LLM 不直接输出鼠标坐标。LLM 只选择候选 ID 或键盘动作，坐标由控制器从候选 bbox 里计算。

## Architecture

每一步流程：

1. `pc_agent.local` 提供截图：`GET /screenshot`
2. `pc_agent.local` 提供 UIA 树：`GET /ui_tree`
3. `pc_agent.candidates` 融合候选：UIA + OCR + OmniParser
4. `pc_agent.cloud` 把截图 + `CANDIDATES` 发给 VLM
5. VLM 返回 `candidate_id`
6. `pc_agent.cloud` 把 `candidate_id` 解析成 bbox 中心坐标
7. `pc_agent.local` 执行鼠标/键盘动作：`POST /act`
8. `pc_agent.cloud` 用截图 diff + 新一轮候选状态做反馈

候选统一结构：

```json
{
  "id": "cand_3",
  "source": "uia",
  "role": "button",
  "text": "发送",
  "bbox": {"x1": 820, "y1": 540, "x2": 880, "y2": 568},
  "center": {"x": 850, "y": 554},
  "confidence": 1.0
}
```

## Sources

当前已接入：

- `uia`: Windows UI Automation，精准但有些软件内部看不深。
- `ocr`: 可选，读取截图文字。默认启用。需要 Python 包 `pytesseract` 和系统级 Tesseract OCR 引擎；缺失时会在 diagnostics 里标记 unavailable，不影响主流程。
- `omniparser`: 可选外部服务，通过 `OMNIPARSER_URL` 接入。

环境变量：

```env
ENABLE_OCR=1
ENABLE_OMNIPARSER=1
OMNIPARSER_URL=http://127.0.0.1:9000/parse
MAX_CANDIDATES=160
```

没有 OmniParser 服务时可以不设置 `OMNIPARSER_URL`。

## Project layout

```text
pc_agent/          # application package
  cloud.py         # cloud-side planner/orchestrator entrypoint
  local.py         # local FastAPI executor entrypoint
  local_client.py  # HTTP client for the local executor
  state.py         # screen-state capture boundary
  candidates.py    # UIA/OCR/visual candidate fusion
  grounding.py     # active visual grounding fallback for missing candidates
  policy.py        # planning filters and safety gates
  vlm.py           # VLM prompt, request, and response parsing
  assets/          # trace viewer assets
tests/             # script-style regression tests
evals/             # manual eval task suite and report generator
run_*.ps1          # Windows convenience launchers
```

## Environment

项目本地 conda 环境：

```powershell
C:\Users\LPN19\Desktop\agent\.conda-env
```

安装依赖：

```powershell
.\.conda-env\python.exe -m pip install -r requirements.txt
```

`.env` 示例：

```env
DASHSCOPE_API_KEY=your-real-key
VLM_MODEL=qwen-vl-max-latest
VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LOCAL_URL=http://127.0.0.1:8765
```

不要提交 `.env`。

## Run

终端 1：

```powershell
.\run_local.ps1
```

检查端点：

```text
http://127.0.0.1:8765/
http://127.0.0.1:8765/state
http://127.0.0.1:8765/screenshot
http://127.0.0.1:8765/ui_tree
http://127.0.0.1:8765/ocr
http://127.0.0.1:8765/omniparser
http://127.0.0.1:8765/candidates
```

终端 2：

```powershell
.\run_cloud.ps1 "打开记事本并输入你好" 20
```

只查看当前融合候选，不执行动作：

```powershell
.\run_cloud.ps1 "找到发送按钮" 1 -DumpOnly
```

保存带 `candidate_id` 和 bbox 的调试截图：

```powershell
.\run_cloud.ps1 "找到发送按钮" 1 -DumpOnly -DebugImage
```

调试图写入 `debug_observations/`。颜色含义：

- 蓝色：UIA
- 绿色：OCR
- 橙色：OmniParser

## Verify

```powershell
.\.conda-env\python.exe -m compileall -q pc_agent tests
.\.conda-env\python.exe -c "import fastapi, uvicorn, mss, pyautogui, pyperclip, PIL, openai, httpx, dotenv, uiautomation; print('imports ok')"
```

端到端：

```powershell
.\run_cloud.ps1 "打开记事本输入hello" 15
```

## OmniParser

OmniParser 已按外部项目放在：

```text
external/OmniParser
```

下载权重后启动服务：

```powershell
.\run_omniparser.ps1
```

默认服务地址：

```env
OMNIPARSER_URL=http://127.0.0.1:8000
```

OmniParser 官方权重下载命令见 `external/OmniParser/README.md`。它依赖较大的模型和深度学习库，建议作为独立服务运行，不要塞进 `pc_agent.local` 主进程。

## Trace / 可观测性

每次 `run_cloud.ps1 ...` 都会自动开启一个 SPA 查看器，把 agent 每一步的决策过程实时推到浏览器：

```text
http://127.0.0.1:8770/
```

启动时控制台会打印：

```
[trace] viewer at http://127.0.0.1:8770/  (run_id=20260601_150325_xxxxxx)
```

每个 run 落盘到 `.runs/<run_id>/`：

- `meta.json` — task / status (done/fail/stopped/crashed) / 耗时 / 步数
- `events.jsonl` — 决策事件流，按发生顺序逐行 JSON
- `screenshots/` — 每步执行前后的 JPEG 截图

事件类型（按时间线顺序）：

| 事件 | 含义 |
| --- | --- |
| `task_start` / `note` | 任务、TaskIntent、运行配置 |
| `step_start` | 进入第 N 步 |
| `perception` | 截图 + UIA 元素数 + 前台进程，附 `screenshot_path` |
| `candidates` | 融合后的候选列表（按 source 分组计数 + 完整列表） |
| `planning_view` | 哪些候选可见、哪些被 policy 过滤掉（含原因） |
| `vlm_request` | 发给 VLM 的完整 user_text + system_prompt |
| `vlm_response` | VLM 原始回复 + 解析后的 action |
| `vlm_error` | VLM 异常，标记 `fatal` |
| `action_rejected` / `action_blocked` | 模型选了不能用的候选时的拒绝原因 |
| `action_planned` | 候选 id 解析成 (x,y) 后的最终 action |
| `retry` | 触发 OCR/visual fallback |
| `action_executed` / `action_error` | 实际执行 + 异常 |
| `feedback` | 截图 diff、UI state evidence、after 截图 |
| `step_end` / `terminal` / `task_end` | 步骤结束 / done / fail |

环境变量（都可选）：

```env
TRACE_ENABLED=1
TRACE_HOST=127.0.0.1
TRACE_PORT=8770
TRACE_DIR=.runs
```

只看历史 run（不跑 agent）：

```powershell
.\.conda-env\python.exe -m pc_agent.trace serve
```

端口转发到外部观察（例如另一台机器）：

```powershell
$env:TRACE_HOST="0.0.0.0"; .\run_cloud.ps1 "..." 20
```

或者保持 127.0.0.1 通过 SSH/RDP 转发（更安全）。

## OCR

OCR collector 支持：

```env
OCR_ENGINE=auto      # auto / tesseract / easyocr
OCR_LANGS=ch_sim,en
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

`auto` 会先试 Tesseract，再试 EasyOCR。缺少 OCR 引擎时 `/candidates` 会给 diagnostics，但不会影响 UIA 主链路。
