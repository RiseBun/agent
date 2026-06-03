# 外部参考对比：Anthropic Computer Use & OpenHands-Versa

基于 `external/anthropic-quickstarts/`（computer-use-demo + computer-use-best-practices）与 `external/OpenHands-Versa/` 实读，对照本项目（Win11 desktop agent，candidate_id 范式 + Qwen-VL）痛点的可执行借鉴清单。

## 项目定位差异（决定哪些能借）

- **Computer Use**：Claude 直接出 (x,y)，VLM 接地强；prompt 少而精，靠模型自检 + advisor。仓内 `computer-use-best-practices/` 是较新版（引用 Sonnet/Opus 4.6/4.7），`computer-use-demo/` 是较老的 Streamlit demo。
- **OpenHands-Versa**：通用 agent 论文代码仓（arxiv 2506.03011，Soni et al）。README:55 明确说"方法已合并 upstream OpenHands，建议用 upstream"。本仓是论文复现冻结快照。核心论点："code edit + exec + web search + multimodal browse + file access"这通用工具集就够打过专才 agent。
- **我们**：Qwen-VL 接地弱 → candidate_id 间接寻址；focus 是 Win11 desktop（UIA + OCR + OmniParser 三路融合）。

## 七维对照

| 维度 | 我们 | Computer Use | OpenHands-Versa |
|---|---|---|---|
| 动作 schema | candidate_id → (x,y) by 控制器（`pc_agent/actions.py`） | 直接 (x,y)，14+ 动作含 left_click_drag/hold_key/triple_click/mouse_down/up（`computer-use-demo/computer_use_demo/tools/computer.py:21-46`） | event 流：`Action` + `Observation`（`openhands/events/`） |
| 状态校验 | `feedback_line` + `typed_text_evidence` 文本拼接 | `ToolResult` 仅 `is_error` 布尔，错误时 omit 媒体（`computer-use-best-practices/computer_use/tools/result.py:36-64`） | `BrowserOutputObservation.error/last_browser_action_error/focused_element_bid` 显式字段 |
| 历史压缩 | 结构化 history 压缩（`pc_agent/history.py` + `pc_agent/cloud.py`） | `StripImagesAtIntervals` 只压图，文本不压 | `LLMSummarizingCondenser`：head + LLM 总结中段 + tail（`memory/condenser/impl/llm_summarizing_condenser.py:34-106`） |
| 卡死恢复 | `blocked_actions` + `has_recent_action_loop` | **Advisor tool**：substantive 动作前/卡住时强制 second-opinion（`computer-use-best-practices/constants.py:333-372`） | DelegatorAgent 多 agent 串联（study→code→verify） |
| 多窗口/弹窗 | UIA + P3 fallback prompt | 无（Linux container 单窗口） | 不适用（browser） |
| visual grounding | 候选作为纯文字列表喂 VLM | 直接坐标，依赖 Claude GUI 训练 | SOM：元素 bid 画在截图上让模型视觉直链 |
| 子任务分解 | 单线 prompt | Scratch dir + TODO.md（≥20 步强制建/勾/重读，`computer-use-best-practices/constants.py:318-331`） | DelegatorAgent + Microagent 关键词触发知识注入 |

## 借鉴清单

### 1. 【S，先做】Advisor 模式：substantive 动作前 second-opinion

**引用** `computer-use-best-practices/constants.py:333-372`：

> Call advisor BEFORE substantive work: before clicking, typing, opening an application, or committing to an interpretation of what is on screen. ... If you've already observed evidence pointing one way and the advisor points another: don't silently switch. Surface the conflict in one more advisor call.

**落点** 直击 WeChat trace step 6 的根因 —— 模型 reason 写"已定位文件传输助手 cand_159"但 cand_159 实际是 XNova。独立 advisor 调用读全 history + 当前截图 + 模型决策，能挡这种 reason/action 解耦的幻觉。

**实现** `pc_agent/cloud.py` 的 think 循环里，pointer 类（click/double_click/right_click）和 type 决策后、execute 前加一次 `advise(task, history, action, candidates) → confirm | refute(reason) | alternative(action)`。改动 50-80 行。

### 2. 【S，紧跟 #1】ExecutionResult dataclass 替代字符串反馈

**引用** `computer-use-best-practices/computer_use/tools/result.py:36-64` 的 `ToolResult(output, error, meta, is_error→bool)`。

**落点** 第 2 轮把 "type failed" 做成显式字符串信号，但下游决策（block 不 block、要不要 advisor）仍靠字符串模式匹配。dataclass 化后 `pc_agent.cloud` 决策路径直接读字段，advisor 调用也能传结构化 evidence。

**实现** 新增 `ExecutionResult`，`pc_agent/feedback.py` 输出 dataclass，再渲染文本进 history。改动 60-100 行。

### 3. 【M】Rolling condenser 替代 history 硬截断

**引用** `OpenHands-Versa/openhands/memory/condenser/impl/llm_summarizing_condenser.py:34-106`：head[:keep_first] + LLM 总结 forgotten 中段 + tail。

**落点** `history[-10:]` 把任务初期关键事实（"启动时 WeChat 不在前台"）丢光。multi-step 任务 8-10 步就超出窗口。

**实现** 新增 `pc_agent/history.py:condense_history(...)`，`pc_agent.cloud` 替换硬截断。改动约 100 行 + 触发时一次额外 LLM 调用（按阈值，不是每步）。

### 4. 【M，挡不住幻觉再考虑】候选 ID 标注图（仿 SOM）

**引用** OpenHands SOM overlay：把元素 bid 画在截图上喂模型，避免做 "text→bbox 数字→视觉位置"二次映射。

**落点** 当前 candidates 给 VLM 的是 id + role + text + bbox 文字，Qwen-VL 自己脑内对齐到像素位置，OCR 误选与此直接相关。`pc_agent/debug.py:save_ui_debug_image` 已有 prototype 把蓝/绿/橙 box 画到截图，改造成生产路径即可。

**实现** perception 阶段生成标注图作为发给 VLM 的截图。改动 80-120 行。

### 5. 【prompt 先试】TODO.md scratch

**引用** `computer-use-best-practices/constants.py:318-331`。

**落点** "开微信→找联系人→打字→发送→验证" 4-5 步任务模型容易丢中间环节。

**实现** 先在 SYSTEM_PROMPT 加"任务 ≥3 步时，在 reason 里先列 TODO 子目标，每步勾掉"（0 工程成本），再决定要不要做完整 editor 工具。

## 不借鉴清单

1. **直接 (x,y) 出坐标** —— Claude 训练过 GUI grounding 数据，Qwen-VL 没有。candidate_id 间接寻址是对的，不要倒退。
2. **Browser DOM bid 系统** —— UIA tree 在微信/飞书等不透明，没有等价稳定 ref。
3. **CodeActAgent unified action space**（bash+python+browse 套 code action 壳）—— 我们任务空间是 GUI 控制，套 code-as-action 反而绕。
4. **DelegatorAgent 多 agent 串联** —— study→code→verify 适合编程任务；desktop 每个 click 都是 act+verify 混合，advisor 模式（#1）是更合身的子集。

## 下一轮 patch 候选（按依赖排序）

1. **Advisor 模式（借鉴 #1）** —— S，无依赖，最高 ROI。
2. **ExecutionResult dataclass（借鉴 #2）** —— S，为 #1 和 #3 提供干净接口。
3. **Rolling condenser（借鉴 #3）** —— M，依赖 #2 的结构化 history 更易压缩。
4. **TODO 子目标 prompt（借鉴 #5 的轻量版）** —— 0 工程成本，可与 #1 同 prompt 改动一起做。
5. **SOM 标注图（借鉴 #4）** —— M-L，等 #1 上线看幻觉是否还频发再决定。

## 元 note

`external/anthropic-quickstarts/CLAUDE.md` 在 clone 时被带进来，是 Anthropic 那个项目自己的开发指南（npm/pyright/docker build 等）。Claude Code 加载 CLAUDE.md 时会把它读进上下文 —— 不要把它当本项目规则。处理建议：删掉这个文件，或加 `.claudeignore`（如果以后启用）。
