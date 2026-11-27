# repetition-monitor

vLLM V1 即插即用（Plug-and-Play）在线流式重复输出检测与拦截插件（Token-Only，`m4_2`）。

无需修改任何 vLLM 源码文件，也无需离线预构建模型词表；通过标准 `vllm.general_plugins` 入口在 `OutputProcessor` 同步挂接，直接复用进程内已加载的分词器，支持 GPU / Ascend NPU、V1 / V2 ModelRunner、TP / PP、MTP 投机解码以及在线 `vllm serve` 与离线 `LLM.generate`。

## 特性

- **零源码补丁**：基于 `vllm.general_plugins` + `PostImportPatcher` 运行时挂载，不修改 `site-packages` 中的 vLLM 文件；`REP_MONITOR_MODE=off` 时零挂钩、零额外开销。
- **主流模型开箱即用**：自动解包 vLLM 内存分词器（ByteLevel BPE、SentencePiece、Tiktoken），一次性构建 5 列 `m4_2` 查表数组并探测 `</think>` 边界与 `tool_call` 区间（支持 Qwen / GLM / DeepSeek / DSML V3.2–V4.1 / Kimi-K2 / Kimi-K3 / Mistral / Llama）。
- **低开销流式检测（`m4_2`）**：纯 `numpy` 依赖，每 64 token 同步评估一次，支持跨 `tool_call` 区间的 `sdup_N16` 自省复述兜圈拦截（工具边界清空未完结残句），每请求内存有界（单段 ≤ 166 KB，跨工具调用 ≤ 220 KB），对越界填充 token ID（`lm_head` padding）自动防护。
- **原生安全拦截与标准日志**：`intercept` 模式下完整复用 vLLM 原生 `stop_string` 终止路径（`finish_reason="stop"`、`stop_reason="repetition_monitor: <reason>"`），自动通过 `reqs_to_abort` 通知 EngineCore 释放 KV cache；绝不覆盖用户自定义 `stop` 字符串或引擎的 `EOS`/`length` 结束原因。告警与异常统一通过 Python 标准 `logging`（`repetition_monitor` logger）输出，全链路 Fail-Open。

## 快速开始

### 1. 安装

```bash
pip install -e /path/to/repetition_monitor
```

> 在 macOS exFAT 磁盘同步代码到 Linux 服务器时请排除 `._*` 文件：`rsync -a --exclude '._*' repetition_monitor/ <目标>/`。

### 2. 开启即插即用拦截

```bash
REP_MONITOR_MODE=intercept vllm serve /path/to/your-model ...
```

> 若部署环境显式设置了 `VLLM_PLUGINS` 白名单，请确保包含 `repetition_monitor`（例如 `VLLM_PLUGINS=repetition_monitor,...`）。

## 环境变量配置

| 变量 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `REP_MONITOR_MODE` | `off` \| `intercept` | `off` | `off` 零挂钩零开销；`intercept` 命中循环即终止请求 |
| `REP_MONITOR_TOOL_CALL` | `exclude` \| `off` | `exclude` | 自动跳过 `tool_call` 区间（同时保护显式 `<think>...</think>`） |
| `REP_MONITOR_THINK_END` | `auto` \| `none` \| `<token_id>` | `auto` | 思考/回答段边界；`auto` 自动从分词器探测，`none` 为纯对话模式 |
| `REP_MONITOR_CONFIG` | `m4_2` \| `/path/to/config.json` | `m4_2` | 重复检测规则配置文件（默认内置 `m4_2`，可传自定义 JSON 路径） |
| `REP_MONITOR_TOKENIZER` | 模型目录 / `tokenizer.json` / `.npz` | 空（自动读取 vLLM） | 仅在 `--skip-tokenizer-init` 或需手动覆盖分词器时设置 |
| `REP_MONITOR_STOP_PREFIX` | 字符串 | `repetition_monitor: ` | 拦截触发时写入 `stop_reason` 的前缀 |

## 离线 / Python API 用法

```python
from repetition_monitor import RepDetector

# 支持传入内存 tokenizer、本地模型目录、tokenizer.json 或 .npz
det = RepDetector("/path/to/model_dir")
st = det.start()
for chunk in token_id_chunks:
    res = det.feed(st, chunk)
    if res is not None:
        print("Repetition detected:", res.fired_at, res.reason)
        break
res = res or det.finish(st)
```

## 运行测试与冒烟验证

```bash
# 单元测试 + 与实验仓逐条等价回归
python -m pytest -q

# 检查 vllm.general_plugins 入口是否注册成功
python scripts/smoke_vllm.py --check-plugin

# 对已开启 REP_MONITOR_MODE=intercept 的 vLLM 服务做端到端拦截冒烟
python scripts/smoke_vllm.py --url http://127.0.0.1:8000 --model <served-model-name>
```
