# OpenModel AI Proxy

一款轻量级 AI API 协议转换代理，解决 WorkBuddy/CodeBuddy 通过自定义模型接入 [OpenModel](https://openmodel.ai) 时的协议兼容问题。

## 问题

WorkBuddy 内置 LiteLLM 在转发 Anthropic 格式请求时，将 `web_search` 工具序列化为 `type: "custom"`，但 OpenModel 的 Messages API 只接受 `web_search_20250305` 或 `web_search_20260209`，导致 `400 BadRequestError`。

## 解决方案

Python Flask 代理，监听 `localhost:3000`，做三层修正：

1. **协议转换**：OpenAI Chat Completions ↔ Anthropic Messages
2. **工具参数修复**：`type: "custom"` → `web_search_20250305`，`parameters` → `input_schema`
3. **消息结构规范化**：合并连续的 user/tool 消息、转换 tool_choice、处理 thinking 块

## 架构

```
WorkBuddy → Chat Completions → localhost:3000 (代理) → Messages → api.openmodel.ai
```

## 部署

### 前提

- Python 3.8+
- pip install flask requests

### 启动

```bash
python3 proxy-server.py 3000
```

或使用脚本：

```bash
./start-proxy.sh
./stop-proxy.sh
```

### 验证

```bash
curl -s http://localhost:3000/
# 输出: OK
```

## WorkBuddy 配置

编辑 `~/.workbuddy/models.json`，添加自定义模型：

```json
[
  {
    "id": "deepseek-v4-flash",
    "name": "DeepSeek V4 Flash",
    "vendor": "Custom",
    "url": "http://127.0.0.1:3000/v1",
    "apiKey": "sk-placeholder",
    "supportsToolCall": true,
    "supportsImages": false,
    "supportsReasoning": true,
    "supportsStreaming": true,
    "useCustomProtocol": false
  }
]
```

重启 WorkBuddy，底部模型菜单选择 "DeepSeek V4 Flash"。

## 兼容性

- ✅ macOS (Intel/Apple Silicon)
- ✅ Windows (需安装 Python + Flask)
- ✅ Linux

## 支持的场景

| 场景 | 状态 |
|------|:----:|
| 普通对话 | ✅ |
| 系统提示 + 连续 user 消息 | ✅ |
| AI 编程（读文件/写文件/搜索） | ✅ |
| 多工具调用 | ✅ |
| 多轮工具循环 | ✅ |
| 流式响应 (SSE) | ✅ |
| Thinking/Reasoning 内容 | ✅ |
