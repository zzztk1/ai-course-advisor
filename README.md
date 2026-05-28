# AI Course Advisor

面向家教与选课咨询场景的 AI 顾问系统。系统聚焦家长高频咨询、课程匹配、试听诊断、价格与排课问答，通过 `LLM + RAG + 规则分流 + 语音链路` 提供可追踪的问答体验。

## 页面预览

![智能选课顾问](docs/screenshots/course-advisor-chat.png)

![运营数据后台](docs/screenshots/course-advisor-dashboard.png)

## 核心能力

- 文本咨询：`POST /api/text-chat`，支持多轮上下文、课程知识库检索和结构化动作建议。
- 语音咨询：`POST /api/voice-session`，支持语音输入、转写、问答和可选语音回复。
- RAG 检索：基于 ChromaDB 的本地知识库检索，支持 metadata 过滤、混合重排和检索追踪。
- 可解释追踪：`GET /api/retrieval-trace/{trace_id}` 可查看命中文档和检索过程。
- 会话指标：`GET /api/conversation-metrics` 汇总咨询量、意图分布、知识库命中与最近会话。
- 前端工作台：React 页面包含智能咨询、语音交互、满意度反馈和运营数据视图。

## 技术栈

- Backend: FastAPI, SQLite, ChromaDB
- Frontend: React, TypeScript, Vite, Tailwind CSS
- Model: OpenAI-compatible LLM API, StepFun by default, optional DeepSeek fallback
- Voice: Whisper STT, Edge-TTS
- Delivery: Docker / docker-compose ready

## 快速开始

安装依赖：

```bash
pip install -r requirements.txt
```

准备配置：

```bash
copy .env.example .env
```

启动后端：

```bash
python src/main.py
```

启动前端：

```bash
cd frontend
npm install
npm run dev
```

默认访问：

- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`

## 环境变量

`.env.example` 中只保留占位符。真实密钥请只放在本地 `.env` 或服务器私有配置中，不要提交到仓库。

```env
STEPFUN_API_KEY=your-stepfun-api-key-here
STEPFUN_API_BASE=https://api.stepfun.com/step_plan/v1
STEPFUN_MODEL=step-3.5-flash
APP_HOST=127.0.0.1
APP_PORT=8000
RAG_TOP_K=4
RAG_DISTANCE_THRESHOLD=1.25
```

## 构建与验证

后端语法检查：

```bash
py -m compileall src benchmarks scripts
```

前端构建：

```bash
cd frontend
npm run build
```

冒烟验证：

```bash
py benchmarks/smoke_test_project1.py
```

## 项目结构

```text
src/                 FastAPI 服务、RAG、语音与指标逻辑
frontend/            React 工作台
knowledge_base/      课程咨询知识库样例
prompts/             顾问模型提示词版本
benchmarks/          冒烟验证与专项评测脚本
docs/screenshots/    README 页面预览图
```

## 对话恢复提炼

项目一旧对话的关键信息已经整理到 [docs/project1-conversation-summary.md](docs/project1-conversation-summary.md)。公开仓库只保留产品背景、实现能力和工程化要点，旧的个人复盘材料、运行日志、数据库、向量库和本地密钥均不进入版本库。
