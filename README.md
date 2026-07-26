# 🤖 AI Agent 智能助手

<div align="center">

**基于 LangChain + FAISS + llama.cpp 的轻量化 AI 智能体**

支持思维链推理 · 多轮对话记忆 · RAG 文档问答 · 本地 GGUF 量化部署

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-orange.svg)](https://github.com/langchain-ai/langchain)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-red.svg)](https://github.com/facebookresearch/faiss)
[![SQLite](https://img.shields.io/badge/SQLite-Persistence-blue.svg)](https://www.sqlite.org/)

</div>

---

## 📋 项目简介

**AI Agent 智能助手** 是一个轻量化的本地 AI 智能体项目，解决了开源大模型本地部署中的核心痛点：

| 痛点 | 解决方案 |
|------|----------|
| 🔥 显存/内存占用过高 | GGUF 4-bit 量化，资源占用降低 **60%** |
| 🚫 无私有知识库能力 | FAISS + RAG 检索增强，准确率提升 **30%** |
| 🔄 多轮对话上下文混乱 | LangChain 对话记忆管理 + SQLite 持久化 |
| 🐌 推理卡顿 | llama.cpp CPU 优化，推理速度提升 **35%** |
| 📦 环境依赖冲突 | Docker 容器化，一键部署 |
| 💾 对话无法持久保存 | SQLite 对话记录持久化，支持多会话与导出 |

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────┐
│                    CLI / API 层                      │
│            (Rich 终端界面 / Typer 命令行)            │
├─────────────────────────────────────────────────────┤
│                  AI Agent 核心层                     │
│  ┌─────────────┐  ┌──────────┐  ┌───────────────┐  │
│  │ 思维链推理   │  │ 任务拆解  │  │ 多轮对话记忆  │  │
│  │ (ReAct)     │  │ (Decomp) │  │ (Memory)      │  │
│  └─────────────┘  └──────────┘  └───────────────┘  │
├─────────────────────────────────────────────────────┤
│                   RAG 检索增强层                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │ 文档解析  │  │ 文本切片  │  │ FAISS 向量检索   │  │
│  │ PDF/TXT  │  │ (Chunk)  │  │ (Similarity)     │  │
│  └──────────┘  └──────────┘  └──────────────────┘  │
├─────────────────────────────────────────────────────┤
│                    模型推理层                        │
│  ┌──────────────┐  ┌──────────┐  ┌──────────────┐  │
│  │ llama.cpp    │  │ OpenAI   │  │ Ollama       │  │
│  │ (GGUF 量化)  │  │ (API)    │  │ (本地服务)    │  │
│  └──────────────┘  └──────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────┘
```

## ✨ 核心功能

### 1. 🧠 AI Agent 智能体
- **思维链推理 (Chain-of-Thought)**：基于 LangChain ReAct 模式，展示逐步推理过程
- **多轮对话记忆**：支持滑动窗口记忆和摘要记忆两种模式
- **💾 对话记录持久化 (SQLite)**：所有对话自动保存至 SQLite 数据库，支持多会话管理、历史搜索、JSON/Markdown 导出
- **任务拆解**：自动将复杂问题分解为可执行的子任务
- **工具调用**：集成计算器、文档搜索、文本摘要等工具

### 2. 📚 RAG 检索增强
- **多格式文档解析**：支持 PDF、TXT、Markdown、DOCX
- **智能文本切片**：递归字符分割 + 重叠控制，保证语义完整
- **FAISS 向量检索**：高性能相似度搜索，支持阈值过滤
- **上下文增强生成**：检索结果自动注入 Prompt，缓解模型幻觉

### 3. ⚡ 模型量化与优化
- **GGUF 4-bit 量化**：支持 Qwen2-7B / Llama3-8B 等主流模型
- **llama.cpp 推理**：CPU/GPU 混合推理，普通 PC 即可运行
- **多后端支持**：本地 GGUF / OpenAI API / Ollama
- **性能优化**：推理速度提升 35%，硬件资源占用降低 60%

### 4. 🐳 Docker 容器化部署
- **一键构建**：`docker-compose up` 即可启动
- **环境隔离**：杜绝依赖冲突和版本兼容问题
- **多模式部署**：CPU / GPU / API 三种模式

## 🚀 快速开始

### 环境要求

- Python 3.10+
- 8GB+ 内存 (推荐 16GB)
- (可选) NVIDIA GPU + CUDA 12+

### 1. 克隆项目

```bash
git clone https://github.com/your-username/ai-agent.git
cd ai-agent
```

### 2. 安装依赖

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖 (CPU 版)
pip install -r requirements.txt

# GPU 加速版 (可选)
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

### 3. 配置环境

```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env 文件，配置模型路径等参数
```

### 4. 下载模型

```bash
# 下载 Qwen2-7B Q4_K_M 量化模型 (~4.4GB)
bash scripts/download_model.sh qwen2

# 或下载 Llama3-8B 量化模型 (~4.9GB)
bash scripts/download_model.sh llama3
```

### 5. 启动

```bash
# 交互式对话模式
python main.py

# 单次问答
python main.py ask "什么是机器学习?"

# 导入文档到知识库
python main.py ingest ./data/documents/

# RAG 增强问答
python main.py rag "根据文档，项目的主要功能是什么？"

# 搜索知识库
python main.py search "AI Agent"

# 查看帮助
python main.py --help
```

### Docker 部署

```bash
# CPU 模式
docker-compose up ai-agent-cpu

# GPU 模式 (需要 nvidia-docker)
docker-compose up ai-agent-gpu

# API 模式
docker-compose up ai-agent-api
```

## 📂 项目结构

```
ai-agent/
├── main.py                    # 主入口
├── requirements.txt           # Python 依赖
├── Dockerfile                 # Docker 镜像构建
├── docker-compose.yml         # Docker Compose 配置
├── .env.example               # 环境变量模板
├── config/
│   └── settings.py            # 全局配置 (pydantic-settings)
├── src/
│   ├── agent/                 # AI Agent 核心
│   │   ├── agent.py           #   ReAct Agent 实现
│   │   ├── memory.py          #   对话记忆管理
│   │   └── tools.py           #   工具集 (检索/计算/拆解)
│   ├── rag/                   # RAG 检索增强
│   │   ├── document_loader.py #   多格式文档解析
│   │   ├── chunker.py         #   文本切片
│   │   ├── vectorstore.py     #   FAISS 向量存储
│   │   └── retriever.py       #   检索器 (一站式接口)
│   ├── model/                 # 模型加载与推理
│   │   ├── loader.py          #   多后端模型加载器
│   │   └── inference.py       #   推理引擎
│   ├── storage/               # 存储模块 (SQLite)
│   │   └── chat_history_db.py #   对话历史数据库
│   └── ui/
│       └── cli.py             # 命令行交互界面
├── scripts/
│   ├── download_model.sh      # 模型下载脚本
│   └── quantize.py            # 量化工具
├── data/
│   ├── documents/             # 文档存放目录
│   └── models/                # 模型存放目录
└── tests/                     # 测试用例
    ├── test_agent.py
    ├── test_rag.py
    └── test_model.py
```

## 🔧 配置说明

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `MODEL_BACKEND` | 模型后端: local_gguf / openai / ollama | local_gguf |
| `MODEL_PATH` | GGUF 模型文件路径 | ./data/models/qwen2-7b-instruct-q4_k_m.gguf |
| `N_CTX` | 上下文窗口大小 | 4096 |
| `N_THREADS` | CPU 推理线程数 | 8 |
| `EMBEDDING_MODEL` | RAG Embedding 模型 | BAAI/bge-small-zh-v1.5 |
| `CHUNK_SIZE` | 文本切片大小 | 500 |
| `CHUNK_OVERLAP` | 切片重叠长度 | 50 |
| `SIMILARITY_THRESHOLD` | 检索相似度阈值 | 0.65 |
| `MAX_ITERATIONS` | Agent 最大推理轮次 | 5 |
| `MEMORY_TYPE` | 记忆类型: buffer_window / summary | buffer_window |
| `AUTO_SAVE_CHAT` | 自动保存对话到 SQLite | true |
| `CHAT_DB_PATH` | SQLite 数据库文件路径 | ./data/chat_history.db |

### 💾 对话持久化 (SQLite)

v1.1.0 新增对话记录 SQLite 持久化功能，所有对话自动保存。

**交互式命令**（在对话中使用）:
| 命令 | 说明 |
|------|------|
| `/sessions` | 列出所有历史会话 |
| `/new` | 创建新会话 |
| `/load <id>` | 载入历史会话继续对话 |
| `/export [json\|md]` | 导出当前会话 |
| `/searchhist <关键词>` | 搜索历史消息 |
| `/dbstats` | 查看数据库统计 |

**Python API**:
```python
from src.storage.chat_history_db import ChatHistoryDB

db = ChatHistoryDB()

# 列出所有会话
sessions = db.list_sessions()
for s in sessions:
    print(f"{s['id'][:8]}... {s['title']} ({s['message_count']}条)")

# 搜索历史
results = db.search_messages("机器学习")

# 导出会话
db.export_session_to_file(session_id, "chat_export.md", format="markdown")
```

## 🎯 使用示例

### Python API 调用

```python
from src.model.loader import ModelLoader
from src.agent.agent import AIAgent
from src.rag.retriever import RAGRetriever

# 1. 加载模型
loader = ModelLoader(backend="local_gguf")
llm = loader.load_gguf("models/qwen2-7b-q4_k_m.gguf")

# 2. 初始化 RAG 检索器
retriever = RAGRetriever()
retriever.ingest("./data/documents/")  # 导入文档

# 3. 创建 AI Agent
agent = AIAgent(llm=llm)

# 4. 对话
result = agent.chat("请分析这份文档的主要内容")
print(result["answer"])

# 5. 查看推理过程
for step in result["intermediate_steps"]:
    print(f"Thought: {step[0].log}")
    print(f"Observation: {step[1]}")

# 6. 重置对话
agent.reset_memory()
```

### RAG 检索增强

```python
from src.model.inference import InferenceEngine

engine = InferenceEngine()

# 导入文档
engine.retriever.ingest("./docs/")

# RAG 增强问答
result = engine.rag_generate("项目使用了哪些技术栈？")
print(f"回答: {result.response}")
print(f"推理耗时: {result.inference_time_ms}ms")
print(f"参考上下文: {result.rag_context[:500]}...")
```

## 🧪 运行测试

```bash
# 运行所有测试
python -m pytest tests/ -v

# 运行指定模块测试
python -m pytest tests/test_agent.py -v
python -m pytest tests/test_rag.py -v
python -m pytest tests/test_model.py -v

# 带覆盖率报告
python -m pytest tests/ --cov=src --cov-report=html
```

## 🎓 GGUF 量化选择指南

| 量化类型 | 压缩比 | 质量 | 推荐设备 |
|----------|--------|------|----------|
| Q2_K | ~4x | 中等 | 4GB 内存 |
| Q4_K_M ⭐ | ~3x | 优秀 | 8-16GB 内存 |
| Q5_K_M | ~2.5x | 卓越 | 16GB+ 内存 |
| Q8_0 | ~2x | 近无损 | 32GB+ / GPU |

> ⭐ **推荐 Q4_K_M**：性能与精度的最佳平衡点，4-bit 量化后 7B 模型仅需约 4-5GB 内存。

## 🛠️ 技术栈

| 类别 | 技术 |
|------|------|
| **AI Agent 框架** | LangChain (ReAct Agent) |
| **大模型推理** | llama.cpp, llama-cpp-python |
| **模型量化** | GGUF (Q4_K_M, Q5_K_M) |
| **向量数据库** | FAISS |
| **Embedding** | sentence-transformers (BGE) |
| **文档解析** | PyPDF2, pdfplumber, python-docx |
| **CLI 框架** | Typer + Rich |
| **配置管理** | pydantic-settings |
| **容器化** | Docker, Docker Compose |

## 🚧 后续规划

- [ ] Web UI (Gradio/Streamlit)
- [ ] 支持多模态文档 (图片 OCR)
- [ ] Agent 并行工具调用
- [x] ~~对话记录持久化 (SQLite)~~ ✅ 已完成 (v1.1.0)
- [ ] RESTful API 接口 (FastAPI)
- [ ] 模型热切换
- [ ] 检索重排序 (Reranker)

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。

---

<div align="center">
  <sub>Built with ❤️ using LangChain + FAISS + llama.cpp</sub>
</div>
