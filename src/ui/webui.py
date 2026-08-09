"""
AI Agent 智能助手 - Gradio Web UI

基于 Gradio 构建的 Web 交互界面，提供:
- AI 多轮对话 (Agent 思维链推理)
- RAG 知识库增强问答
- 文档导入与管理
- 图片 OCR 文字提取
- 会话历史管理 (SQLite)
- 系统状态监控

启动方式:
    python main.py web
    python main.py web --port 8080 --share
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import gradio as gr

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("webui")

# ============================================
# 全局延迟加载单例 (避免启动时加载模型)
# ============================================

_agent = None
_engine = None
_retriever = None
_ocr_engine = None
_db = None

def get_engine():
    """获取推理引擎 (懒加载)"""
    global _engine
    if _engine is None:
        from src.model.inference import InferenceEngine
        _engine = InferenceEngine()
        logger.info("推理引擎已加载")
    return _engine

def get_agent():
    """获取 AI Agent (懒加载)"""
    global _agent
    if _agent is None:
        from src.agent.agent import AIAgent
        engine = get_engine()
        _agent = AIAgent(llm=engine.llm)
        logger.info("AI Agent 已加载")
    return _agent

def get_retriever():
    """获取 RAG 检索器 (懒加载)"""
    global _retriever
    if _retriever is None:
        from src.rag.retriever import RAGRetriever
        _retriever = RAGRetriever()
        logger.info("RAG 检索器已加载")
    return _retriever

def get_db():
    """获取对话历史数据库 (懒加载)"""
    global _db
    if _db is None:
        from src.storage.chat_history_db import ChatHistoryDB
        _db = ChatHistoryDB()
        logger.info("对话数据库已连接")
    return _db


# ============================================
# CSS 样式
# ============================================

CUSTOM_CSS = """
/* 全局中文字体优化 */
.gradio-container {
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
}

/* 聊天区域 */
.chatbot-container {
    min-height: 500px;
}

/* 代码块样式 */
code, pre {
    font-family: "Cascadia Code", "Fira Code", "Consolas", monospace !important;
}

/* 状态指示灯 */
.status-ok { color: #22c55e; font-weight: bold; }
.status-warn { color: #f59e0b; font-weight: bold; }
.status-error { color: #ef4444; font-weight: bold; }

/* 页脚 */
.footer {
    text-align: center;
    color: #888;
    font-size: 0.85em;
    margin-top: 1em;
    padding: 1em;
    border-top: 1px solid #eee;
}
"""


# ============================================
# Tab 1: AI 对话
# ============================================

def chat_fn(message: str, history: List[Dict[str, str]]) -> Generator:
    """
    对话处理函数 (生成器, 支持流式输出)

    Args:
        message: 用户当前输入
        history: Gradio 聊天历史 [{"role": "user", "content": "..."}, ...]

    Yields:
        更新后的完整聊天历史
    """
    if not message.strip():
        yield history
        return

    # 初始化 Agent
    try:
        agent = get_agent()
    except Exception as e:
        err_msg = f"❌ 初始化失败: {str(e)}\n\n请检查:\n- `.env` 配置文件\n- 模型文件是否存在\n- 依赖是否已安装"
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": err_msg})
        yield history
        return

    # 添加用户消息
    history.append({"role": "user", "content": message})

    # 执行推理
    try:
        result = agent.chat(message)
        answer = result.get("answer", "（无回答）")

        # 附加工具调用信息
        tool_calls = result.get("tool_calls", [])
        if tool_calls:
            tools_summary = "\n\n---\n🔧 **调用了工具**: " + ", ".join(
                f"`{tc['tool']}`" for tc in tool_calls
            )
            answer += tools_summary

        history.append({"role": "assistant", "content": answer})
    except Exception as e:
        history.append({"role": "assistant", "content": f"❌ 推理出错: {str(e)}"})

    yield history


def reset_chat() -> Tuple[List, str]:
    """重置对话"""
    try:
        agent = get_agent()
        agent.reset_memory()
        return [], "✅ 对话已重置"
    except Exception:
        return [], "⚠️ Agent 未初始化"


def get_session_info() -> str:
    """获取当前会话信息 (不强制加载模型)"""
    global _agent
    if _agent is not None:
        try:
            sid = _agent.session_id
            if sid:
                return f"📋 会话: `{sid[:16]}...`"
        except Exception:
            pass
    return "📋 会话: 未初始化 (发送第一条消息时自动加载模型)"


# ============================================
# Tab 2: RAG 知识库问答
# ============================================

def rag_chat_fn(query: str, top_k: int) -> Tuple[str, str, str]:
    """
    RAG 增强问答

    Returns:
        (回答, 参考文档, 耗时信息)
    """
    if not query.strip():
        return "", "", ""

    try:
        engine = get_engine()
        result = engine.rag_generate(query, top_k=top_k)

        # 参考文档
        ref_docs = result.rag_context[:2000] if result.rag_context else "（知识库中未找到相关文档）"

        # 耗时
        timing = f"⏱ 推理耗时: {result.inference_time_ms:.0f}ms | 后端: {result.model_backend}"

        return result.response, ref_docs, timing
    except Exception as e:
        return f"❌ RAG 问答失败: {str(e)}", "", ""


def get_rag_stats() -> str:
    """获取 RAG 知识库状态"""
    try:
        retriever = get_retriever()
        stats = retriever.vectorstore
        return (
            f"📚 向量数: **{stats.count}** | "
            f"切片大小: {retriever.chunk_size} | "
            f"是否为空: {'是' if stats.is_empty else '否'}"
        )
    except Exception as e:
        return f"⚠️ 知识库不可用: {str(e)}"


# ============================================
# Tab 3: 文档管理
# ============================================

def ingest_documents(files: List[Any]) -> str:
    """
    导入文档到知识库

    Args:
        files: Gradio 上传的文件列表 (可能是临时文件路径或文件对象)

    Returns:
        导入结果摘要
    """
    if not files:
        return "⚠️ 请先上传文件"

    import tempfile
    import shutil
    import os

    retriever = get_retriever()

    results = []
    total_chunks = 0

    for f in files:
        try:
            # Gradio 文件对象: 可能是路径字符串或 FileData 对象
            if isinstance(f, str):
                file_path = f
                file_name = Path(f).name
            elif hasattr(f, 'name'):
                file_path = f.name
                file_name = Path(f.name).name
            else:
                results.append(f"⚠️ 未知文件类型: {f}")
                continue

            if not os.path.exists(file_path):
                results.append(f"❌ 文件不存在: {file_name}")
                continue

            # 导入单个文件
            count = retriever.ingest(file_path)
            total_chunks += count
            results.append(f"✅ `{file_name}` → {count} 个分片")

        except Exception as e:
            file_name = getattr(f, 'name', str(f))
            results.append(f"❌ `{Path(file_name).name}` 导入失败: {str(e)}")

    summary = f"## 导入完成! 共 {total_chunks} 个分片入库\n\n" + "\n".join(results)
    return summary


def search_knowledge_base(query: str, top_k: int) -> Any:
    """
    搜索知识库

    Returns:
        (results_dataframe, result_count_text)
    """
    if not query.strip():
        return None, ""

    try:
        retriever = get_retriever()
        if retriever.vectorstore.is_empty:
            return None, "⚠️ 知识库为空，请先导入文档"

        docs = retriever.search(query, top_k=top_k)

        if not docs:
            return None, "未找到相关结果"

        # 构建表格数据
        rows = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "?")
            score = doc.metadata.get("score", 0)
            content = doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
            rows.append([i, source, f"{score:.2%}", content])

        import pandas as pd
        df = pd.DataFrame(rows, columns=["#", "来源", "相关度", "内容"])
        return df, f"找到 {len(docs)} 条结果"

    except Exception as e:
        return None, f"❌ 搜索失败: {str(e)}"


# ============================================
# Tab 4: OCR 图片识别
# ============================================

def ocr_image(image: Any, backend_choice: str, lang_choice: str) -> Tuple[str, str]:
    """
    对上传的图片执行 OCR

    Args:
        image: Gradio 图片上传 (可能是路径字符串或 numpy array)
        backend_choice: OCR 后端
        lang_choice: 语言代码

    Returns:
        (识别文字, 引擎信息)
    """
    if image is None:
        return "", "⚠️ 请先上传图片"

    from src.rag.ocr_engine import OCREngine

    try:
        # 解析语言
        languages = [l.strip() for l in lang_choice.split(",")] if lang_choice else None

        # 初始化 OCR 引擎
        engine = OCREngine(backend=backend_choice or None, languages=languages)

        if not engine.is_available:
            return "", "❌ 没有可用的 OCR 引擎!\n\n请安装:\n- Tesseract OCR (推荐)\n- 或 `pip install easyocr`"

        # 获取图片路径
        if isinstance(image, str):
            image_path = image
        elif hasattr(image, 'name'):
            image_path = image.name
        else:
            # numpy array - 需要保存为临时文件
            import tempfile
            import numpy as np
            from PIL import Image as PILImage
            if isinstance(image, np.ndarray):
                tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                PILImage.fromarray(image).save(tmp.name)
                image_path = tmp.name
            else:
                return "", "⚠️ 不支持的图片格式"

        # 执行 OCR
        start = time.time()
        text = engine.extract_text(image_path)
        elapsed = time.time() - start

        engine_info = (
            f"🔧 引擎: **{engine.backend}** | "
            f"语言: {lang_choice or 'auto'} | "
            f"耗时: {elapsed:.1f}s | "
            f"字符数: {len(text)}"
        )

        return text, engine_info

    except Exception as e:
        return "", f"❌ OCR 识别失败: {str(e)}"


def get_ocr_status() -> str:
    """获取 OCR 引擎状态"""
    try:
        from src.rag.ocr_engine import OCREngine
        engine = OCREngine()

        tesseract_ver = OCREngine.check_system_tesseract()
        status_lines = []

        if engine.is_available:
            status_lines.append(f"✅ OCR 可用 | 后端: **{engine.backend}**")
        else:
            status_lines.append("❌ OCR 不可用")

        if tesseract_ver:
            status_lines.append(f"✅ Tesseract: v{tesseract_ver}")
        else:
            status_lines.append("⚠️ Tesseract 未检测到 (需系统安装)")

        # 检查 EasyOCR
        try:
            import easyocr
            status_lines.append("✅ EasyOCR: 已安装 (Python)")
        except ImportError:
            status_lines.append("⚠️ EasyOCR: 未安装 (`pip install easyocr`)")

        status_lines.append(f"🔧 预处理: {'启用' if engine.status.get('preprocessing', True) else '禁用'}")
        status_lines.append(f"📐 DPI: {engine.status.get('dpi', 300)}")

        return "\n".join(status_lines)

    except Exception as e:
        return f"❌ 状态检测失败: {str(e)}"


# ============================================
# Tab 5: 会话管理
# ============================================

def list_sessions(search_term: str = "") -> Any:
    """列出所有历史会话"""
    try:
        db = get_db()
        sessions = db.list_sessions(limit=50, search=search_term if search_term else None)

        if not sessions:
            return None, "暂无历史会话"

        rows = []
        for s in sessions:
            sid = s["id"][:12] + "..."
            title = (s.get("title") or "新对话")[:40]
            msg_count = s.get("message_count", 0)
            updated = s.get("updated_at", "")[:19].replace("T", " ")
            rows.append([sid, title, msg_count, updated])

        import pandas as pd
        df = pd.DataFrame(rows, columns=["会话 ID", "标题", "消息数", "更新时间"])
        return df, f"共 {len(sessions)} 个会话"

    except Exception as e:
        return None, f"❌ 读取会话失败: {str(e)}"


def load_session(session_id: str) -> str:
    """载入历史会话到当前 Agent"""
    if not session_id.strip():
        return "⚠️ 请输入会话 ID"

    try:
        agent = get_agent()
        db = get_db()

        # 支持 ID 简写
        actual_id = session_id.strip()
        if len(actual_id) < 32:
            sessions = db.list_sessions(limit=50)
            matches = [s for s in sessions if s["id"].startswith(actual_id)]
            if len(matches) == 0:
                return f"❌ 未找到匹配的会话: {actual_id}"
            elif len(matches) > 1:
                return f"⚠️ 找到多个匹配，请使用更长的 ID:\n" + "\n".join(
                    f"  `{m['id'][:16]}...` - {m.get('title', '?')}" for m in matches[:5]
                )
            actual_id = matches[0]["id"]

        count = agent.memory_manager.load_from_db(actual_id)
        session = db.get_session(actual_id)
        title = session.get("title", "?") if session else "?"

        return f"✅ 已载入会话: **{title}**\nID: `{actual_id}` | 消息数: {count}\n对话上下文已恢复，可继续对话。"

    except Exception as e:
        return f"❌ 载入失败: {str(e)}"


def export_current_session(export_format: str) -> str:
    """导出当前会话"""
    try:
        agent = get_agent()
        db = get_db()
        session_id = agent.session_id

        if not session_id:
            return "⚠️ 当前没有活跃会话"

        # 导出到临时目录
        export_dir = Path("data/exports")
        export_dir.mkdir(parents=True, exist_ok=True)

        session = db.get_session(session_id)
        safe_title = (session.get("title") or "export").replace(" ", "_")[:30] if session else "export"
        ext = "json" if export_format == "json" else "md"
        filename = f"{safe_title}_{session_id[:8]}.{ext}"
        output_path = str(export_dir / filename)

        db.export_session_to_file(session_id, output_path, format=export_format)

        return f"✅ 已导出到: `{output_path}`"

    except Exception as e:
        return f"❌ 导出失败: {str(e)}"


def search_history(keyword: str) -> Any:
    """搜索历史消息"""
    if not keyword.strip():
        return None, ""

    try:
        db = get_db()
        results = db.search_messages(keyword, limit=20)

        if not results:
            return None, f"未找到包含 '{keyword}' 的消息"

        rows = []
        for r in results:
            role = {"user": "👤", "assistant": "🤖", "system": "⚙️"}.get(r["role"], "?")
            title = r.get("session_title", "?")
            content = r["content"][:120] + ("..." if len(r.get("content", "")) > 120 else "")
            rows.append([role, title, content])

        import pandas as pd
        df = pd.DataFrame(rows, columns=["角色", "会话", "内容"])
        return df, f"找到 {len(results)} 条结果"

    except Exception as e:
        return None, f"❌ 搜索失败: {str(e)}"


# ============================================
# Tab 6: 系统状态
# ============================================

def get_system_status() -> str:
    """获取完整系统状态"""
    from config.settings import settings

    lines = ["## 🤖 AI Agent 系统状态\n"]

    # 配置信息
    lines.append("### ⚙️ 配置")
    lines.append(f"- 模型后端: `{settings.MODEL_BACKEND}`")
    lines.append(f"- 模型路径: `{settings.MODEL_PATH}`")
    lines.append(f"- Embedding: `{settings.EMBEDDING_MODEL}`")

    # 模型文件检测
    model_path = Path(settings.MODEL_PATH)
    if not model_path.is_absolute():
        model_path = settings.project_root / model_path
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        lines.append(f"- 模型状态: ✅ 已就绪 ({size_mb:.0f} MB)")
    else:
        lines.append(f"- 模型状态: ⚠️ 未找到 (请下载模型)")

    # 知识库
    lines.append("\n### 📚 知识库")
    try:
        retriever = get_retriever()
        s = retriever.vectorstore
        if s.is_empty:
            lines.append("- 状态: 空 (请导入文档)")
        else:
            lines.append(f"- 向量数: {s.count}")
            lines.append(f"- 切片大小: {retriever.chunk_size}")
            lines.append(f"- 相似度阈值: {retriever.threshold}")
    except Exception:
        lines.append("- 状态: ⚠️ 未初始化")

    # 对话数据库
    lines.append("\n### 💾 对话数据库")
    try:
        db = get_db()
        stats = db.get_stats()
        lines.append(f"- 会话总数: {stats['session_count']}")
        lines.append(f"- 消息总数: {stats['message_count']}")
        lines.append(f"- 预估 Token: {stats['estimated_tokens']:,}")
        lines.append(f"- 数据库大小: {stats['db_size_mb']} MB")
        lines.append(f"- 路径: `{stats['db_path']}`")
    except Exception:
        lines.append("- 状态: ⚠️ 未初始化")

    # OCR
    lines.append("\n### 🔍 OCR 引擎")
    try:
        from src.rag.ocr_engine import OCREngine
        engine = OCREngine()
        tesseract_ver = OCREngine.check_system_tesseract()
        lines.append(f"- 默认后端: {engine.backend}")
        lines.append(f"- 可用: {'✅' if engine.is_available else '❌'}")
        if tesseract_ver:
            lines.append(f"- Tesseract: ✅ v{tesseract_ver}")
        else:
            lines.append(f"- Tesseract: ❌ 未安装")
    except Exception:
        lines.append("- 状态: ⚠️")

    # Python 依赖核心检查
    lines.append("\n### 📦 核心依赖")
    deps = {
        "langchain": "LangChain",
        "faiss": "FAISS",
        "sentence_transformers": "Sentence-Transformers",
        "llama_cpp": "llama-cpp-python",
    }
    for mod, name in deps.items():
        try:
            __import__(mod.replace("-", "_"))
            lines.append(f"- {name}: ✅")
        except ImportError:
            lines.append(f"- {name}: ❌ 未安装")

    return "\n".join(lines)


# ============================================
# 构建 Gradio UI
# ============================================

def create_ui() -> gr.Blocks:
    """创建 Gradio Web UI"""

    with gr.Blocks(
        title="AI Agent 智能助手",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            font=["Microsoft YaHei", "PingFang SC", "Noto Sans SC", "sans-serif"],
        ),
        css=CUSTOM_CSS,
    ) as demo:

        # 标题栏
        gr.Markdown(
            """
            # 🤖 AI Agent 智能助手
            **基于 LangChain + FAISS + llama.cpp 的轻量化 AI 智能体**
            """,
            elem_id="header",
        )

        # ============ Tab 1: AI 对话 ============
        with gr.Tab("💬 AI 对话"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="对话",
                        type="messages",
                        height=550,
                        show_copy_button=True,
                        avatar_images=(None, None),
                        bubble_full_width=False,
                    )
                    with gr.Row():
                        msg_input = gr.Textbox(
                            placeholder="输入你的问题... (支持 Chain-of-Thought 推理 · 工具调用 · RAG 检索)",
                            label="",
                            scale=9,
                            show_label=False,
                        )
                        send_btn = gr.Button("发送", variant="primary", scale=1)

                    # 流式输出: 按回车或点击发送
                    clear = gr.ClearButton([msg_input, chatbot])

                with gr.Column(scale=1):
                    gr.Markdown("### 📋 会话信息")
                    session_display = gr.Markdown(get_session_info, every=3)
                    reset_btn = gr.Button("🔄 重置对话", variant="secondary", size="sm")
                    reset_status = gr.Markdown("")

                    gr.Markdown("### 💡 提示")
                    gr.Markdown("""
                    - 直接输入问题开始对话
                    - Agent 会自动拆解复杂任务
                    - 支持调用知识库检索
                    - 对话自动保存到 SQLite
                    - 在「会话管理」tab 查看历史
                    """)

            # 事件绑定
            send_btn.click(
                fn=chat_fn,
                inputs=[msg_input, chatbot],
                outputs=[chatbot],
            ).then(lambda: "", None, [msg_input])

            msg_input.submit(
                fn=chat_fn,
                inputs=[msg_input, chatbot],
                outputs=[chatbot],
            ).then(lambda: "", None, [msg_input])

            reset_btn.click(
                fn=reset_chat,
                inputs=[],
                outputs=[chatbot, reset_status],
            )

        # ============ Tab 2: RAG 知识库问答 ============
        with gr.Tab("📚 RAG 问答"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📚 知识库增强问答")
                    rag_query = gr.Textbox(
                        placeholder="输入问题，AI 将基于知识库内容回答...",
                        label="问题",
                        lines=3,
                    )
                    rag_top_k = gr.Slider(
                        minimum=1, maximum=10, value=4, step=1,
                        label="检索文档数量",
                    )
                    rag_btn = gr.Button("🔍 检索并回答", variant="primary")
                    rag_stats = gr.Markdown(get_rag_stats)

                with gr.Column(scale=1):
                    rag_answer = gr.Textbox(
                        label="AI 回答",
                        lines=8,
                        show_copy_button=True,
                    )
                    rag_refs = gr.Textbox(
                        label="📖 参考文档",
                        lines=6,
                        show_copy_button=True,
                    )
                    rag_timing = gr.Markdown("")

            rag_btn.click(
                fn=rag_chat_fn,
                inputs=[rag_query, rag_top_k],
                outputs=[rag_answer, rag_refs, rag_timing],
            )

        # ============ Tab 3: 文档管理 ============
        with gr.Tab("📁 文档管理"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 导入文档")
                    gr.Markdown("支持 PDF, TXT, MD, DOCX, PNG, JPG 等格式")
                    file_upload = gr.File(
                        label="选择文件",
                        file_count="multiple",
                        file_types=[".pdf", ".txt", ".md", ".docx", ".csv", ".json"],
                    )
                    ingest_btn = gr.Button("📥 导入到知识库", variant="primary")
                    ingest_result = gr.Markdown("")

                with gr.Column(scale=1):
                    gr.Markdown("### 🔍 知识库搜索")
                    search_query = gr.Textbox(
                        placeholder="输入关键词搜索知识库...",
                        label="搜索",
                    )
                    search_top_k = gr.Slider(
                        minimum=1, maximum=20, value=5, step=1,
                        label="返回结果数",
                    )
                    search_btn = gr.Button("🔍 搜索", variant="secondary")
                    search_count = gr.Markdown("")
                    search_result = gr.Dataframe(
                        label="搜索结果",
                        headers=["#", "来源", "相关度", "内容"],
                        wrap=True,
                    )

            ingest_btn.click(
                fn=ingest_documents,
                inputs=[file_upload],
                outputs=[ingest_result],
            )

            search_btn.click(
                fn=search_knowledge_base,
                inputs=[search_query, search_top_k],
                outputs=[search_result, search_count],
            )

        # ============ Tab 4: OCR 图片识别 ============
        with gr.Tab("🔍 OCR 识别"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🖼️ 图片 OCR 文字提取")
                    ocr_image_input = gr.Image(
                        label="上传图片",
                        type="filepath",
                        sources=["upload", "clipboard"],
                    )
                    with gr.Row():
                        ocr_backend = gr.Dropdown(
                            choices=["tesseract", "easyocr"],
                            value="tesseract",
                            label="OCR 引擎",
                        )
                        ocr_lang = gr.Textbox(
                            value="chi_sim,eng",
                            label="识别语言 (逗号分隔)",
                            placeholder="chi_sim,eng",
                        )
                    ocr_btn = gr.Button("🔍 开始识别", variant="primary")
                    ocr_engine_info = gr.Markdown("")

                with gr.Column(scale=1):
                    ocr_result = gr.Textbox(
                        label="识别结果",
                        lines=15,
                        show_copy_button=True,
                        max_lines=30,
                    )
                    gr.Markdown("### 🔧 引擎状态")
                    ocr_status = gr.Markdown(get_ocr_status)

            ocr_btn.click(
                fn=ocr_image,
                inputs=[ocr_image_input, ocr_backend, ocr_lang],
                outputs=[ocr_result, ocr_engine_info],
            )

        # ============ Tab 5: 会话管理 ============
        with gr.Tab("💾 会话管理"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### 📋 历史会话")
                    session_filter = gr.Textbox(
                        placeholder="搜索会话...",
                        label="筛选",
                    )
                    session_list = gr.Dataframe(
                        label="会话列表",
                        headers=["会话 ID", "标题", "消息数", "更新时间"],
                        wrap=True,
                        interactive=False,
                    )
                    session_count = gr.Markdown("")
                    refresh_sessions_btn = gr.Button("🔄 刷新列表", variant="secondary")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📂 载入会话")
                    load_input = gr.Textbox(
                        placeholder="输入会话 ID (支持前8位简写)...",
                        label="会话 ID",
                    )
                    load_btn = gr.Button("📂 载入", variant="primary")
                    load_result = gr.Markdown("")

                with gr.Column(scale=1):
                    gr.Markdown("### 📤 导出当前会话")
                    export_format = gr.Dropdown(
                        choices=["json", "markdown"],
                        value="markdown",
                        label="导出格式",
                    )
                    export_btn = gr.Button("📤 导出", variant="secondary")
                    export_result = gr.Markdown("")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🔎 搜索历史消息")
                    hist_search = gr.Textbox(
                        placeholder="输入关键词搜索所有历史消息...",
                        label="搜索",
                    )
                    hist_search_btn = gr.Button("🔍 搜索", variant="secondary")
                    hist_result_count = gr.Markdown("")
                    hist_result = gr.Dataframe(
                        label="搜索结果",
                        headers=["角色", "会话", "内容"],
                        wrap=True,
                    )

            # 事件绑定
            refresh_sessions_btn.click(
                fn=list_sessions,
                inputs=[session_filter],
                outputs=[session_list, session_count],
            )
            session_filter.submit(
                fn=list_sessions,
                inputs=[session_filter],
                outputs=[session_list, session_count],
            )
            load_btn.click(
                fn=load_session,
                inputs=[load_input],
                outputs=[load_result],
            )
            export_btn.click(
                fn=export_current_session,
                inputs=[export_format],
                outputs=[export_result],
            )
            hist_search_btn.click(
                fn=search_history,
                inputs=[hist_search],
                outputs=[hist_result, hist_result_count],
            )

        # ============ Tab 6: 系统状态 ============
        with gr.Tab("📊 系统状态"):
            with gr.Row():
                with gr.Column(scale=1):
                    system_status = gr.Markdown(get_system_status)
                    refresh_status_btn = gr.Button("🔄 刷新状态", variant="secondary")

            refresh_status_btn.click(
                fn=get_system_status,
                inputs=[],
                outputs=[system_status],
            )

        # 页脚
        gr.Markdown(
            """
            <div class="footer">
                AI Agent 智能助手 v1.3.0 · LangChain + FAISS + llama.cpp + Gradio<br>
                Built with ❤️ using Python
            </div>
            """,
        )

        # 页面加载时初始化会话列表
        demo.load(
            fn=lambda: list_sessions(""),
            inputs=[],
            outputs=[session_list, session_count],
        )

    return demo


# ============================================
# 启动入口
# ============================================

def launch_webui(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    **kwargs,
):
    """
    启动 Gradio Web UI

    Args:
        host: 监听地址 (默认 127.0.0.1)
        port: 监听端口 (默认 7860)
        share: 是否创建公网分享链接
        **kwargs: 传递给 gr.Blocks.launch() 的其他参数
    """
    demo = create_ui()

    print(f"""
+=========================================================+
|       AI Agent Web UI  v1.3.0                           |
|                                                         |
|  基于 Gradio + LangChain + FAISS + llama.cpp            |
|                                                         |
|  🌐 本地访问: http://{host}:{port}                      |
|  🛑 停止服务: Ctrl+C                                    |
+=========================================================+
""")

    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        show_error=True,
        **kwargs,
    )


if __name__ == "__main__":
    launch_webui()
