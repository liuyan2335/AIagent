"""
AI Agent 智能助手 - 命令行交互界面

基于 Rich/Typer 构建精美的终端交互体验。
支持三种模式:
1. 交互式对话 (默认)
2. RAG 知识库问答
3. 文档管理

用法:
    python -m src.ui.cli                    # 交互式对话
    python -m src.ui.cli ask "什么是AI?"     # 单次问答
    python -m src.ui.cli ingest ./docs/     # 导入文档
    python -m src.ui.cli search "关键词"     # 搜索知识库
    python -m src.ui.cli ocr ./images/      # 图片OCR文字提取
    python -m src.ui.cli stats             # 查看状态
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# 配置日志级别
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# 创建 Typer 应用
app = typer.Typer(
    name="ai-agent",
    help="AI Agent 智能助手 - 基于 LangChain 的轻量化智能体",
    add_completion=False,
)

console = Console()

# 全局延迟初始化
_engine = None
_agent = None


def get_engine():
    """获取推理引擎（懒加载）"""
    global _engine
    if _engine is None:
        from src.model.inference import InferenceEngine
        _engine = InferenceEngine()
    return _engine


def get_agent():
    """获取 AI Agent（懒加载）"""
    global _agent
    if _agent is None:
        from src.agent.agent import AIAgent
        engine = get_engine()
        _agent = AIAgent(llm=engine.llm)
    return _agent


def print_banner():
    """打印欢迎横幅"""
    banner = """
+=========================================================+
|       AI Agent 智能助手  v1.2.0                         |
|                                                         |
|  基于 LangChain + FAISS + GGUF 量化 + SQLite 持久化     |
|  支持 思维链推理 · 多轮记忆 · RAG 文档问答 · 对话存储   |
|  新增 图片OCR · 多模态文档 · 扫描版PDF            |
|                                                         |
|  输入 /help 查看命令  输入 /quit 退出                   |
+=========================================================+
"""
    console.print(banner, style="bold cyan")


# ============================================
# 命令行接口
# ============================================

@app.command()
def chat():
    """
    交互式多轮对话模式

    支持的功能:
    - 思维链推理与任务拆解
    - 多轮对话记忆（SQLite 持久化）
    - 工具调用（计算器、文档搜索、图片OCR等）
    - RAG 知识库问答
    - 图片 OCR 文字提取
    - 对话历史管理与导出

    命令:
    /help       - 查看帮助
    /stats      - 查看状态
    /reset      - 重置对话
    /history    - 查看对话历史
    /sessions   - 历史会话列表
    /new        - 创建新会话
    /load <id>  - 载入历史会话
    /export     - 导出当前会话
    /searchhist - 搜索历史消息
    /dbstats    - 数据库统计
    /rag <q>    - RAG 增强问答
    /search     - 搜索知识库
    /ocr <path> - 图片 OCR 文字提取
    /ocrstatus  - OCR 引擎状态
    /quit       - 退出
    """
    print_banner()

    try:
        agent = get_agent()
    except Exception as e:
        console.print(f"[red]初始化失败: {e}[/red]")
        console.print("[yellow]提示: 请检查 .env 配置和模型文件[/yellow]")
        raise typer.Exit(1)

    console.print("[dim]AI Agent 已就绪，开始对话吧！[/dim]\n")

    while True:
        try:
            # 获取用户输入
            user_input = console.input("[bold green]你: [/bold green]").strip()

            if not user_input:
                continue

            # 处理命令
            if user_input.startswith("/"):
                result = handle_command(user_input, agent)
                if result == "EXIT":
                    break
                continue

            # 执行 Agent 对话
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
            ) as progress:
                progress.add_task("[cyan]思考中...", total=None)
                result = agent.chat(user_input)

            # 显示回答
            console.print(f"\n[bold blue]AI: [/bold blue]", end="")
            # 尝试 Markdown 渲染
            answer = result.get("answer", "（无回答）")
            try:
                md = Markdown(answer)
                console.print(md)
            except Exception:
                console.print(answer)

            # 显示推理步骤（如果有工具调用）
            if result.get("tool_calls"):
                console.print(
                    f"\n[dim]>> 调用了 {len(result['tool_calls'])} 个工具[/dim]"
                )

            console.print()  # 空行

        except KeyboardInterrupt:
            console.print("\n[yellow]按 Ctrl+C 退出，或输入 /quit[/yellow]")
        except EOFError:
            break

    console.print("\n[cyan]Bye![/cyan]")


@app.command()
def ask(question: str):
    """
    单次问答模式

    Usage: ai-agent ask "什么是机器学习?"
    """
    try:
        agent = get_agent()
    except Exception as e:
        console.print(f"[red]初始化失败: {e}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]问题: [/green]{question}\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]思考中...", total=None)
        result = agent.chat(question)

    console.print(f"[bold blue]回答: [/bold blue]")
    console.print(result.get("answer", "无回答"))


@app.command()
def rag(question: str):
    """
    RAG 知识库增强问答

    基于本地知识库检索相关文档后回答。
    Usage: ai-agent rag "这篇文档的主要内容是什么?"
    """
    try:
        engine = get_engine()
    except Exception as e:
        console.print(f"[red]初始化失败: {e}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]RAG 问答: [/green]{question}\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]检索知识库并推理...", total=None)
        result = engine.rag_generate(question)

    # 显示检索到的参考文档
    if result.rag_context:
        console.print(Panel(
            result.rag_context[:1000],
            title="[Ref] 参考文档",
            border_style="dim",
        ))

    console.print(f"\n[bold blue]回答: [/bold blue]")
    console.print(result.response)
    console.print(f"\n[dim]⏱ 推理耗时: {result.inference_time_ms:.0f}ms[/dim]")


@app.command()
def ingest(
    path: str = typer.Argument(..., help="文档路径或目录"),
    chunk_size: Optional[int] = typer.Option(None, "--chunk-size", "-c", help="切片大小"),
    chunk_overlap: Optional[int] = typer.Option(None, "--overlap", "-o", help="切片重叠"),
):
    """
    导入文档到知识库

    支持 PDF, TXT, MD, DOCX 格式。
    Usage: ai-agent ingest ./docs/ --chunk-size 500
    """
    from src.rag.retriever import RAGRetriever

    path_obj = Path(path)
    if not path_obj.exists():
        console.print(f"[red]路径不存在: {path}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]导入文档: {path}[/cyan]")

    retriever = RAGRetriever(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]加载文档、切片、向量化...", total=None)
        count = retriever.ingest(str(path_obj))

    console.print(f"\n[green][OK] 导入完成! 共 {count} 个分片已存入向量库[/green]")
    retriever.print_stats()


@app.command()
def search(
    query: str = typer.Argument(..., help="搜索查询"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="返回结果数"),
):
    """
    知识库语义搜索

    Usage: ai-agent search "AI Agent 架构"
    """
    from src.rag.retriever import RAGRetriever

    retriever = RAGRetriever()

    if retriever.vectorstore.is_empty:
        console.print("[yellow]知识库为空，请先导入文档: ai-agent ingest <路径>[/yellow]")
        return

    console.print(f"[green]搜索: [/green]{query}\n")

    results = retriever.search(query, top_k=top_k)

    if not results:
        console.print("[yellow]未找到相关结果[/yellow]")
        return

    # 表格展示
    table = Table(title=f"搜索结果 ({len(results)} 条)", show_lines=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("来源", style="cyan", width=25)
    table.add_column("内容", style="white")
    table.add_column("相关度", style="green", width=8)

    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "?")
        score = doc.metadata.get("score", 0)
        content = doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
        table.add_row(str(i), source, content, f"{score:.2%}")

    console.print(table)


@app.command()
def ocr(
    path: str = typer.Argument(..., help="图片文件路径或目录"),
    backend: Optional[str] = typer.Option(None, "--backend", "-b", help="OCR 后端: tesseract / easyocr"),
    languages: Optional[str] = typer.Option(None, "--lang", "-l", help="识别语言，逗号分隔，如 chi_sim,eng"),
    no_preprocess: bool = typer.Option(False, "--no-preprocess", help="禁用图片预处理"),
):
    """
    图片 OCR 文字提取

    使用 OCR 技术从图片中提取文字，支持:
    - 常见格式: PNG, JPG, BMP, TIFF, WEBP
    - 多语言混合识别
    - 自动图片预处理

    Usage:
        ai-agent ocr data/images/report.png
        ai-agent ocr data/images/ --lang chi_sim,eng
        ai-agent ocr scan.jpg --backend easyocr
    """
    from pathlib import Path
    from src.rag.ocr_engine import OCREngine

    path_obj = Path(path)

    if not path_obj.exists():
        console.print(f"[red]路径不存在: {path}[/red]")
        raise typer.Exit(1)

    # 解析语言
    lang_list = None
    if languages:
        lang_list = [l.strip() for l in languages.split(",")]

    # 初始化 OCR 引擎
    try:
        ocr_engine = OCREngine(
            backend=backend,
            languages=lang_list,
            preprocess=not no_preprocess,
        )
    except Exception as e:
        console.print(f"[red]OCR 引擎初始化失败: {e}[/red]")
        console.print("[yellow]提示: 请安装 OCR 依赖[/yellow]")
        console.print("[dim]  pip install pytesseract Pillow easyocr[/dim]")
        console.print("[dim]  并安装 Tesseract 系统程序[/dim]")
        console.print("[dim]  Windows: https://github.com/UB-Mannheim/tesseract/wiki[/dim]")
        console.print("[dim]  Ubuntu:  sudo apt install tesseract-ocr tesseract-ocr-chi-sim[/dim]")
        raise typer.Exit(1)

    if not ocr_engine.is_available:
        console.print("[red]没有可用的 OCR 后端！[/red]")
        console.print("[yellow]请安装: Tesseract 或 EasyOCR[/yellow]")
        raise typer.Exit(1)

    # 显示 OCR 引擎状态
    ocr_engine.print_status()

    # 处理文件或目录
    if path_obj.is_file():
        files = [path_obj]
    elif path_obj.is_dir():
        files = []
        for ext in OCREngine.SUPPORTED_IMAGE_FORMATS:
            files.extend(path_obj.glob(f"*{ext}"))
            files.extend(path_obj.glob(f"*{ext.upper()}"))
        files = sorted(set(files))
    else:
        console.print(f"[red]路径类型不支持: {path}[/red]")
        raise typer.Exit(1)

    if not files:
        console.print(f"[yellow]未找到图片文件[/yellow]")
        return

    console.print(f"[cyan]找到 {len(files)} 个图片文件[/cyan]\n")

    for f in files:
        console.print(f"[bold][IMG] {f.name}[/bold]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            progress.add_task("[cyan]OCR 识别中...", total=None)
            try:
                text = ocr_engine.extract_text(str(f))
            except Exception as e:
                console.print(f"[red]  识别失败: {e}[/red]")
                continue

        if text.strip():
            console.print(Panel(
                text[:3000] + (f"\n\n... (共 {len(text)} 字符)" if len(text) > 3000 else ""),
                title=f"识别结果 ({len(text)} 字符)",
                border_style="green",
            ))
        else:
            console.print("[dim]  未识别到文字内容[/dim]")
        console.print()


@app.command()
def ocrstatus():
    """查看 OCR 引擎状态和系统支持情况"""
    from src.rag.ocr_engine import OCREngine

    console.print("\n[bold]OCR 引擎检测[/bold]\n")

    # 检查 Python 依赖
    deps = {}
    try: import pytesseract; deps["pytesseract"] = True
    except: deps["pytesseract"] = False
    try: import easyocr; deps["easyocr"] = True
    except: deps["easyocr"] = False
    try: import PIL; deps["Pillow"] = True
    except: deps["Pillow"] = False
    try: import fitz; deps["PyMuPDF (fitz)"] = True
    except: deps["PyMuPDF (fitz)"] = False

    console.print("  [bold]Python 依赖:[/bold]")
    for name, ok in deps.items():
        status = "[green][OK] 已安装[/green]" if ok else "[red][X] 未安装[/red]"
        console.print(f"    {name}: {status}")

    # 检查系统 Tesseract
    tesseract_ver = OCREngine.check_system_tesseract()
    if tesseract_ver:
        console.print(f"\n  [bold]系统 Tesseract:[/bold] [green][OK] v{tesseract_ver}[/green]")
    else:
        console.print(f"\n  [bold]系统 Tesseract:[/bold] [yellow][X] 未检测到[/yellow]")
        console.print("    安装: https://github.com/tesseract-ocr/tesseract")

    # 完整的 OCR 引擎检测
    try:
        engine = OCREngine()
        status = engine.status
        console.print(f"\n  [bold]默认后端:[/bold] {status['backend']}")
        console.print(f"  [bold]整体可用:[/bold] {'[green][OK] 可用[/green]' if engine.is_available else '[red][X] 不可用[/red]'}")
    except Exception as e:
        console.print(f"\n  [red]引擎检测失败: {e}[/red]")

    console.print()


@app.command()
def stats():
    """查看系统状态（不加载模型，可离线使用）"""
    console.print("\n" + "=" * 50)
    console.print("  系统状态")
    console.print("=" * 50)

    # 配置信息
    from config.settings import settings
    console.print(f"  模型后端:     {settings.MODEL_BACKEND}")
    console.print(f"  模型路径:     {settings.MODEL_PATH}")
    console.print(f"  向量库路径:   {settings.VECTORSTORE_PATH}")
    console.print(f"  Embedding:    {settings.EMBEDDING_MODEL}")

    # 检查模型文件是否存在
    from pathlib import Path
    model_path = Path(settings.MODEL_PATH)
    if not model_path.is_absolute():
        model_path = settings.project_root / model_path
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        console.print(f"  模型状态:     [green]已就绪[/green] ({size_mb:.0f} MB)")
    else:
        console.print(f"  模型状态:     [yellow]未下载[/yellow]")

    # 检查向量库是否存在
    vs_path = Path(settings.VECTORSTORE_PATH)
    if not vs_path.is_absolute():
        vs_path = settings.project_root / vs_path
    index_file = vs_path / "index.faiss"
    if index_file.exists():
        try:
            import faiss
            index = faiss.read_index(str(index_file))
            console.print(f"  知识库状态:   [green]已就绪[/green] ({index.ntotal} 个向量)")
        except Exception:
            console.print(f"  知识库状态:   [yellow]存在但无法读取[/yellow]")
    else:
        console.print(f"  知识库状态:   [dim]空（导入文档: ai-agent ingest <路径>）[/dim]")

    # 检查依赖
    deps = []
    try: import langchain; deps.append(("langchain", True))
    except: deps.append(("langchain", False))
    try: import llama_cpp; deps.append(("llama-cpp-python", True))
    except: deps.append(("llama-cpp-python", False))
    try: import faiss; deps.append(("faiss", True))
    except: deps.append(("faiss", False))
    try: import sentence_transformers; deps.append(("sentence-transformers", True))
    except: deps.append(("sentence-transformers", False))

    console.print(f"\n  依赖状态:")
    for name, ok in deps:
        status = "[green]OK[/green]" if ok else "[red]缺失[/red]"
        console.print(f"    {name}: {status}")

    # 列出可用模型
    from src.model.loader import ModelLoader
    models = ModelLoader.list_available_models()
    if models:
        console.print(f"\n  可用 GGUF 模型:")
        for m in models:
            console.print(f"    {m['name']} ({m['size_mb']} MB)")
    else:
        console.print(f"\n  [dim]提示: 将 .gguf 模型文件放入 data/models/ 目录[/dim]")

    console.print("=" * 50 + "\n")


@app.command()
def web(
    port: int = typer.Option(7860, "--port", "-p", help="Web 服务端口"),
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址"),
    share: bool = typer.Option(False, "--share", help="创建 Gradio 公网分享链接"),
):
    """
    启动 Gradio Web UI

    提供图形化的 Web 交互界面，功能包括:
    - AI 多轮对话 (思维链推理)
    - RAG 知识库问答
    - 文档管理 (导入/搜索)
    - 图片 OCR 文字提取
    - 会话历史管理
    - 系统状态监控

    Usage:
        ai-agent web                    # 默认 http://127.0.0.1:7860
        ai-agent web --port 8080        # 指定端口
        ai-agent web --share            # 创建公网分享链接
        ai-agent web --host 0.0.0.0     # 允许外部访问
    """
    try:
        from src.ui.webui import launch_webui
        launch_webui(host=host, port=port, share=share)
    except ImportError as e:
        console.print(f"[red]无法导入 Gradio Web UI 模块: {e}[/red]")
        console.print("[yellow]请安装依赖: pip install gradio pandas[/yellow]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]启动 Web UI 失败: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def version():
    """显示版本信息"""
    console.print("AI Agent 智能助手 v1.3.0")
    console.print("基于 LangChain + FAISS + llama.cpp + SQLite + Gradio")
    console.print("支持 Qwen2-7B / Llama3-8B GGUF 量化部署")
    console.print("新增: Web UI (Gradio) · 多模态文档 OCR · 图片文字识别 · 对话持久化")


# ============================================
# 交互式命令处理
# ============================================

def handle_command(cmd: str, agent) -> Optional[str]:
    """处理交互式对话中的命令"""
    cmd_lower = cmd.lower().strip()

    if cmd_lower in ("/quit", "/exit", "/q"):
        return "EXIT"

    elif cmd_lower in ("/help", "/h"):
        help_text = """
[bold]对话命令:[/bold]
  [cyan]/help[/]       - 显示帮助
  [cyan]/reset[/]      - 重置当前会话记忆
  [cyan]/history[/]    - 查看当前对话历史
  [cyan]/quit[/]       - 退出

[bold]会话管理 (SQLite):[/bold]
  [cyan]/sessions[/]   - 列出所有历史会话
  [cyan]/new[/]        - 创建新会话
  [cyan]/load <id>[/]  - 载入指定会话
  [cyan]/export [json|md][/] - 导出当前会话
  [cyan]/searchhist <词>[/]  - 搜索历史消息
  [cyan]/dbstats[/]    - 数据库统计信息

[bold]知识库:[/bold]
  [cyan]/search <关键词>[/]     - FAISS 知识库搜索
  [cyan]/rag <问题>[/]          - RAG 增强问答

[bold]多模态文档 OCR (v1.2.0):[/bold]
  [cyan]/ocr <路径>[/]          - 图片 OCR 文字提取
  [cyan]/ocrstatus[/]           - OCR 引擎状态检测

[bold]示例:[/bold]
  直接输入问题即可进行对话
  /load abc123-def   载入历史会话继续对话
  /export md         导出当前对话为 Markdown
  /ocr data/images/report.png   识别图片中的文字
"""
        console.print(Panel(help_text, title="帮助"))
        return None

    elif cmd_lower in ("/stats", "/s"):
        try:
            engine = get_engine()
            engine.print_stats()
        except Exception:
            console.print("[yellow]引擎未初始化[/yellow]")
        return None

    elif cmd_lower in ("/reset", "/r"):
        agent.reset_memory()
        console.print("[green][OK] 对话记忆已重置（数据库记录保留）[/green]")
        return None

    elif cmd_lower in ("/history", "/hist"):
        history = agent.get_memory_summary()
        if history:
            console.print(Panel(history, title="对话历史摘要"))
        else:
            console.print("[dim]暂无对话历史[/dim]")
        # 显示会话 ID
        if agent.session_id:
            console.print(f"[dim]当前会话 ID: {agent.session_id}[/dim]")
        return None

    # ============ 会话管理命令 ============

    elif cmd_lower in ("/sessions", "/sess", "/ls"):
        return _cmd_list_sessions(agent)

    elif cmd_lower in ("/new", "/n"):
        return _cmd_new_session(agent)

    elif cmd_lower.startswith("/load") or cmd_lower.startswith("/l "):
        session_id = cmd.replace("/load", "").replace("/l", "").strip()
        return _cmd_load_session(agent, session_id)

    elif cmd_lower.startswith("/export"):
        fmt = cmd_lower.replace("/export", "").strip() or "json"
        return _cmd_export_session(agent, fmt)

    elif cmd_lower.startswith("/searchhist"):
        keyword = cmd.replace("/searchhist", "").strip()
        return _cmd_search_history(agent, keyword)

    elif cmd_lower in ("/dbstats", "/db"):
        return _cmd_db_stats(agent)

    # ============ 知识库搜索 ============

    elif cmd_lower.startswith("/search"):
        query = cmd.replace("/search", "").strip()
        if query:
            try:
                from src.rag.retriever import RAGRetriever
                retriever = RAGRetriever()
                docs = retriever.search(query)
                if docs:
                    for i, doc in enumerate(docs, 1):
                        score = doc.metadata.get("score", 0)
                        console.print(
                            f"[cyan]{i}.[/cyan] [dim]({score:.0%})[/dim] "
                            f"{doc.page_content[:200]}..."
                        )
                else:
                    console.print("[yellow]未找到结果[/yellow]")
            except Exception as e:
                console.print(f"[red]搜索失败: {e}[/red]")

    # ============ 图片 OCR ============

    elif cmd_lower in ("/ocrstatus", "/ocrok"):
        try:
            from src.rag.ocr_engine import OCREngine
            # 检查系统 Tesseract
            tesseract_ver = OCREngine.check_system_tesseract()
            if tesseract_ver:
                console.print(f"  [green][OK] Tesseract OCR v{tesseract_ver} 可用[/green]")
            else:
                console.print("  [yellow][X] Tesseract 未检测到[/yellow]")

            # 完整状态
            engine = OCREngine()
            engine.print_status()
        except Exception as e:
            console.print(f"[red]OCR 状态检测失败: {e}[/red]")

    elif cmd_lower.startswith("/ocr"):
        image_path = cmd.replace("/ocr", "").strip()
        if image_path:
            try:
                from src.rag.ocr_engine import OCREngine
                from pathlib import Path

                p = Path(image_path)
                if not p.exists():
                    alt = Path("data/documents") / image_path
                    if alt.exists():
                        image_path = str(alt)

                engine = OCREngine()
                if not engine.is_available:
                    console.print("[red]没有可用的 OCR 后端[/red]")
                    console.print("[dim]请安装 Tesseract 或 EasyOCR[/dim]")
                else:
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        transient=True,
                    ) as progress:
                        progress.add_task("[cyan]OCR 识别中...", total=None)
                        text = engine.extract_text(image_path)

                    if text.strip():
                        console.print(Panel(
                            text[:3000] + (f"\n\n... (共 {len(text)} 字符)" if len(text) > 3000 else ""),
                            title=f"[IMG] {Path(image_path).name}",
                            border_style="green",
                        ))
                    else:
                        console.print("[dim]未识别到文字内容[/dim]")
            except Exception as e:
                console.print(f"[red]OCR 识别失败: {e}[/red]")
        else:
            console.print("[yellow]请指定图片路径: /ocr <图片路径>[/yellow]")
    else:
        console.print(f"[yellow]未知命令: {cmd}[/yellow] (输入 /help 查看帮助)")

    return None


# ============================================
# 会话管理命令实现
# ============================================

def _cmd_list_sessions(agent) -> None:
    """列出所有历史会话"""
    db = agent.get_db()
    if not db:
        console.print("[yellow]数据库未启用，请检查配置 AUTO_SAVE_CHAT=true[/yellow]")
        return

    sessions = db.list_sessions(limit=30)
    if not sessions:
        console.print("[dim]暂无历史会话[/dim]")
        return

    table = Table(title="[List] 历史会话列表", show_lines=False)
    table.add_column("ID (简写)", style="dim", width=12)
    table.add_column("标题", style="cyan", max_width=40)
    table.add_column("消息数", justify="right", width=7)
    table.add_column("更新时间", style="dim", width=20)

    current_id = agent.session_id

    for s in sessions:
        short_id = s["id"][:8] + "..."
        marker = " [green]◀ 当前[/green]" if s["id"] == current_id else ""
        title = (s.get("title") or "新对话")[:40] + marker
        table.add_row(
            short_id,
            title,
            str(s.get("message_count", 0)),
            s.get("updated_at", "")[:19].replace("T", " "),
        )

    console.print(table)
    console.print("[dim]使用 /load <id> 载入会话 (ID 可简写为前8位)[/dim]")


def _cmd_new_session(agent) -> None:
    """创建新会话"""
    agent.reset_memory()
    # 创建新的 SQLite 会话
    db = agent.get_db()
    if db:
        new_id = db.create_session()
        agent.memory_manager._session_id = new_id
        console.print(f"[green][OK] 新会话已创建: {new_id}[/green]")
    else:
        console.print("[yellow]数据库未启用，仅清空了内存中的对话[/yellow]")


def _cmd_load_session(agent, session_id: str) -> None:
    """从数据库载入历史会话"""
    if not session_id:
        console.print("[red]请指定会话 ID: /load <id>[/red]")
        console.print("[dim]提示: 使用 /sessions 查看可用会话，ID 可简写[/dim]")
        return

    db = agent.get_db()
    if not db:
        console.print("[yellow]数据库未启用[/yellow]")
        return

    # 支持 ID 简写（前8位匹配）
    actual_id = session_id
    if len(session_id) < 32:
        sessions = db.list_sessions(limit=50)
        matches = [s for s in sessions if s["id"].startswith(session_id)]
        if len(matches) == 0:
            console.print(f"[red]未找到匹配的会话: {session_id}[/red]")
            return
        elif len(matches) > 1:
            console.print(f"[yellow]找到多个匹配会话，请使用更长的 ID 前缀:[/yellow]")
            for m in matches:
                console.print(f"  [dim]{m['id']}[/dim] - {m.get('title', '?')}")
            return
        actual_id = matches[0]["id"]

    try:
        # 从数据库载入历史
        count = agent.memory_manager.load_from_db(actual_id)
        session = db.get_session(actual_id)
        title = session.get("title", "?") if session else "?"

        console.print(
            f"[green][OK] 已载入会话: [bold]{title}[/bold][/green]"
        )
        console.print(f"[dim]ID: {actual_id} | 消息数: {count}[/dim]")
        console.print("[dim]对话上下文已恢复，可直接继续对话[/dim]")
    except Exception as e:
        console.print(f"[red]载入失败: {e}[/red]")


def _cmd_export_session(agent, fmt: str) -> None:
    """导出当前会话到文件"""
    db = agent.get_db()
    session_id = agent.session_id

    if not db or not session_id:
        console.print("[yellow]没有可导出的会话[/yellow]")
        return

    if fmt not in ("json", "md", "markdown"):
        console.print("[yellow]导出格式应为 json 或 md[/yellow]")
        return

    ext = "json" if fmt == "json" else "md"
    fmt_name = "json" if fmt == "json" else "markdown"

    # 导出到 data/exports/ 目录
    export_dir = Path("data/exports")
    export_dir.mkdir(parents=True, exist_ok=True)

    session = db.get_session(session_id)
    safe_title = (session.get("title") or "export").replace(" ", "_")[:30] if session else "export"
    filename = f"{safe_title}_{session_id[:8]}.{ext}"
    output_path = export_dir / filename

    try:
        db.export_session_to_file(session_id, str(output_path), format=fmt_name)
        console.print(f"[green][OK] 会话已导出到: {output_path}[/green]")
    except Exception as e:
        console.print(f"[red]导出失败: {e}[/red]")


def _cmd_search_history(agent, keyword: str) -> None:
    """搜索历史消息"""
    if not keyword:
        console.print("[red]请输入搜索关键词: /searchhist <关键词>[/red]")
        return

    db = agent.get_db()
    if not db:
        console.print("[yellow]数据库未启用[/yellow]")
        return

    results = db.search_messages(keyword, limit=15)
    if not results:
        console.print(f"[yellow]未找到包含 '{keyword}' 的消息[/yellow]")
        return

    console.print(f"\n[bold][Search] '{keyword}' 结果 ({len(results)} 条):[/bold]\n")

    for i, r in enumerate(results, 1):
        role_icon = {"user": "[U]", "assistant": "[AI]"}.get(r["role"], "[?]")
        session_title = r.get("session_title", "?")
        time_str = r["created_at"][:19].replace("T", " ") if r.get("created_at") else "?"
        content = r["content"][:150] + ("..." if len(r.get("content", "")) > 150 else "")
        # 高亮关键词
        content = content.replace(keyword, f"[bold yellow]{keyword}[/bold yellow]")

        console.print(
            f"[cyan]{i}.[/cyan] {role_icon} [dim]{time_str}[/dim] "
            f"[[{session_title}]]"
        )
        console.print(f"    {content}\n")


def _cmd_db_stats(agent) -> None:
    """显示数据库统计信息"""
    db = agent.get_db()
    if not db:
        console.print("[yellow]数据库未启用[/yellow]")
        return

    stats = db.get_stats()

    console.print("\n[bold][Stats] SQLite 数据库统计[/bold]")
    console.print(f"  会话总数:   {stats['session_count']}")
    console.print(f"  消息总数:   {stats['message_count']}")
    console.print(f"  预估 Token: {stats['estimated_tokens']:,}")
    console.print(f"  数据库大小: {stats['db_size_mb']} MB")
    console.print(f"  存储路径:   {stats['db_path']}")

    # 最活跃会话
    sessions = db.list_sessions(limit=5)
    if sessions:
        console.print("\n  [bold]最近会话:[/bold]")
        for s in sessions[:5]:
            short_id = s["id"][:8] + "..."
            title = (s.get("title") or "新对话")[:35]
            msg_count = s.get("message_count", 0)
            updated = s.get("updated_at", "")[:19].replace("T", " ")
            console.print(f"    [dim]{short_id}[/] {title} [dim]({msg_count}条, {updated})[/dim]")

    console.print()


# ============================================
# 主入口
# ============================================

def main():
    """主入口函数"""
    if len(sys.argv) == 1:
        # 无参数 → 默认进入交互式对话模式
        try:
            chat()
        except typer.Exit:
            pass
    else:
        app()


if __name__ == "__main__":
    main()
