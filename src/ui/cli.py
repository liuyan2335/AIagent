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
+==================================================+
|       AI Agent 智能助手  v1.0.0                  |
|                                                  |
|  基于 LangChain + FAISS + GGUF 量化              |
|  支持 思维链推理 · 多轮记忆 · RAG 文档问答       |
|                                                  |
|  输入 /help 查看命令  输入 /quit 退出            |
+==================================================+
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
    - 多轮对话记忆
    - 工具调用（计算器、文档搜索等）
    - RAG 知识库问答

    命令:
    /help    - 查看帮助
    /stats   - 查看状态
    /reset   - 重置对话
    /history - 查看对话历史
    /rag <q> - RAG 增强问答
    /search  - 搜索知识库
    /quit    - 退出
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
            title="📚 参考文档",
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

    console.print(f"\n[green]✅ 导入完成! 共 {count} 个分片已存入向量库[/green]")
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
def version():
    """显示版本信息"""
    console.print("AI Agent 智能助手 v1.0.0")
    console.print("基于 LangChain + FAISS + llama.cpp")
    console.print("支持 Qwen2-7B / Llama3-8B GGUF 量化部署")


# ============================================
# 交互式命令处理
# ============================================

def handle_command(cmd: str, agent) -> Optional[str]:
    """处理交互式对话中的命令"""
    cmd = cmd.lower().strip()

    if cmd in ("/quit", "/exit", "/q"):
        return "EXIT"

    elif cmd in ("/help", "/h"):
        help_text = """
[bold]可用命令:[/bold]
  [cyan]/help[/]    - 显示帮助
  [cyan]/stats[/]   - 系统状态
  [cyan]/reset[/]   - 重置对话记忆
  [cyan]/history[/] - 查看对话历史
  [cyan]/search <关键词>[/] - 搜索知识库
  [cyan]/quit[/]    - 退出

[bold]示例:[/bold]
  直接输入问题即可进行对话
  复杂问题 Agent 会自动拆解
"""
        console.print(Panel(help_text, title="帮助"))
        return None

    elif cmd in ("/stats", "/s"):
        try:
            engine = get_engine()
            engine.print_stats()
        except Exception:
            console.print("[yellow]引擎未初始化[/yellow]")
        return None

    elif cmd in ("/reset", "/r"):
        agent.reset_memory()
        console.print("[green]✅ 对话记忆已重置[/green]")
        return None

    elif cmd in ("/history", "/hist"):
        history = agent.get_memory_summary()
        if history:
            console.print(Panel(history, title="对话历史摘要"))
        else:
            console.print("[dim]暂无对话历史[/dim]")
        return None

    elif cmd.startswith("/search"):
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
    else:
        console.print(f"[yellow]未知命令: {cmd}[/yellow] (输入 /help 查看帮助)")

    return None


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
