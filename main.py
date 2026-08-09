"""
AI Agent 智能助手 - 主入口模块
便捷启动接口，也作为包入口点。

启动方式:
    python main.py                    # 交互式对话 (CLI)
    python main.py web                # Web UI (Gradio)
    python main.py --help             # 查看帮助
    python main.py chat               # 对话模式
    python main.py ask "问题"         # 单次问答
    python main.py ingest ./docs/     # 导入文档
    python main.py search "关键词"    # 搜索知识库
"""

from src.ui.cli import main

if __name__ == "__main__":
    main()
