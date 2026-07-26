"""
存储模块 - 对话记录持久化

提供基于 SQLite 的对话历史存储，支持:
- 多会话管理
- 消息自动保存
- 会话导入/导出
- 历史搜索
"""

from src.storage.chat_history_db import ChatHistoryDB

__all__ = ["ChatHistoryDB"]
