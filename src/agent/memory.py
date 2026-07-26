"""
对话记忆管理模块

支持两种记忆模式:
1. Buffer Window Memory  - 滑动窗口，保留最近 K 轮对话
2. Summary Memory         - 摘要记忆，对长对话自动生成摘要

v1.1 新增:
- SQLite 对话持久化：每条消息自动同步写入 SQLite
- 会话载入/导出：可从数据库恢复历史对话到内存

基于 LangChain Memory 组件封装，支持:
- 对话历史的持久化与检索
- Token 感知的上下文裁剪
- 会话摘要生成
"""

import logging
import uuid
from typing import Dict, List, Optional

from langchain.memory import ConversationBufferWindowMemory, ConversationSummaryMemory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from config.settings import settings

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    对话记忆管理器

    根据配置自动选择记忆策略:
    - buffer_window: 保留最近 K 轮完整对话 (默认 K=10)
    - summary: 使用 LLM 自动压缩长对话为摘要

    新增 SQLite 持久化:
    - 每条消息自动同步保存到数据库
    - 支持从数据库恢复会话历史
    """

    def __init__(
        self,
        memory_type: Optional[str] = None,
        k: Optional[int] = None,
        llm=None,
        session_id: Optional[str] = None,
        enable_persistence: Optional[bool] = None,
    ):
        """
        初始化记忆管理器

        Args:
            memory_type: "buffer_window" 或 "summary"
            k: 保留对话轮数（仅 buffer_window 模式）
            llm: 摘要模型（仅 summary 模式需要）
            session_id: SQLite 会话 ID（None 则自动创建新会话）
            enable_persistence: 是否启用 SQLite 持久化（默认读取配置）
        """
        self.memory_type = memory_type or settings.MEMORY_TYPE
        self.k = k or settings.MEMORY_K
        self.llm = llm

        if self.memory_type == "summary" and self.llm is None:
            logger.warning(
                "Summary 模式需要 LLM，回退到 buffer_window 模式"
            )
            self.memory_type = "buffer_window"

        self._init_memory()

        # SQLite 持久化
        self._enable_persistence = (
            enable_persistence if enable_persistence is not None
            else settings.AUTO_SAVE_CHAT
        )
        self._db = None
        self._session_id: Optional[str] = session_id

        if self._enable_persistence:
            self._init_db_session()

        logger.info(
            f"记忆管理器初始化 | 类型: {self.memory_type} | K: {self.k} | "
            f"持久化: {self._enable_persistence} | 会话: {self._session_id or '新会话'}"
        )

    def _init_memory(self):
        """初始化底层记忆组件"""
        if self.memory_type == "summary":
            self._memory = ConversationSummaryMemory(
                llm=self.llm,
                return_messages=True,
                memory_key="chat_history",
            )
        else:
            self._memory = ConversationBufferWindowMemory(
                k=self.k,
                return_messages=True,
                memory_key="chat_history",
            )

    def _init_db_session(self):
        """初始化 SQLite 数据库连接和会话"""
        try:
            from src.storage.chat_history_db import ChatHistoryDB
            self._db = ChatHistoryDB()

            if not self._session_id:
                # 创建新会话
                self._session_id = self._db.create_session()
                logger.debug(f"创建新数据库会话: {self._session_id}")
        except Exception as e:
            logger.warning(f"SQLite 持久化初始化失败，对话将不保存: {e}")
            self._enable_persistence = False
            self._db = None

    @property
    def session_id(self) -> Optional[str]:
        """获取当前 SQLite 会话 ID"""
        return self._session_id

    @property
    def conversation_memory(self):
        """返回 LangChain 兼容的记忆对象"""
        return self._memory

    def add_user_message(self, message: str):
        """手动添加用户消息（同时保存到 SQLite）"""
        self._memory.chat_memory.add_user_message(message)
        if self._enable_persistence and self._db and self._session_id:
            try:
                self._db.add_message(self._session_id, "user", message)
            except Exception as e:
                logger.debug(f"保存用户消息到 SQLite 失败: {e}")

    def add_ai_message(self, message: str, tool_calls: Optional[List[Dict]] = None):
        """手动添加 AI 消息（同时保存到 SQLite 及工具调用记录）"""
        self._memory.chat_memory.add_ai_message(message)
        if self._enable_persistence and self._db and self._session_id:
            try:
                self._db.add_message(self._session_id, "assistant", message, tool_calls)
            except Exception as e:
                logger.debug(f"保存 AI 消息到 SQLite 失败: {e}")

    def add_exchange(self, user_msg: str, ai_msg: str, tool_calls: Optional[List[Dict]] = None):
        """
        记录一轮完整对话（用户 → AI）

        Args:
            user_msg: 用户消息
            ai_msg: AI 回复
            tool_calls: AI 使用的工具调用记录
        """
        self.add_user_message(user_msg)
        self.add_ai_message(ai_msg, tool_calls)

    def get_history(self) -> List[Dict[str, str]]:
        """
        获取格式化的对话历史

        Returns:
            [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        """
        messages = self._memory.chat_memory.messages
        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
            else:
                history.append({"role": str(msg.type), "content": msg.content})
        return history

    def load_from_db(self, session_id: str, k: Optional[int] = None):
        """
        从 SQLite 数据库载入会话历史到内存

        这对于恢复之前的对话非常有用：
        - 切换会话后恢复上下文
        - 重启后恢复上次对话

        Args:
            session_id: 数据库中的会话 ID
            k: 最近 多少条消息（None = 全部）

        Returns:
            载入的消息数量
        """
        if not self._db:
            raise RuntimeError("SQLite 持久化未启用，无法从数据库载入")

        session = self._db.get_session(session_id)
        if not session:
            raise ValueError(f"会话不存在: {session_id}")

        # 清空当前内存
        self._memory.clear()

        # 从数据库读取消息
        messages = self._db.get_recent_messages(session_id, k=k or self.k * 2)

        # 恢复消息到内存
        for m in messages:
            if m["role"] == "user":
                self._memory.chat_memory.add_user_message(m["content"])
            elif m["role"] == "assistant":
                self._memory.chat_memory.add_ai_message(m["content"])
            # system/tool 消息跳过，避免干扰 Agent

        self._session_id = session_id
        logger.info(f"从数据库载入会话 {session_id}: {len(messages)} 条消息")
        return len(messages)

    def export_to_db(self, title: Optional[str] = None) -> str:
        """
        将当前内存中的对话导出到 SQLite

        适用于：初始化时未启用持久化，但后续想保存的场景。

        Args:
            title: 会话标题

        Returns:
            新创建的会话 ID
        """
        if not self._db:
            raise RuntimeError("SQLite 持久化未启用")

        db_session_id = self._db.create_session(title=title)
        for msg in self.get_history():
            role = "user" if msg["role"] == "user" else "assistant"
            self._db.add_message(db_session_id, role, msg["content"])

        logger.info(f"内存对话已导出到数据库: {db_session_id}")
        return db_session_id

    def get_summary(self) -> str:
        """获取对话摘要"""
        if self.memory_type == "summary":
            return self._memory.buffer or "暂无摘要"
        else:
            history = self.get_history()
            if not history:
                return "暂无对话历史"
            summary_parts = []
            for h in history[-5:]:  # 最近5轮
                role = "👤" if h["role"] == "user" else "🤖"
                content = h["content"][:80] + ("..." if len(h["content"]) > 80 else "")
                summary_parts.append(f"{role} {content}")
            return "\n".join(summary_parts)

    def clear(self):
        """清空对话记忆（不影响数据库中的记录）"""
        self._memory.clear()
        logger.info("对话记忆已清空")

    def get_message_count(self) -> int:
        """获取当前内存中的消息数量"""
        return len(self._memory.chat_memory.messages)

    def get_token_estimate(self) -> int:
        """
        估算当前记忆占用的 Token 数
        粗略估计: 英文 1 token ≈ 4 字符, 中文 1 token ≈ 1.5 字符
        """
        total_chars = sum(
            len(msg.content) for msg in self._memory.chat_memory.messages
        )
        return total_chars // 2  # 中英混合粗略估计

    @property
    def db(self):
        """获取数据库实例（供外部使用）"""
        return self._db


__all__ = ["MemoryManager"]
