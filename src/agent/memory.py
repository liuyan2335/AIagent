"""
对话记忆管理模块

支持两种记忆模式:
1. Buffer Window Memory  - 滑动窗口，保留最近 K 轮对话
2. Summary Memory         - 摘要记忆，对长对话自动生成摘要

基于 LangChain Memory 组件封装，支持:
- 对话历史的持久化与检索
- Token 感知的上下文裁剪
- 会话摘要生成
"""

import logging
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
    """

    def __init__(
        self,
        memory_type: Optional[str] = None,
        k: Optional[int] = None,
        llm=None,
    ):
        """
        初始化记忆管理器

        Args:
            memory_type: "buffer_window" 或 "summary"
            k: 保留对话轮数（仅 buffer_window 模式）
            llm: 摘要模型（仅 summary 模式需要）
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
        logger.info(f"记忆管理器初始化 | 类型: {self.memory_type} | K: {self.k}")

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

    @property
    def conversation_memory(self):
        """返回 LangChain 兼容的记忆对象"""
        return self._memory

    def add_user_message(self, message: str):
        """手动添加用户消息"""
        self._memory.chat_memory.add_user_message(message)

    def add_ai_message(self, message: str):
        """手动添加 AI 消息"""
        self._memory.chat_memory.add_ai_message(message)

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
        """清空对话记忆"""
        self._memory.clear()
        logger.info("对话记忆已清空")

    def get_message_count(self) -> int:
        """获取当前消息数量"""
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


__all__ = ["MemoryManager"]
