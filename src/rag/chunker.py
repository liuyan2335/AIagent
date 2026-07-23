"""
文本切片模块

提供智能文本分片策略，支持:
- 固定大小切片 (RecursiveCharacterTextSplitter)
- 语义分片 (按段落、标题)
- 重叠控制 (防止信息在边界丢失)
- Token 感知分片
"""

import logging
from typing import List, Optional

from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    TokenTextSplitter,
)
from langchain_core.documents import Document

from config.settings import settings

logger = logging.getLogger(__name__)


class TextChunker:
    """
    智能文本切片器

    根据文档类型自动选择最佳切片策略:
    - Markdown: 按标题层级分片
    - 通用文本: 递归字符分割 + 重叠控制

    使用示例:
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.split(documents)
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ):
        """
        初始化切片器

        Args:
            chunk_size: 切片最大字符数
            chunk_overlap: 切片间重叠字符数
            separators: 自定义分隔符优先级
        """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.separators = separators or [
            "\n\n",     # 段落
            "\n",       # 换行
            "。",       # 中文句号
            ". ",       # 英文句号
            "！", "？", # 中文标点
            "! ", "? ", # 英文标点
            "；", ";",  # 分号
            "，", ", ", # 逗号
            " ",        # 空格
            "",         # 字符级别
        ]

        # 递归字符分割器（适用于绝大多数场景）
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
        )

        # Token 分割器（延迟初始化，按需加载）
        self._token_splitter = None

        logger.info(
            f"文本切片器初始化 | chunk_size={self.chunk_size} | "
            f"chunk_overlap={self.chunk_overlap}"
        )

    def split(self, documents: List[Document]) -> List[Document]:
        """
        对文档列表进行分片

        Args:
            documents: 待分片的 Document 列表

        Returns:
            分片后的 Document 列表
        """
        if not documents:
            return []

        all_chunks = []
        for doc in documents:
            # 根据文档格式选择切片策略
            if doc.metadata.get("format") == "md":
                chunks = self._split_markdown(doc)
            else:
                chunks = self._splitter.split_documents([doc])

            # 保留原始元数据并添加分片序号
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    **doc.metadata,
                    "chunk_index": i,
                    "chunk_count": len(chunks),
                })

            all_chunks.extend(chunks)
            logger.debug(
                f"文档 {doc.metadata.get('source', '?')}: "
                f"{len(chunks)} 个分片 (原长 {len(doc.page_content)})"
            )

        logger.info(
            f"切片完成: {len(documents)} 个文档 → {len(all_chunks)} 个分片 | "
            f"平均分片大小: {sum(len(c.page_content) for c in all_chunks) // max(len(all_chunks), 1)} 字符"
        )

        return all_chunks

    def _split_markdown(self, doc: Document) -> List[Document]:
        """Markdown 文档按标题层级分片"""
        try:
            headers_to_split_on = [
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ]
            md_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=headers_to_split_on
            )
            chunks = md_splitter.split_text(doc.page_content)

            # 如果 Markdown 分片后仍有超大块，进一步递归分片
            final_chunks = []
            for chunk in chunks:
                if len(chunk.page_content) > self.chunk_size * 1.5:
                    sub_chunks = self._splitter.split_documents([chunk])
                    final_chunks.extend(sub_chunks)
                else:
                    final_chunks.append(chunk)

            return final_chunks
        except Exception:
            # 回退到通用分割
            return self._splitter.split_documents([doc])

    def split_by_tokens(self, documents: List[Document]) -> List[Document]:
        """基于 Token 计数的分片（适用于需要精确 token 控制的场景）"""
        if self._token_splitter is None:
            self._token_splitter = TokenTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        return self._token_splitter.split_documents(documents)

    @property
    def split_params(self) -> dict:
        """获取当前切片参数"""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }


__all__ = ["TextChunker"]
