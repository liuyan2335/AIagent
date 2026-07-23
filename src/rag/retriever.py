"""
RAG 检索器模块

整合文档加载、文本切片、向量存储的一站式检索接口。
对外提供简洁的 API，支持:
- 文档导入（单文件 / 批量目录）
- 语义检索
- 向量库状态查询
- 检索参数动态调整
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

from config.settings import settings
from src.rag.document_loader import DocumentLoader
from src.rag.chunker import TextChunker
from src.rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class RAGRetriever:
    """
    RAG 检索增强检索器

    一站式管理 RAG 流程:
    1. 文档加载 (PDF/TXT/MD/DOCX)
    2. 文本切片 (可配置尺寸与重叠)
    3. 向量存储 (FAISS)
    4. 语义检索 (相似度阈值过滤)

    使用示例:
        # 初始化（自动加载已有向量库，若无则新建）
        rag = RAGRetriever()

        # 导入文档
        rag.ingest("data/documents/")

        # 检索
        results = rag.search("什么是AI Agent?")

        # 获取增强后的上下文
        context = rag.get_context("什么是AI Agent?")
    """

    def __init__(
        self,
        vectorstore_path: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """
        初始化 RAG 检索器

        Args:
            vectorstore_path: 向量库存储路径
            chunk_size: 切片大小
            chunk_overlap: 切片重叠
        """
        self.vectorstore_path = Path(
            vectorstore_path or settings.resolved_vectorstore_path
        )

        # 组件初始化
        self.loader = DocumentLoader()
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # 尝试加载已有向量库
        self.vectorstore = self._load_or_create_vectorstore()

        logger.info(
            f"RAG 检索器初始化完成 | 向量库: {self.vectorstore.count} 个文档 | "
            f"路径: {self.vectorstore_path}"
        )

    def _load_or_create_vectorstore(self) -> VectorStore:
        """加载已有向量库或创建新的"""
        index_file = self.vectorstore_path / "index.faiss"
        if index_file.exists():
            try:
                return VectorStore.load(str(self.vectorstore_path))
            except Exception as e:
                logger.warning(f"加载向量库失败: {e}，将创建新库")
        return VectorStore()

    def ingest(self, path: str) -> int:
        """
        导入文档到知识库

        支持单个文件或整个目录:
        - 文件: "data/documents/report.pdf"
        - 目录: "data/documents/"

        Args:
            path: 文档路径或目录

        Returns:
            添加的分片数量
        """
        p = Path(path)

        if p.is_file():
            docs = self.loader.load(str(p))
        elif p.is_dir():
            docs = self.loader.load_directory(str(p))
        else:
            raise FileNotFoundError(f"路径不存在: {path}")

        if not docs:
            logger.warning(f"未找到可解析的文档内容: {path}")
            return 0

        logger.info(f"文档加载完成: {len(docs)} 个文档块")

        # 切片
        chunks = self.chunker.split(docs)
        logger.info(f"文本切片完成: {len(chunks)} 个分片")

        # 向量化存储
        count = self.vectorstore.add_documents(chunks)

        # 持久化
        self.vectorstore.save(str(self.vectorstore_path))

        logger.info(f"✅ 文档导入完成: {count} 个分片已存入向量库")
        return count

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Document]:
        """
        语义检索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            threshold: 相似度阈值 (0-1)

        Returns:
            相关文档片段列表
        """
        if self.vectorstore.is_empty:
            logger.warning("向量库为空，请先导入文档: retriever.ingest('path/to/docs')")
            return []

        return self.vectorstore.similarity_search(
            query=query,
            k=top_k,
            threshold=threshold,
        )

    def get_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        separator: str = "\n\n---\n\n",
    ) -> str:
        """
        获取检索增强上下文

        将检索结果拼接为可供 LLM 使用的上下文字符串。

        Args:
            query: 查询文本
            top_k: 返回结果数量
            threshold: 相似度阈值
            separator: 文档片段分隔符

        Returns:
            拼接后的上下文字符串
        """
        docs = self.search(query, top_k, threshold)

        if not docs:
            return ""

        parts = ["以下是从知识库中检索到的相关内容:\n"]
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知")
            score = doc.metadata.get("score", 0)
            parts.append(
                f"【参考片段 {i}】（来源: {source}, 相关度: {score:.2f}）\n"
                f"{doc.page_content}"
            )

        return separator.join(parts) if separator else "\n".join(parts)

    @property
    def stats(self) -> dict:
        """获取检索器状态统计"""
        return {
            "vector_count": self.vectorstore.count,
            "is_empty": self.vectorstore.is_empty,
            "chunk_size": self.chunker.chunk_size,
            "chunk_overlap": self.chunker.chunk_overlap,
            "vectorstore_path": str(self.vectorstore_path),
        }

    def print_stats(self):
        """打印状态信息（格式化）"""
        s = self.stats
        print("\n" + "=" * 50)
        print("  RAG 检索器状态")
        print("=" * 50)
        print(f"  向量库文档数: {s['vector_count']}")
        print(f"  切片大小:     {s['chunk_size']} 字符")
        print(f"  切片重叠:     {s['chunk_overlap']} 字符")
        print(f"  存储路径:     {s['vectorstore_path']}")
        print("=" * 50 + "\n")


__all__ = ["RAGRetriever"]
