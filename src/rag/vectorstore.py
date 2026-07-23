"""
向量存储模块

基于 FAISS 的本地向量数据库封装，支持:
- 文档向量化与存储
- 持久化保存与加载
- 增量更新
- 多 Embedding 模型支持
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

from config.settings import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS 向量数据库管理器

    封装了向量存储的完整生命周期:
    - 创建新向量库
    - 从磁盘加载已有向量库
    - 增量添加文档
    - 相似度检索

    使用示例:
        # 创建新向量库
        store = VectorStore()
        store.add_documents(chunks)
        store.save("data/vectorstores/default")

        # 加载已有向量库
        store = VectorStore.load("data/vectorstores/default")
        results = store.similarity_search("查询文本")
    """

    def __init__(
        self,
        embedding_model: Optional[Embeddings] = None,
        embedding_model_name: Optional[str] = None,
    ):
        """
        初始化向量存储

        Args:
            embedding_model: LangChain 兼容的 Embedding 模型实例
            embedding_model_name: HuggingFace Embedding 模型名称
        """
        self._store: Optional[FAISS] = None
        self._embedding: Optional[Embeddings] = None

        # Embedding 模型: 延迟加载（首次使用时才下载）
        if embedding_model is not None:
            self._embedding = embedding_model
        else:
            self._embedding_model_name = embedding_model_name or settings.EMBEDDING_MODEL

        logger.info("向量存储初始化完成 (Embedding 模型延迟加载)")

    @property
    def embedding(self) -> Embeddings:
        """延迟加载 Embedding 模型"""
        if self._embedding is None:
            model_name = self._embedding_model_name
            logger.info(f"加载 Embedding 模型: {model_name}")
            try:
                self._embedding = HuggingFaceEmbeddings(
                    model_name=model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception as e:
                logger.error(f"Embedding 模型加载失败: {e}")
                raise RuntimeError(
                    f"无法加载 Embedding 模型 '{model_name}'。\n"
                    f"请检查网络连接或手动下载模型到本地。\n"
                    f"错误: {e}"
                )
        return self._embedding

    @embedding.setter
    def embedding(self, value: Embeddings):
        self._embedding = value

    def add_documents(self, documents: List[Document]) -> int:
        """
        向向量库添加文档

        Args:
            documents: Document 对象列表

        Returns:
            添加的文档数量
        """
        if not documents:
            return 0

        if self._store is None:
            self._store = FAISS.from_documents(documents, self.embedding)
            logger.info(f"创建新向量库，添加 {len(documents)} 个文档")
        else:
            self._store.add_documents(documents)
            logger.info(f"增量添加 {len(documents)} 个文档")

        return len(documents)

    def add_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> int:
        """
        直接添加文本（不经过 Document 对象）

        Args:
            texts: 文本列表
            metadatas: 对应的元数据列表

        Returns:
            添加的文本数量
        """
        if not texts:
            return 0

        if self._store is None:
            self._store = FAISS.from_texts(texts, self.embedding, metadatas=metadatas)
        else:
            self._store.add_texts(texts, metadatas=metadatas)

        return len(texts)

    def similarity_search(
        self,
        query: str,
        k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Document]:
        """
        相似度检索

        Args:
            query: 查询文本
            k: 返回结果数量
            threshold: 相似度阈值 (0-1)，低于此值的结果将被过滤

        Returns:
            排序后的相关文档列表
        """
        if self._store is None:
            logger.warning("向量库为空，返回空结果")
            return []

        k = k or settings.RETRIEVAL_TOP_K
        threshold = threshold or settings.SIMILARITY_THRESHOLD

        # 使用 similarity_search_with_score 获取分数
        docs_with_scores = self._store.similarity_search_with_score(query, k=k * 2)
        # FAISS 返回 L2 距离, 越小越相似

        results = []
        for doc, score in docs_with_scores:
            # L2 距离转相似度 (0-1)
            # 归一化: similarity = 1 / (1 + distance)
            similarity = 1.0 / (1.0 + score)
            if similarity >= threshold:
                doc.metadata["score"] = round(similarity, 4)
                doc.metadata["l2_distance"] = round(score, 4)
                results.append(doc)

        # 按相似度降序排列
        results = results[:k]

        logger.info(
            f"检索完成: '{query[:50]}...' → {len(results)} 条结果 "
            f"(阈值={threshold}, k={k})"
        )

        return results

    def similarity_search_with_score(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> List[tuple]:
        """带分数的相似度检索"""
        if self._store is None:
            return []

        k = k or settings.RETRIEVAL_TOP_K
        return self._store.similarity_search_with_score(query, k=k)

    def save(self, path: Optional[str] = None):
        """
        持久化向量库到磁盘

        Args:
            path: 保存路径（目录）
        """
        if self._store is None:
            logger.warning("向量库为空，跳过保存")
            return

        save_path = Path(path or settings.resolved_vectorstore_path)
        save_path.mkdir(parents=True, exist_ok=True)

        self._store.save_local(str(save_path))
        logger.info(f"向量库已保存到: {save_path} ({self.count} 个向量)")

    @classmethod
    def load(
        cls,
        path: str,
        embedding_model: Optional[Embeddings] = None,
        embedding_model_name: Optional[str] = None,
    ) -> "VectorStore":
        """
        从磁盘加载向量库

        Args:
            path: 向量库目录路径
            embedding_model: Embedding 模型实例
            embedding_model_name: Embedding 模型名称

        Returns:
            VectorStore 实例
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"向量库路径不存在: {path}")

        instance = cls(
            embedding_model=embedding_model,
            embedding_model_name=embedding_model_name,
        )

        instance._store = FAISS.load_local(
            path,
            instance.embedding,
            allow_dangerous_deserialization=True,
        )

        logger.info(f"向量库已加载: {path} ({instance.count} 个向量)")
        return instance

    @property
    def count(self) -> int:
        """向量库中的文档数量"""
        return self._store.index.ntotal if self._store else 0

    @property
    def is_empty(self) -> bool:
        """向量库是否为空"""
        return self.count == 0

    def clear(self):
        """清空向量库"""
        self._store = None
        logger.info("向量库已清空")


__all__ = ["VectorStore"]
