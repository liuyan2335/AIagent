"""
推理引擎模块

封装模型推理流程，提供:
- 文本生成 (generate)
- RAG 增强生成 (rag_generate)
- 批量处理 (batch_generate)
- 对话接口 (chat)
- 性能监控 (推理耗时、Token 统计)
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseLLM

from config.settings import settings
from src.model.loader import ModelLoader
from src.rag.retriever import RAGRetriever

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """推理结果数据类"""
    query: str
    response: str
    model_backend: str
    inference_time_ms: float = 0.0
    tokens_generated: int = 0
    rag_context: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class InferenceEngine:
    """
    推理引擎

    封装模型推理的完整流程，支持:
    - 纯模型推理
    - RAG 检索增强推理
    - 对话式交互
    - 性能统计

    使用示例:
        engine = InferenceEngine()
        result = engine.generate("什么是人工智能?")
        result = engine.rag_generate("这篇文档的主要内容是什么?")
    """

    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        retriever: Optional[RAGRetriever] = None,
    ):
        """
        初始化推理引擎

        Args:
            llm: 语言模型实例 (None 则自动加载)
            retriever: RAG 检索器 (None 则自动创建)
        """
        # 模型
        if llm is not None:
            self.llm = llm
        else:
            loader = ModelLoader()
            self.llm = loader.load()

        # RAG 检索器
        self.retriever = retriever or RAGRetriever()

        # 统计
        self._total_queries = 0
        self._total_time_ms = 0.0

        logger.info(f"推理引擎初始化完成 | 后端: {settings.MODEL_BACKEND}")

    def generate(
        self,
        query: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> InferenceResult:
        """
        基础文本生成

        Args:
            query: 输入问题
            system_prompt: 系统提示词 (可覆盖默认)
            temperature: 生成温度
            max_tokens: 最大生成 token 数

        Returns:
            InferenceResult 推理结果
        """
        prompt = query
        if system_prompt:
            prompt = f"{system_prompt}\n\n用户: {query}\n助手: "

        logger.info(f"🚀 推理: {query[:50]}...")

        start_time = time.perf_counter()

        try:
            response = self.llm.invoke(prompt)
        except Exception as e:
            logger.error(f"推理失败: {e}")
            return InferenceResult(
                query=query,
                response=f"推理出错: {str(e)}",
                model_backend=settings.MODEL_BACKEND,
                inference_time_ms=0,
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self._total_queries += 1
        self._total_time_ms += elapsed_ms

        return InferenceResult(
            query=query,
            response=response.strip() if isinstance(response, str) else str(response),
            model_backend=settings.MODEL_BACKEND,
            inference_time_ms=round(elapsed_ms, 2),
            tokens_generated=self._estimate_tokens(response),
        )

    def rag_generate(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> InferenceResult:
        """
        RAG 检索增强生成

        1. 从知识库检索相关文档
        2. 将检索结果作为上下文注入 prompt
        3. LLM 基于上下文生成回答

        这有效缓解了大模型的"幻觉"问题。

        Args:
            query: 用户问题
            top_k: 检索文档数量
            threshold: 相似度阈值

        Returns:
            InferenceResult 推理结果
        """
        logger.info(f"📚 RAG 推理: {query[:50]}...")

        # Step 1: 检索相关文档上下文
        context = self.retriever.get_context(
            query=query,
            top_k=top_k,
            threshold=threshold,
        )

        # Step 2: 构建带上下文的 prompt
        if context:
            rag_prompt = f"""你是一个智能AI助手。请基于以下参考资料回答用户的问题。

## 规则
1. 优先使用参考资料中的信息回答问题
2. 如果参考资料不包含相关信息，请如实说明
3. 引用参考资料时请注明来源
4. 保持回答简洁、准确

## 参考资料
{context}

## 用户问题
{query}

## 回答
"""
        else:
            rag_prompt = f"""你是一个智能AI助手。注意：知识库中未找到与该问题相关的参考资料。

## 用户问题
{query}

## 回答
请基于你的知识回答问题，并说明这来自你的通用知识而非知识库。"""

        # Step 3: 执行推理
        start_time = time.perf_counter()

        try:
            response = self.llm.invoke(rag_prompt)
        except Exception as e:
            logger.error(f"RAG 推理失败: {e}")
            return InferenceResult(
                query=query,
                response=f"RAG 推理出错: {str(e)}",
                model_backend=settings.MODEL_BACKEND,
                rag_context=context,
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self._total_queries += 1
        self._total_time_ms += elapsed_ms

        response_text = response.strip() if isinstance(response, str) else str(response)

        return InferenceResult(
            query=query,
            response=response_text,
            model_backend=settings.MODEL_BACKEND,
            inference_time_ms=round(elapsed_ms, 2),
            tokens_generated=self._estimate_tokens(response),
            rag_context=context,
        )

    def chat(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        多轮对话接口

        Args:
            message: 用户消息
            history: 对话历史 [{"role": "user/assistant", "content": "..."}]

        Returns:
            AI 回复文本
        """
        if history:
            # 构建包含历史的 prompt
            history_text = ""
            for h in history[-10:]:  # 最近10轮
                role = "用户" if h["role"] == "user" else "助手"
                history_text += f"{role}: {h['content']}\n"

            prompt = f"""以下是对话历史：

{history_text}
用户: {message}
助手: """
        else:
            prompt = f"用户: {message}\n助手: "

        logger.info(f"💬 对话: {message[:50]}...")

        start_time = time.perf_counter()
        try:
            response = self.llm.invoke(prompt)
        except Exception as e:
            return f"对话出错: {str(e)}"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        response_text = response.strip() if isinstance(response, str) else str(response)
        logger.info(f"✅ 回复 ({elapsed_ms:.0f}ms): {response_text[:80]}...")

        return response_text

    def batch_generate(
        self,
        queries: List[str],
        **kwargs,
    ) -> List[InferenceResult]:
        """
        批量推理

        Args:
            queries: 问题列表
            **kwargs: 传递给 generate() 的参数

        Returns:
            推理结果列表
        """
        logger.info(f"📦 批量推理: {len(queries)} 个问题")
        results = []
        for i, query in enumerate(queries):
            logger.info(f"  [{i+1}/{len(queries)}] {query[:50]}...")
            result = self.generate(query, **kwargs)
            results.append(result)
        return results

    @property
    def stats(self) -> dict:
        """推理引擎统计信息"""
        return {
            "total_queries": self._total_queries,
            "total_time_ms": round(self._total_time_ms, 0),
            "avg_time_ms": round(
                self._total_time_ms / max(self._total_queries, 1), 1
            ),
            "model_backend": settings.MODEL_BACKEND,
            "vector_count": self.retriever.vectorstore.count,
        }

    def print_stats(self):
        """打印统计信息"""
        s = self.stats
        print("\n" + "=" * 50)
        print("  推理引擎统计")
        print("=" * 50)
        print(f"  模型后端:     {s['model_backend']}")
        print(f"  总查询数:     {s['total_queries']}")
        print(f"  总耗时:       {s['total_time_ms']:.0f} ms")
        print(f"  平均耗时:     {s['avg_time_ms']:.1f} ms")
        print(f"  向量库文档数: {s['vector_count']}")
        print("=" * 50 + "\n")

    @staticmethod
    def _estimate_tokens(response) -> int:
        """粗略估算生成 token 数（中英文混合，约2字符/token）"""
        if isinstance(response, str):
            return len(response) // 2
        return 0


__all__ = ["InferenceEngine", "InferenceResult"]
