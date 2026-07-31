"""
RAG (Retrieval-Augmented Generation) 模块

组件:
- DocumentLoader: 多格式文档加载 (PDF/TXT/MD/DOCX/图片OCR)
- TextChunker: 智能文本切片
- VectorStore: FAISS 向量存储
- RAGRetriever: 一站式检索接口
- OCREngine: 多模态文档 OCR 引擎
"""

from src.rag.document_loader import DocumentLoader
from src.rag.chunker import TextChunker
from src.rag.vectorstore import VectorStore
from src.rag.retriever import RAGRetriever
from src.rag.ocr_engine import OCREngine

__all__ = [
    "DocumentLoader",
    "TextChunker",
    "VectorStore",
    "RAGRetriever",
    "OCREngine",
]
