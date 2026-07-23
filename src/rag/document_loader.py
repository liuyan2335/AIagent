"""
文档加载模块

支持多种文档格式的自动检测与解析:
- PDF (.pdf)  - 使用 PyPDF2 / pdfplumber
- 文本 (.txt) - 直接读取
- Word (.docx) - 使用 python-docx
- Markdown (.md) - 直接读取

返回统一的 LangChain Document 对象列表
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    多格式文档加载器

    自动检测文件格式并使用对应的解析器，
    支持单个文件和批量目录加载。

    使用示例:
        loader = DocumentLoader()
        docs = loader.load("data/documents/report.pdf")
        docs = loader.load_directory("data/documents/")
    """

    # 支持的文件扩展名及其解析方式
    SUPPORTED_EXTENSIONS = {
        ".pdf": "pypdf",
        ".txt": "text",
        ".md": "text",
        ".csv": "text",
        ".json": "text",
        ".docx": "docx",
    }

    def __init__(self, chunk_on_load: bool = False):
        """
        初始化文档加载器

        Args:
            chunk_on_load: 是否在加载时立即分片（False 则返回完整文档）
        """
        self.chunk_on_load = chunk_on_load

    def load(self, file_path: str) -> List[Document]:
        """
        加载单个文档

        Args:
            file_path: 文档路径

        Returns:
            Document 对象列表
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式: {ext}。支持的格式: {list(self.SUPPORTED_EXTENSIONS.keys())}"
            )

        logger.info(f"📄 加载文档: {path.name} (格式: {ext})")

        if ext == ".pdf":
            return self._load_pdf(str(path))
        elif ext == ".docx":
            return self._load_docx(str(path))
        else:
            return self._load_text(str(path))

    def load_directory(
        self,
        directory: str,
        recursive: bool = True,
        file_patterns: Optional[List[str]] = None,
    ) -> List[Document]:
        """
        批量加载目录中的文档

        Args:
            directory: 目标目录路径
            recursive: 是否递归子目录
            file_patterns: 文件模式过滤，如 ["*.pdf", "*.txt"]

        Returns:
            所有加载的 Document 对象列表
        """
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"目录不存在: {directory}")

        if file_patterns is None:
            file_patterns = ["*.pdf", "*.txt", "*.md", "*.docx"]

        # 收集所有匹配文件
        all_files: List[Path] = []
        for pattern in file_patterns:
            if recursive:
                all_files.extend(dir_path.rglob(pattern))
            else:
                all_files.extend(dir_path.glob(pattern))

        # 去重并排序
        all_files = sorted(set(all_files))

        logger.info(f"🔍 在 {directory} 中找到 {len(all_files)} 个文档文件")

        # 逐个加载
        all_docs = []
        for file_path in all_files:
            try:
                docs = self.load(str(file_path))
                all_docs.extend(docs)
                logger.info(f"  ✓ {file_path.name}: {len(docs)} 个文档块")
            except Exception as e:
                logger.warning(f"  ✗ 跳过 {file_path.name}: {e}")

        logger.info(f"共加载 {len(all_docs)} 个文档块")
        return all_docs

    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载 PDF 文档"""
        docs = []

        # 方法 1: 尝试 pdfplumber（更好的文本提取质量）
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                full_text = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text.append(text)

                if full_text:
                    combined_text = "\n\n".join(full_text)
                    docs.append(Document(
                        page_content=combined_text,
                        metadata={
                            "source": Path(file_path).name,
                            "file_path": str(file_path),
                            "format": "pdf",
                            "parser": "pdfplumber",
                            "pages": len(full_text),
                        }
                    ))
                    return docs
        except ImportError:
            logger.debug("pdfplumber 未安装，尝试 PyPDF2")
        except Exception as e:
            logger.debug(f"pdfplumber 解析失败: {e}")

        # 方法 2: 回退到 PyPDF2
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            full_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    full_text.append(text)

            if full_text:
                combined_text = "\n\n".join(full_text)
                docs.append(Document(
                    page_content=combined_text,
                    metadata={
                        "source": Path(file_path).name,
                        "file_path": str(file_path),
                        "format": "pdf",
                        "parser": "pypdf",
                        "pages": len(full_text),
                    }
                ))
        except Exception as e:
            logger.error(f"PDF 解析完全失败: {e}")
            raise

        return docs

    def _load_text(self, file_path: str) -> List[Document]:
        """加载纯文本文档"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if not content.strip():
            logger.warning(f"文件为空: {file_path}")
            return []

        return [Document(
            page_content=content,
            metadata={
                "source": Path(file_path).name,
                "file_path": str(file_path),
                "format": Path(file_path).suffix.lower(),
                "parser": "text",
            }
        )]

    def _load_docx(self, file_path: str) -> List[Document]:
        """加载 Word 文档"""
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(file_path)
            full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

            return [Document(
                page_content=full_text,
                metadata={
                    "source": Path(file_path).name,
                    "file_path": str(file_path),
                    "format": "docx",
                    "parser": "python-docx",
                }
            )]
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")
        except Exception as e:
            logger.error(f"DOCX 解析失败: {e}")
            raise


__all__ = ["DocumentLoader"]
