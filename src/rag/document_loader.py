"""
文档加载模块

支持多种文档格式的自动检测与解析:
- PDF (.pdf)      - 使用 PyPDF2 / pdfplumber (含扫描版 OCR)
- 图片 (.png/.jpg) - 使用 OCR 引擎提取文字
- 文本 (.txt)      - 直接读取
- Word (.docx)     - 使用 python-docx
- Markdown (.md)   - 直接读取

返回统一的 LangChain Document 对象列表
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

from config.settings import settings

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    多格式文档加载器

    自动检测文件格式并使用对应的解析器，
    支持单个文件和批量目录加载。
    支持图片 OCR 文字提取和扫描版 PDF。

    使用示例:
        loader = DocumentLoader()
        docs = loader.load("data/documents/report.pdf")
        docs = loader.load("data/documents/scan.png")
        docs = loader.load_directory("data/documents/")
    """

    # 支持的文件扩展名及其解析方式
    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".png": "image",
        ".jpg": "image",
        ".jpeg": "image",
        ".bmp": "image",
        ".tiff": "image",
        ".webp": "image",
        ".txt": "text",
        ".md": "text",
        ".csv": "text",
        ".json": "text",
        ".docx": "docx",
    }

    # 图片扩展名集合
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

    def __init__(self, chunk_on_load: bool = False):
        """
        初始化文档加载器

        Args:
            chunk_on_load: 是否在加载时立即分片（False 则返回完整文档）
        """
        self.chunk_on_load = chunk_on_load
        self._ocr_engine = None  # OCR 引擎延迟初始化

    @property
    def ocr_engine(self):
        """OCR 引擎延迟初始化"""
        if self._ocr_engine is None:
            try:
                from src.rag.ocr_engine import OCREngine
                self._ocr_engine = OCREngine()
            except ImportError as e:
                logger.warning(f"OCR 引擎加载失败: {e}")
                self._ocr_engine = None
        return self._ocr_engine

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
            docs = self._load_pdf(str(path))
            # 如果 PDF 文本层为空且启用了扫描版 OCR，尝试 OCR
            if settings.OCR_SCANNED_PDF_MODE and (
                not docs or not docs[0].page_content.strip()
            ):
                logger.info(f"  PDF 文本层为空，尝试 OCR 识别...")
                ocr_docs = self._load_scanned_pdf(str(path))
                if ocr_docs and ocr_docs[0].page_content.strip():
                    return ocr_docs
            return docs
        elif ext in self.IMAGE_EXTENSIONS:
            return self._load_image(str(path))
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
            file_patterns = ["*.pdf", "*.txt", "*.md", "*.docx", "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.webp"]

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

    def _load_image(self, file_path: str) -> List[Document]:
        """
        加载图片文档（通过 OCR 提取文字）

        支持格式: PNG, JPG, JPEG, BMP, TIFF, WEBP

        使用 OCR 引擎将图片中的文字提取为文本，
        保留图片路径和 OCR 引擎信息作为元数据。

        Args:
            file_path: 图片文件路径

        Returns:
            Document 对象列表
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext not in self.IMAGE_EXTENSIONS:
            raise ValueError(f"不支持的图片格式: {ext}")

        if self.ocr_engine is None or not self.ocr_engine.is_available:
            logger.warning(
                f"OCR 引擎不可用，无法处理图片: {path.name}\n"
                f"请安装 OCR 依赖:\n"
                f"  pip install pytesseract Pillow\n"
                f"  并安装 Tesseract: https://github.com/tesseract-ocr/tesseract\n"
                f"  或安装 EasyOCR: pip install easyocr"
            )
            return []

        try:
            text = self.ocr_engine.extract_text(str(path))

            if not text.strip():
                logger.warning(f"图片中未识别到文字: {path.name}")
                return []

            return [Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "file_path": str(path),
                    "format": ext.lstrip("."),
                    "parser": f"ocr-{self.ocr_engine.backend}",
                    "ocr_backend": self.ocr_engine.backend,
                    "ocr_languages": self.ocr_engine.languages,
                    "file_size": path.stat().st_size,
                    "content_type": "image_ocr",
                }
            )]
        except Exception as e:
            logger.error(f"图片 OCR 识别失败 ({path.name}): {e}")
            raise

    def _load_scanned_pdf(self, file_path: str) -> List[Document]:
        """
        加载扫描版 PDF（每页渲染为图片后 OCR）

        适用于以下场景:
        - 扫描文档（无文字层）
        - 图片型 PDF
        - 文本层损坏的 PDF

        Args:
            file_path: PDF 文件路径

        Returns:
            Document 对象列表
        """
        path = Path(file_path)

        if self.ocr_engine is None or not self.ocr_engine.is_available:
            logger.warning("OCR 引擎不可用，无法处理扫描版 PDF")
            return []

        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.warning("PyMuPDF 未安装，无法渲染 PDF 页面。请安装: pip install PyMuPDF")
            return []

        docs = []
        doc = fitz.open(file_path)

        try:
            page_count = len(doc)
            logger.info(f"📄 扫描版 PDF: {path.name} ({page_count} 页)")

            for page_num in range(page_count):
                try:
                    page_text = self.ocr_engine.extract_from_pdf_page(
                        file_path, page_num
                    )
                    if page_text.strip():
                        docs.append(Document(
                            page_content=page_text.strip(),
                            metadata={
                                "source": path.name,
                                "file_path": str(path),
                                "format": "pdf",
                                "parser": f"ocr-{self.ocr_engine.backend}",
                                "page": page_num + 1,
                                "page_count": page_count,
                                "ocr_backend": self.ocr_engine.backend,
                                "content_type": "scanned_pdf_ocr",
                            }
                        ))
                except Exception as e:
                    logger.warning(f"  PDF 第 {page_num+1} 页 OCR 失败: {e}")

            logger.info(f"  扫描版 PDF OCR 完成: {len(docs)}/{page_count} 页")
        finally:
            doc.close()

        return docs


__all__ = ["DocumentLoader"]
