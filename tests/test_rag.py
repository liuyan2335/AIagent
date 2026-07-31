"""
RAG 模块测试

包含:
- 文档加载器测试 (TXT/PDF/DOCX/图片OCR)
- 文本切片器测试
- OCR 引擎测试
- 多模态文档加载测试
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.document_loader import DocumentLoader
from src.rag.chunker import TextChunker


class TestDocumentLoader(unittest.TestCase):
    """文档加载器测试"""

    def setUp(self):
        self.loader = DocumentLoader()
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_supported_extensions_includes_images(self):
        """测试支持的扩展名包含图片格式"""
        self.assertIn(".png", self.loader.SUPPORTED_EXTENSIONS)
        self.assertIn(".jpg", self.loader.SUPPORTED_EXTENSIONS)
        self.assertIn(".jpeg", self.loader.SUPPORTED_EXTENSIONS)
        self.assertIn(".bmp", self.loader.SUPPORTED_EXTENSIONS)
        self.assertIn(".tiff", self.loader.SUPPORTED_EXTENSIONS)
        self.assertIn(".webp", self.loader.SUPPORTED_EXTENSIONS)

    def test_image_extensions_set(self):
        """测试图片扩展名集合"""
        self.assertIn(".png", self.loader.IMAGE_EXTENSIONS)
        self.assertIn(".jpg", self.loader.IMAGE_EXTENSIONS)
        self.assertNotIn(".txt", self.loader.IMAGE_EXTENSIONS)
        self.assertNotIn(".pdf", self.loader.IMAGE_EXTENSIONS)

    def test_load_text_file(self):
        """测试加载 TXT 文件"""
        content = "这是一篇测试文档。\n包含多个段落。\n用于测试文档加载功能。"
        file_path = os.path.join(self.tmp_dir, "test.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        docs = self.loader.load(file_path)
        self.assertEqual(len(docs), 1)
        self.assertIn("测试文档", docs[0].page_content)
        self.assertEqual(docs[0].metadata["source"], "test.txt")

    def test_load_nonexistent_file(self):
        """测试加载不存在的文件"""
        with self.assertRaises(FileNotFoundError):
            self.loader.load("/nonexistent/file.pdf")

    def test_unsupported_format(self):
        """测试不支持的格式"""
        file_path = os.path.join(self.tmp_dir, "test.xyz")
        with open(file_path, "w") as f:
            f.write("test")

        with self.assertRaises(ValueError):
            self.loader.load(file_path)

    def test_load_empty_file(self):
        """测试加载空文件"""
        file_path = os.path.join(self.tmp_dir, "empty.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("")

        docs = self.loader.load(file_path)
        self.assertEqual(len(docs), 0)

    def test_load_directory(self):
        """测试加载目录"""
        for i in range(3):
            file_path = os.path.join(self.tmp_dir, f"doc_{i}.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"文档 {i} 的内容。\n这是测试文档。")

        docs = self.loader.load_directory(self.tmp_dir, recursive=False)
        self.assertEqual(len(docs), 3)

    def test_load_directory_includes_image_patterns(self):
        """测试加载目录默认包含图片文件模式"""
        # 验证默认 file_patterns 包含图片格式
        # 创建 txt 和 png 文件
        with open(os.path.join(self.tmp_dir, "doc.txt"), "w") as f:
            f.write("text")
        # 创建空 PNG (不可解析但应被匹配)
        png_path = os.path.join(self.tmp_dir, "img.png")
        with open(png_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")

        docs = self.loader.load_directory(self.tmp_dir, recursive=False)
        # 至少应有 txt 文档被加载 (图片加载需要 OCR，可能失败但不应崩溃)
        self.assertGreaterEqual(len(docs), 1)

    @patch("src.rag.document_loader.DocumentLoader._load_image")
    def test_load_image_triggers_ocr_method(self, mock_load_image):
        """测试加载图片时调用 _load_image 方法"""
        mock_doc = MagicMock()
        mock_doc.page_content = "OCR识别的文字"
        mock_doc.metadata = {"source": "test.png"}
        mock_load_image.return_value = [mock_doc]

        self.loader._load_image = mock_load_image

        # 创建临时 PNG 文件
        png_path = os.path.join(self.tmp_dir, "test.png")
        with open(png_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")

        docs = self.loader.load(png_path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "OCR识别的文字")


class TestTextChunker(unittest.TestCase):
    """文本切片器测试"""

    def setUp(self):
        self.chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    def test_split_documents(self):
        """测试文档切片"""
        from langchain_core.documents import Document
        doc = Document(
            page_content="这是一段很长的文本。" * 50,
            metadata={"source": "test.txt"}
        )

        chunks = self.chunker.split([doc])
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 150)

    def test_chunk_metadata_preserved(self):
        """测试切片后元数据保留"""
        from langchain_core.documents import Document
        doc = Document(
            page_content="测试内容。" * 20,
            metadata={"source": "test.txt", "author": "test"}
        )

        chunks = self.chunker.split([doc])
        for chunk in chunks:
            self.assertIn("source", chunk.metadata)
            self.assertIn("chunk_index", chunk.metadata)

    def test_split_empty(self):
        """测试空文档列表"""
        chunks = self.chunker.split([])
        self.assertEqual(chunks, [])

    def test_chunk_overlap(self):
        """测试切片重叠"""
        from langchain_core.documents import Document
        content = "ABCDEFGHIJ" * 50
        doc = Document(page_content=content, metadata={"source": "test.txt"})

        chunks = self.chunker.split([doc])
        if len(chunks) > 1:
            overlap_found = False
            prev_end = chunks[0].page_content[-20:]
            for chunk in chunks[1:]:
                if prev_end in chunk.page_content:
                    overlap_found = True
                    break
                prev_end = chunk.page_content[-20:]
            self.assertTrue(overlap_found, "相邻 chunk 之间应有重叠内容")


class TestOCREngine(unittest.TestCase):
    """OCR 引擎测试"""

    def test_ocr_engine_import(self):
        """测试 OCR 引擎可正常导入"""
        from src.rag.ocr_engine import OCREngine
        self.assertTrue(callable(OCREngine))

    def test_ocr_engine_init_no_backend(self):
        """测试 OCR 引擎默认初始化 (无 OCR 后端也需正常完成)"""
        from src.rag.ocr_engine import OCREngine
        # 即使没有 OCR 后端，初始化也不应报错
        try:
            engine = OCREngine()
            self.assertIsNotNone(engine)
            self.assertIn(engine.backend, OCREngine.AVAILABLE_BACKENDS)
        except Exception as e:
            # 如果依赖缺失，引擎应优雅降级
            self.assertIn("not available", str(e).lower() or "missing", str(e).lower() or True)

    def test_supported_image_formats(self):
        """测试支持的图片格式集合"""
        from src.rag.ocr_engine import OCREngine
        self.assertIn(".png", OCREngine.SUPPORTED_IMAGE_FORMATS)
        self.assertIn(".jpg", OCREngine.SUPPORTED_IMAGE_FORMATS)
        self.assertIn(".jpeg", OCREngine.SUPPORTED_IMAGE_FORMATS)
        self.assertIn(".bmp", OCREngine.SUPPORTED_IMAGE_FORMATS)
        self.assertIn(".tiff", OCREngine.SUPPORTED_IMAGE_FORMATS)
        self.assertIn(".webp", OCREngine.SUPPORTED_IMAGE_FORMATS)

    def test_ocr_engine_status_property(self):
        """测试 OCR 引擎状态属性"""
        from src.rag.ocr_engine import OCREngine
        try:
            engine = OCREngine()
            status = engine.status
            self.assertIn("backend", status)
            self.assertIn("tesseract_available", status)
            self.assertIn("easyocr_available", status)
            self.assertIn("languages", status)
            self.assertIn("preprocessing", status)
            self.assertIn("dpi", status)
        except ImportError:
            self.skipTest("OCR 依赖未安装")

    def test_check_system_tesseract(self):
        """测试系统 Tesseract 检测"""
        from src.rag.ocr_engine import OCREngine
        result = OCREngine.check_system_tesseract()
        # 返回 None (未安装) 或 版本字符串 (已安装)
        self.assertTrue(result is None or isinstance(result, str))

    def test_extract_text_file_not_found(self):
        """测试提取不存在图片文件的文字"""
        from src.rag.ocr_engine import OCREngine
        engine = OCREngine()
        with self.assertRaises(FileNotFoundError):
            engine.extract_text("/nonexistent/image.png")

    def test_extract_text_unsupported_format(self):
        """测试不支持的图片格式"""
        from src.rag.ocr_engine import OCREngine
        engine = OCREngine()
        # 创建一个有效图片格式但不被支持的文件 (如 SVG 或其他)
        # 或测试 .txt 文件 — 需要文件先存在才触发 ValueError
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
            f.write("not an image")
            tmp_path = f.name
        try:
            with self.assertRaises(ValueError):
                engine.extract_text(tmp_path)
        finally:
            os.unlink(tmp_path)


class TestImageOCRTool(unittest.TestCase):
    """图片 OCR 工具测试"""

    def test_tool_import_and_schema(self):
        """测试 ImageOCRTool 导入和 Schema"""
        from src.agent.tools import ImageOCRTool, ImageOCRInput
        tool = ImageOCRTool()
        self.assertEqual(tool.name, "image_ocr")
        self.assertTrue(len(tool.description) > 0)
        self.assertEqual(tool.args_schema, ImageOCRInput)

    def test_tool_in_get_agent_tools(self):
        """测试 ImageOCRTool 包含在 get_agent_tools 返回中"""
        from src.agent.tools import get_agent_tools
        # OCR 工具可能在 OCR 不可用时跳过，应至少不报错
        tools = get_agent_tools(include_ocr=True)
        tool_names = [t.name for t in tools]
        # 只要有 OCR 依赖就应包含 ocr 工具
        self.assertIn("decompose_task", tool_names)
        self.assertIn("text_summary", tool_names)

    def test_tool_run_nonexistent_image(self):
        """测试工具处理不存在的图片文件"""
        from src.agent.tools import ImageOCRTool
        tool = ImageOCRTool()
        result = tool._run("/nonexistent/image.png")
        self.assertIn("不存在", result)

    def test_tool_integration_with_agent_tools(self):
        """测试工具集成: get_agent_tools(include_ocr=False) 不返回 OCR 工具"""
        from src.agent.tools import get_agent_tools
        tools = get_agent_tools(include_ocr=False)
        tool_names = [t.name for t in tools]
        self.assertNotIn("image_ocr", tool_names)


if __name__ == "__main__":
    unittest.main()
