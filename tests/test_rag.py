"""
RAG 模块测试
"""

import os
import tempfile
import unittest
from pathlib import Path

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
        # 每个 chunk 不应超过 chunk_size * 1.5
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
            # 检查相邻 chunk 是否有重叠内容
            overlap_found = False
            prev_end = chunks[0].page_content[-20:]
            for chunk in chunks[1:]:
                if prev_end in chunk.page_content:
                    overlap_found = True
                    break
                prev_end = chunk.page_content[-20:]
            self.assertTrue(overlap_found, "相邻 chunk 之间应有重叠内容")


if __name__ == "__main__":
    unittest.main()
