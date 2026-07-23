"""
模型模块测试
"""

import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.loader import ModelLoader


class TestModelLoader(unittest.TestCase):
    """模型加载器测试"""

    def test_invalid_backend(self):
        """测试无效后端"""
        with self.assertRaises(ValueError):
            loader = ModelLoader(backend="invalid_backend")
            loader.load()

    def test_list_available_models_empty(self):
        """测试列出模型（目录为空）"""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            models = ModelLoader.list_available_models(tmpdir)
            self.assertEqual(models, [])

    def test_gguf_not_found(self):
        """测试 GGUF 文件不存在"""
        loader = ModelLoader(backend="local_gguf")
        with self.assertRaises(FileNotFoundError):
            loader.load_gguf(model_path="/nonexistent/model.gguf")


if __name__ == "__main__":
    unittest.main()
