"""
Agent 模块测试
"""

import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.tools import (
    TaskDecompositionTool,
    CalculatorTool,
    TextSummaryTool,
)
from src.agent.memory import MemoryManager


class TestTaskDecompositionTool(unittest.TestCase):
    """任务拆解工具测试"""

    def setUp(self):
        self.tool = TaskDecompositionTool()

    def test_decompose_complex_task(self):
        """测试复杂任务拆解"""
        result = self.tool._run("分析用户数据并优化推荐算法")
        self.assertIsInstance(result, str)
        self.assertIn("子任务", result)
        # 应至少有 2 个子任务
        lines = [l for l in result.split("\n") if l.strip().startswith(("1.", "2."))]
        self.assertGreaterEqual(len(lines), 2)

    def test_decompose_with_numbered_steps(self):
        """测试已有编号的任务"""
        result = self.tool._run("1. 收集数据\n2. 清洗数据\n3. 训练模型")
        self.assertIn("收集数据", result)
        self.assertIn("清洗数据", result)

    def test_optimize_task_keyword(self):
        """测试优化类关键词触发"""
        result = self.tool._run("优化数据库查询性能")
        self.assertIn("瓶颈", result)

    def test_deploy_task_keyword(self):
        """测试部署类关键词触发"""
        result = self.tool._run("部署深度学习模型到生产环境")
        self.assertIn("环境", result)


class TestCalculatorTool(unittest.TestCase):
    """计算器工具测试"""

    def setUp(self):
        self.tool = CalculatorTool()

    def test_basic_arithmetic(self):
        """测试基本运算"""
        result = self.tool._run("3 + 5 * 2")
        self.assertIn("13", result)

    def test_sqrt(self):
        """测试开方"""
        result = self.tool._run("sqrt(16)")
        self.assertIn("4", result)

    def test_division_by_zero(self):
        """测试除零错误处理"""
        result = self.tool._run("1 / 0")
        self.assertIn("错误", result)

    def test_invalid_expression(self):
        """测试无效表达式"""
        result = self.tool._run("invalid expression!!!")
        self.assertTrue("错误" in result or "失败" in result)


class TestTextSummaryTool(unittest.TestCase):
    """文本摘要工具测试"""

    def setUp(self):
        self.tool = TextSummaryTool()

    def test_short_text(self):
        """测试短文本"""
        result = self.tool._run("这是短文本。")
        self.assertIn("原文较短", result)

    def test_long_text_summary(self):
        """测试长文本摘要"""
        long_text = (
            "人工智能技术近年来取得了飞速发展。深度学习模型在各个领域都有广泛应用。"
            "自然语言处理技术的突破使得人机交互更加自然。"
            "计算机视觉技术已经被广泛应用于安防、医疗等领域。"
            "因此，AI技术的发展对社会产生了深远影响。"
            "未来，人工智能将继续推动科技创新。"
        ) * 5
        result = self.tool._run(long_text)
        self.assertIn("核心要点", result)


class TestMemoryManager(unittest.TestCase):
    """记忆管理器测试"""

    def test_buffer_window_memory(self):
        """测试滑动窗口记忆"""
        mem = MemoryManager(memory_type="buffer_window", k=3)
        self.assertIsNotNone(mem.conversation_memory)

    def test_add_messages(self):
        """测试消息添加"""
        mem = MemoryManager(memory_type="buffer_window", k=3)
        mem.add_user_message("你好")
        mem.add_ai_message("你好！有什么可以帮你的？")
        self.assertEqual(mem.get_message_count(), 2)

    def test_clear_memory(self):
        """测试清除记忆"""
        mem = MemoryManager(memory_type="buffer_window", k=3)
        mem.add_user_message("测试")
        mem.clear()
        self.assertEqual(mem.get_message_count(), 0)

    def test_get_history(self):
        """测试获取历史"""
        mem = MemoryManager(memory_type="buffer_window", k=5)
        mem.add_user_message("问题1")
        mem.add_ai_message("回答1")
        history = mem.get_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
