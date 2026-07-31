"""
Agent 工具集

提供 Agent 可调用的工具:
- DocumentSearchTool: RAG 文档检索
- TaskDecompositionTool: 复杂任务拆解
- CalculatorTool: 数学计算
- TextSummaryTool: 文本摘要
- ImageOCRTool: 图片文字识别 (多模态文档)
"""

import logging
import math
import re
from typing import Any, Dict, List, Optional, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ============================================
# 工具输入 Schema 定义
# ============================================

class DocumentSearchInput(BaseModel):
    query: str = Field(description="要在知识库中搜索的问题或关键词")


class TaskDecompositionInput(BaseModel):
    task: str = Field(description="需要拆解的复杂任务描述")


class CalculatorInput(BaseModel):
    expression: str = Field(description="数学表达式，如 '(15 + 27) * 3 / 2'")


class TextSummaryInput(BaseModel):
    text: str = Field(description="需要总结的长文本")


class ImageOCRInput(BaseModel):
    image_path: str = Field(description="待识别的图片文件路径，如 'data/images/report.png'")


# ============================================
# 文档检索工具
# ============================================

class DocumentSearchTool(BaseTool):
    """
    RAG 文档检索工具

    从本地向量知识库中检索相关文档片段，用于:
    - 私有知识库问答
    - 文档内容查找
    - 上下文增强生成
    """

    name: str = "document_search"
    description: str = (
        "从本地知识库中搜索相关文档内容。"
        "适用于需要查找特定文档信息、私有知识库问答等场景。"
        "输入: 搜索查询字符串"
    )
    args_schema: Type[BaseModel] = DocumentSearchInput

    # 延迟导入避免循环引用
    _retriever = None

    @property
    def retriever(self):
        if self._retriever is None:
            try:
                from src.rag.retriever import RAGRetriever
                self._retriever = RAGRetriever()
                logger.info("文档检索工具: RAGRetriever 已加载")
            except Exception as e:
                logger.warning(f"文档检索工具: RAGRetriever 加载失败 ({e})，将返回空结果")
                self._retriever = None
        return self._retriever

    def _run(self, query: str) -> str:
        """执行文档搜索"""
        logger.info(f"📚 文档检索: {query}")

        if self.retriever is None:
            return "知识库未初始化，请先通过 'load_documents' 添加文档到知识库。"

        try:
            results = self.retriever.search(query)

            if not results:
                return "未在知识库中找到相关内容。"

            # 格式化返回结果
            output_parts = [f"找到 {len(results)} 条相关文档片段:\n"]
            for i, doc in enumerate(results, 1):
                source = doc.metadata.get("source", "未知来源")
                content = doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
                score = doc.metadata.get("score", 0)
                output_parts.append(
                    f"[{i}] 来源: {source} | 相关度: {score:.2f}\n{content}\n"
                )

            return "\n".join(output_parts)
        except Exception as e:
            return f"文档检索出错: {str(e)}"

    async def _arun(self, query: str) -> str:
        return self._run(query)


# ============================================
# 任务拆解工具
# ============================================

class TaskDecompositionTool(BaseTool):
    """
    任务拆解工具

    将复杂任务分解为可执行的子任务列表，帮助:
    - 复杂问题的分步解决
    - 多步骤任务的规划
    - 思维链的显式化
    """

    name: str = "decompose_task"
    description: str = (
        "将复杂任务拆解为清晰的可执行子任务。"
        "适用于需要规划多步骤才能完成的复杂任务。"
        "输入: 复杂任务的完整描述"
    )
    args_schema: Type[BaseModel] = TaskDecompositionInput

    def _run(self, task: str) -> str:
        """执行任务拆解"""
        logger.info(f"🔨 任务拆解: {task[:100]}...")

        # 使用规则 + 启发式方法进行拆解
        subtasks = self._heuristic_decompose(task)

        output = f"任务拆解结果 ({len(subtasks)} 个子任务):\n"
        for i, subtask in enumerate(subtasks, 1):
            output += f"  {i}. {subtask}\n"

        return output

    def _heuristic_decompose(self, task: str) -> List[str]:
        """
        启发式任务拆解

        基于关键词和任务结构自动拆解:
        - 关键词触发: "分析"、"比较"、"优化"、"部署" 等
        - 列表结构: 如果任务本身包含编号或步骤，直接提取
        """

        subtasks = []

        # 1. 检查是否已有明确步骤（编号、分号分隔等）
        # 匹配 "1. xxx 2. xxx" 或 "第一步" 等模式
        numbered = re.findall(r'(?:^|\n)\s*(?:\d+[\.\、\)]|\■|\•)\s*(.+?)(?=\n|$)', task)
        if len(numbered) >= 2:
            return [s.strip() for s in numbered if s.strip()]

        # 2. 按分号或逗号分割长任务
        if "；" in task or ";" in task:
            parts = re.split(r'[；;]', task)
            return [p.strip() for p in parts if len(p.strip()) > 5]

        # 3. 基于动作关键词的拆解规则
        decomposition_rules = {
            "分析": [
                "收集和分析相关数据",
                "识别关键模式和趋势",
                "总结分析结论并提出建议",
            ],
            "优化": [
                "识别当前性能瓶颈",
                "分析瓶颈产生的原因",
                "设计优化方案",
                "实施优化并验证效果",
            ],
            "部署": [
                "准备部署环境和依赖",
                "配置运行参数",
                "测试部署可用性",
                "监控运行状态",
            ],
            "比较": [
                "明确比较维度和标准",
                "收集各方案/对象的详细信息",
                "逐维度进行比较分析",
                "综合评估给出结论",
            ],
            "开发": [
                "明确需求和设计方案",
                "搭建开发框架和环境",
                "实现核心功能",
                "测试和修复问题",
            ],
            "学习": [
                "了解基础概念和背景知识",
                "通过实例加深理解",
                "动手实践和练习",
                "总结和巩固",
            ],
        }

        for keyword, template in decomposition_rules.items():
            if keyword in task:
                # 将模板适配到具体任务
                subtasks = [s.format(task=task) for s in template]
                # 添加一个具体化步骤
                subtasks.insert(0, f"明确任务目标: {task[:50]}")
                return subtasks

        # 4. 通用拆解（适用于没有匹配到关键词的任务）
        subtasks = [
            f"理解和分析任务: {task[:80]}",
            "识别完成此任务需要的资源和信息",
            "制定执行计划",
            "按计划逐步执行",
            "检查结果并确认任务完成",
        ]

        return subtasks

    async def _arun(self, task: str) -> str:
        return self._run(task)


# ============================================
# 数学计算工具
# ============================================

class CalculatorTool(BaseTool):
    """
    安全数学计算工具

    使用 Python 内置 math 进行安全计算，支持:
    - 基本运算: +, -, *, /, **, %
    - 数学函数: sqrt, sin, cos, log, abs, round 等
    - 常量: pi, e
    """

    name: str = "calculator"
    description: str = (
        "执行数学计算。支持加减乘除、幂运算、三角函数等。"
        "输入: 数学表达式字符串，如 '(3 + 5) * 2' 或 'sqrt(16)'"
    )
    args_schema: Type[BaseModel] = CalculatorInput

    # 允许的安全函数和常量
    SAFE_DICT = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": math.sqrt, "pow": pow,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10, "log2": math.log2,
        "exp": math.exp,
        "pi": math.pi, "e": math.e,
        "ceil": math.ceil, "floor": math.floor,
        "radians": math.radians, "degrees": math.degrees,
    }

    def _run(self, expression: str) -> str:
        """安全执行数学计算"""
        logger.info(f"🧮 计算: {expression}")
        try:
            # 安全 eval（仅允许数学运算）
            result = eval(expression, {"__builtins__": {}}, self.SAFE_DICT)
            return f"计算结果: {expression} = {result}"
        except ZeroDivisionError:
            return "错误: 除数不能为零"
        except (SyntaxError, TypeError, ValueError) as e:
            return f"表达式错误: {str(e)}"
        except Exception as e:
            return f"计算失败: {str(e)}"

    async def _arun(self, expression: str) -> str:
        return self._run(expression)


# ============================================
# 文本摘要工具
# ============================================

class TextSummaryTool(BaseTool):
    """
    文本摘要工具

    对长文本进行快速摘要提取，使用启发式方法:
    - 提取关键句（含主题词的句子）
    - 位置加权（首尾段优先）
    - 长度自适应压缩
    """

    name: str = "text_summary"
    description: str = (
        "对给定的长文本进行精炼总结。"
        "适用于需要快速了解长文档/文章核心内容的场景。"
        "输入: 需要总结的文本"
    )
    args_schema: Type[BaseModel] = TextSummaryInput

    def _run(self, text: str) -> str:
        """执行文本摘要"""
        logger.info(f"📝 文本摘要: 原文长度 {len(text)} 字符")

        if len(text) < 200:
            return f"原文较短，无需摘要:\n{text}"

        # 分句
        sentences = re.split(r'[。！？!?\n]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 5]

        if len(sentences) <= 3:
            return f"摘要: {'；'.join(sentences)}"

        # 提取关键句（基于位置 + 关键词）
        key_sentences = []

        # 首句通常包含主题
        key_sentences.append(sentences[0])

        # 提取含有关键指示词的句子
        indicator_words = [
            "关键", "重要", "核心", "主要", "总结", "因此", "所以",
            "建议", "结论", "目标", "问题", "解决", "实现", "优化",
            "关键", "重点", "需要", "必须", "关键", "显著",
        ]
        for s in sentences[1:-1]:
            if any(w in s for w in indicator_words):
                key_sentences.append(s)
                if len(key_sentences) >= 5:
                    break

        # 末句通常包含结论
        if sentences[-1] not in key_sentences:
            key_sentences.append(sentences[-1])

        summary = f"原文 {len(text)} 字符，{len(sentences)} 句。核心要点:\n"
        for i, s in enumerate(key_sentences, 1):
            summary += f"  {i}. {s}\n"

        return summary

    async def _arun(self, text: str) -> str:
        return self._run(text)


# ============================================
# 图片 OCR 工具 (多模态文档支持)
# ============================================

class ImageOCRTool(BaseTool):
    """
    图片文字识别工具

    使用 OCR 引擎从图片中提取文字内容，支持:
    - 常见图片格式: PNG, JPG, BMP, TIFF, WEBP
    - 多语言混合识别 (中文 + 英文)
    - 自动预处理 (灰度化、增强、降噪)
    - 图片型 PDF 的 OCR

    适用场景:
    - 扫描文档/发票/合同的信息提取
    - 截图的文字提取
    - 包含嵌入文字的社交媒体图片
    - 手写笔记的识别
    """

    name: str = "image_ocr"
    description: str = (
        "从图片文件中提取文字内容。"
        "使用 OCR (光学字符识别) 技术识别图片中的文字，"
        "支持中文、英文等多语言混合识别。"
        "适用于扫描文档、发票、合同、截图等含文字图片。"
        "输入: 图片文件的完整路径"
    )
    args_schema: Type[BaseModel] = ImageOCRInput

    _ocr_engine = None

    @property
    def ocr_engine(self):
        if self._ocr_engine is None:
            try:
                from src.rag.ocr_engine import OCREngine
                self._ocr_engine = OCREngine()
                logger.info("图片 OCR 工具: OCREngine 已加载")
            except Exception as e:
                logger.warning(f"图片 OCR 工具: OCREngine 加载失败 ({e})")
                self._ocr_engine = None
        return self._ocr_engine

    def _run(self, image_path: str) -> str:
        """执行图片 OCR 识别"""
        logger.info(f"🔍 图片 OCR: {image_path}")

        from pathlib import Path

        input_path = Path(image_path)

        # 检查文件是否存在
        if not input_path.exists():
            # 尝试相对路径
            alt_path = Path("data/documents") / image_path
            if alt_path.exists():
                image_path = str(alt_path)
            else:
                return (
                    f"图片文件不存在: {image_path}\n"
                    f"请确保路径正确。支持的格式: PNG, JPG, BMP, TIFF, WEBP\n"
                    f"提示: 可尝试将图片放到 data/documents/ 目录下。"
                )

        # 检查 OCR 引擎
        if self.ocr_engine is None or not self.ocr_engine.is_available:
            return (
                "OCR 引擎未初始化。请安装 OCR 依赖:\n"
                "  1. pip install pytesseract Pillow\n"
                "  2. 安装 Tesseract 系统程序:\n"
                "     - Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
                "     - Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-chi-sim\n"
                "     - Mac: brew install tesseract tesseract-lang\n"
                "  或使用 EasyOCR (无需系统依赖):\n"
                "  pip install easyocr"
            )

        try:
            text = self.ocr_engine.extract_text(str(image_path))

            if not text.strip():
                return f"图片 [{input_path.name}] 中未识别到文字内容。\n请确认图片中包含清晰的文字。"

            # 截断过长的文本
            max_display = 5000
            if len(text) > max_display:
                text_preview = text[:max_display] + f"\n\n... (共 {len(text)} 字符，已截断显示前 {max_display} 字符)"
            else:
                text_preview = text

            return (
                f"图片 [{input_path.name}] OCR 识别结果 "
                f"(引擎: {self.ocr_engine.backend}):\n\n"
                f"{text_preview}"
            )

        except Exception as e:
            return f"图片 OCR 识别失败: {str(e)}"

    async def _arun(self, image_path: str) -> str:
        return self._run(image_path)


# ============================================
# 工具工厂函数
# ============================================

def get_agent_tools(
    include_rag: bool = True,
    include_calculator: bool = True,
    include_ocr: bool = True,
) -> List[BaseTool]:
    """
    获取 Agent 工具集

    Args:
        include_rag: 是否包含 RAG 文档检索工具
        include_calculator: 是否包含计算器工具
        include_ocr: 是否包含图片 OCR 工具 (v1.2.0 新增)

    Returns:
        工具列表
    """
    tools = []

    # 任务拆解（始终包含）
    tools.append(TaskDecompositionTool())

    # 文本摘要（始终包含）
    tools.append(TextSummaryTool())

    # 文档检索（可选）
    if include_rag:
        tools.append(DocumentSearchTool())

    # 图片 OCR（可选，v1.2.0 新增）
    if include_ocr:
        try:
            tools.append(ImageOCRTool())
        except Exception as e:
            logger.debug(f"跳过 ImageOCRTool: {e}")

    # 计算器（可选）
    if include_calculator:
        tools.append(CalculatorTool())

    logger.info(f"加载工具集: {[t.name for t in tools]}")
    return tools


__all__ = [
    "DocumentSearchTool",
    "TaskDecompositionTool",
    "CalculatorTool",
    "TextSummaryTool",
    "ImageOCRTool",
    "get_agent_tools",
]
