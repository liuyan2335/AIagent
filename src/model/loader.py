"""
模型加载模块

支持多种模型后端的统一加载接口:
1. Local GGUF  - 使用 llama-cpp-python 加载量化模型 (CPU/GPU 混合推理)
2. OpenAI API  - 兼容 OpenAI 接口的远程模型
3. Ollama      - 本地 Ollama 服务

同时提供 GGUF 量化指导。
"""

import logging
import os
from pathlib import Path
from typing import Optional

from langchain_core.language_models import BaseLLM
from langchain_core.language_models.llms import LLM

from config.settings import settings

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    统一模型加载器

    根据配置的 MODEL_BACKEND 自动选择合适的加载方式:

    - local_gguf: 使用 llama-cpp-python 加载本地 GGUF 量化模型
      支持 Qwen2-7B, Llama3-8B, ChatGLM 等主流模型
      推荐量化: Q4_K_M (精度与速度最优平衡)

    - openai: 通过 OpenAI 兼容 API 连接远程模型
      支持 OpenAI, 智谱, DeepSeek 等 API

    - ollama: 连接本地 Ollama 服务

    使用示例:
        loader = ModelLoader()
        llm = loader.load()  # 自动根据配置加载
        llm = loader.load_gguf("models/qwen2-7b-q4_k_m.gguf")
    """

    def __init__(self, backend: Optional[str] = None):
        """
        初始化模型加载器

        Args:
            backend: 模型后端类型 (None 则使用配置文件)
        """
        self.backend = backend or settings.MODEL_BACKEND
        logger.info(f"模型加载器初始化 | 后端: {self.backend}")

    def load(self) -> BaseLLM:
        """
        自动加载模型（根据配置选择后端）

        Returns:
            LangChain 兼容的 LLM 实例
        """
        if self.backend == "local_gguf":
            return self.load_gguf()
        elif self.backend == "openai":
            return self.load_openai()
        elif self.backend == "ollama":
            return self.load_ollama()
        else:
            raise ValueError(f"不支持的模型后端: {self.backend}。可选: local_gguf, openai, ollama")

    def load_gguf(
        self,
        model_path: Optional[str] = None,
        n_ctx: Optional[int] = None,
        n_threads: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        verbose: Optional[bool] = None,
    ) -> BaseLLM:
        """
        加载本地 GGUF 量化模型

        使用 llama-cpp-python 进行高性能 CPU/GPU 混合推理。

        GGUF 量化说明:
        - Q2_K: 极致压缩 (2-bit), 适合 4GB 以下设备
        - Q4_K_M: 推荐 (4-bit medium), 精度与速度最佳平衡
        - Q5_K_M: 高质量 (5-bit), 适合 16GB+ 内存设备
        - Q8_0: 近乎无损 (8-bit), 文件较大

        Args:
            model_path: GGUF 模型文件路径
            n_ctx: 上下文窗口大小
            n_threads: CPU 线程数
            n_gpu_layers: 卸载到 GPU 的层数 (0=纯CPU, -1=全部GPU)
            temperature: 生成温度 (0-2)
            top_p: nucleus sampling 参数
            max_tokens: 最大生成 token 数
            verbose: 是否输出 llama.cpp 详细日志

        Returns:
            LlamaCpp 实例 (兼容 LangChain BaseLLM)

        Raises:
            FileNotFoundError: 模型文件不存在
            ImportError: llama-cpp-python 未安装
        """
        # 解析参数
        model_path = Path(model_path or settings.resolved_model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"GGUF 模型文件不存在: {model_path}\n"
                f"请下载模型文件或修改 .env 中的 MODEL_PATH\n"
                f"推荐下载:\n"
                f"  - Qwen2-7B: https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF\n"
                f"  - Llama3-8B: https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF"
            )

        try:
            from langchain_community.llms import LlamaCpp
        except ImportError:
            raise ImportError(
                "请安装 llama-cpp-python:\n"
                "  CPU 版: pip install llama-cpp-python\n"
                "  GPU 版: CMAKE_ARGS=\"-DGGML_CUDA=on\" pip install llama-cpp-python"
            )

        # 构建加载参数
        load_kwargs = {
            "model_path": str(model_path),
            "n_ctx": n_ctx or settings.N_CTX,
            "n_threads": n_threads or settings.N_THREADS,
            "n_gpu_layers": n_gpu_layers if n_gpu_layers is not None else settings.N_GPU_LAYERS,
            "temperature": temperature if temperature is not None else settings.TEMPERATURE,
            "top_p": top_p if top_p is not None else settings.TOP_P,
            "max_tokens": max_tokens or settings.MAX_TOKENS,
            "verbose": verbose if verbose is not None else settings.VERBOSE,
            "f16_kv": True,       # 半精度 KV 缓存，节省内存
            "echo": False,         # 不回显输入
            "repeat_penalty": 1.1, # 重复惩罚
        }

        model_size_mb = model_path.stat().st_size / (1024 * 1024)

        logger.info("=" * 50)
        logger.info(f"🤖 加载 GGUF 模型: {model_path.name}")
        logger.info(f"   文件大小: {model_size_mb:.0f} MB")
        logger.info(f"   上下文窗口: {load_kwargs['n_ctx']} tokens")
        logger.info(f"   CPU 线程: {load_kwargs['n_threads']}")
        logger.info(f"   GPU 层数: {load_kwargs['n_gpu_layers']}")
        logger.info(f"   Temperature: {load_kwargs['temperature']}")
        logger.info("=" * 50)

        try:
            llm = LlamaCpp(**load_kwargs)
            logger.info("✅ GGUF 模型加载成功")
            return llm
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise

    def load_openai(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> BaseLLM:
        """
        加载 OpenAI 兼容 API 模型

        支持:
        - OpenAI (GPT-3.5, GPT-4)
        - 智谱 AI (GLM-4)
        - DeepSeek (DeepSeek-V2)
        - 其他兼容 OpenAI 接口的服务

        Args:
            model: 模型名称
            api_key: API 密钥
            base_url: API 地址
            temperature: 生成温度

        Returns:
            ChatOpenAI 实例
        """
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError("请安装 langchain-openai: pip install langchain-openai")

        api_key = api_key or settings.OPENAI_API_KEY
        if not api_key:
            raise ValueError(
                "请设置 OPENAI_API_KEY 环境变量或在 .env 文件中配置"
            )

        model = model or settings.OPENAI_MODEL
        base_url = base_url or settings.OPENAI_BASE_URL
        temperature = temperature if temperature is not None else settings.TEMPERATURE

        logger.info(f"🤖 加载 OpenAI 兼容模型: {model} | 接口: {base_url}")

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
        )

    def load_ollama(
        self,
        model: str = "qwen2:7b",
        base_url: str = "http://localhost:11434",
        temperature: Optional[float] = None,
    ) -> BaseLLM:
        """
        加载本地 Ollama 模型

        需要先安装并启动 Ollama: https://ollama.ai

        Args:
            model: Ollama 模型名称 (如 qwen2:7b, llama3:8b)
            base_url: Ollama 服务地址
            temperature: 生成温度

        Returns:
            ChatOllama 实例
        """
        try:
            from langchain_community.chat_models import ChatOllama
        except ImportError:
            raise ImportError("请安装 langchain-community: pip install langchain-community")

        temperature = temperature if temperature is not None else settings.TEMPERATURE

        logger.info(f"🤖 加载 Ollama 模型: {model} | 地址: {base_url}")

        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    @staticmethod
    def list_available_models(directory: str = "./data/models/") -> list:
        """
        列出可用 GGUF 模型文件

        Args:
            directory: 模型目录路径

        Returns:
            模型文件信息列表
        """
        models = []
        for ext in ["*.gguf", "*.bin"]:
            for p in Path(directory).glob(ext):
                size_mb = p.stat().st_size / (1024 * 1024)
                models.append({
                    "name": p.name,
                    "path": str(p),
                    "size_mb": round(size_mb, 1),
                })
        return sorted(models, key=lambda m: m["name"])


# ============================================
# GGUF 量化指南（参考文档）
# ============================================

GGUF_QUANTIZATION_GUIDE = """
GGUF 量化类型选择指南:

┌────────────┬──────────┬──────────────────┬─────────────────────┐
│ 量化类型   │ 压缩比   │ 质量损失         │ 推荐场景            │
├────────────┼──────────┼──────────────────┼─────────────────────┤
│ Q2_K       │ ~4x      │ 较高 (可能影响)  │ 4GB 内存设备        │
│ Q3_K_M     │ ~3.5x    │ 中等             │ 8GB 内存设备        │
│ Q4_K_M ★   │ ~3x      │ 极低 (推荐)      │ 8-16GB 内存设备     │
│ Q5_K_M     │ ~2.5x    │ 几乎无损         │ 16GB+ 内存设备      │
│ Q8_0       │ ~2x      │ 近似无损         │ 32GB+ 内存/GPU      │
│ F16        │ 1x       │ 完全无损         │ 原始模型            │
└────────────┴──────────┴──────────────────┴─────────────────────┘

★ Q4_K_M 是性能与精度的最佳平衡点，推荐首选。

模型来源:
  - Qwen2-7B-Instruct:  huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF
  - Llama3-8B-Instruct: huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF
"""

__all__ = ["ModelLoader", "GGUF_QUANTIZATION_GUIDE"]
