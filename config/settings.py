"""
AI Agent 智能助手 - 全局配置模块
基于 pydantic-settings 管理所有配置项，支持 .env 文件和环境变量
"""

from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用全局配置"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ============ 模型配置 ============
    MODEL_PATH: str = "./data/models/qwen2-7b-instruct-q4_k_m.gguf"
    MODEL_BACKEND: Literal["local_gguf", "openai", "ollama"] = "local_gguf"
    N_CTX: int = 4096
    N_THREADS: int = 8
    N_GPU_LAYERS: int = 0
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    MAX_TOKENS: int = 2048

    # OpenAI 兼容
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-3.5-turbo"

    # ============ RAG 配置 ============
    EMBEDDING_MODEL: str = "BAAI/bge-small-zh-v1.5"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    VECTORSTORE_PATH: str = "./data/vectorstores"
    RETRIEVAL_TOP_K: int = 4
    SIMILARITY_THRESHOLD: float = 0.65

    # ============ 存储配置 ============
    CHAT_DB_PATH: str = "./data/chat_history.db"
    AUTO_SAVE_CHAT: bool = True

    # ============ Agent 配置 ============
    MAX_ITERATIONS: int = 5
    MEMORY_TYPE: Literal["buffer_window", "summary"] = "buffer_window"
    MEMORY_K: int = 10
    VERBOSE: bool = True

    @property
    def project_root(self) -> Path:
        """项目根目录"""
        return Path(__file__).parent.parent.resolve()

    @property
    def resolved_model_path(self) -> Path:
        """解析后的模型路径"""
        path = Path(self.MODEL_PATH)
        if not path.is_absolute():
            path = self.project_root / path
        return path.resolve()

    @property
    def resolved_vectorstore_path(self) -> Path:
        """解析后的向量库路径"""
        path = Path(self.VECTORSTORE_PATH)
        if not path.is_absolute():
            path = self.project_root / path
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    @property
    def resolved_chat_db_path(self) -> Path:
        """解析后的对话数据库路径"""
        path = Path(self.CHAT_DB_PATH)
        if not path.is_absolute():
            path = self.project_root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path.resolve()


# 全局单例
settings = Settings()
