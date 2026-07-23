# AI Agent 智能助手 - Dockerfile
# 基于 Python 3.11 的轻量化部署镜像
#
# 构建:
#   docker build -t ai-agent .
#
# 运行:
#   docker run -it --rm \
#     -v $(pwd)/data:/app/data \
#     -v $(pwd)/.env:/app/.env \
#     ai-agent
#
# 使用 GPU (需要 nvidia-docker):
#   docker run -it --rm --gpus all \
#     -v $(pwd)/data:/app/data \
#     -v $(pwd)/.env:/app/.env \
#     ai-agent

FROM python:3.11-slim

LABEL maintainer="AI Agent Developer"
LABEL description="AI Agent 智能助手 - 基于 LangChain 的轻量化智能体"
LABEL version="1.0.0"

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装 Python 依赖
# llama-cpp-python 在 Docker 中通常使用 CPU 版
# 如需 GPU 支持，修改为带 CUDA 参数的版本
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY . .

# 创建数据目录
RUN mkdir -p /app/data/documents /app/data/models /app/data/vectorstores

# 暴露端口 (如果有 Web 服务需求)
# EXPOSE 8000

# 设置入口点
ENTRYPOINT ["python", "-m", "src.ui.cli"]

# 默认命令: 交互式对话
CMD ["chat"]
