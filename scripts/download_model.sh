#!/bin/bash
# ===========================================
# GGUF 模型下载脚本
# ===========================================
# 用法:
#   bash scripts/download_model.sh qwen2
#   bash scripts/download_model.sh llama3
#   bash scripts/download_model.sh all
# ===========================================

set -e

MODEL_DIR="${MODEL_DIR:-./data/models}"
mkdir -p "$MODEL_DIR"

# Qwen2-7B-Instruct Q4_K_M (~4.4GB)
download_qwen2() {
    echo "📥 下载 Qwen2-7B-Instruct Q4_K_M ..."
    # 使用 huggingface-cli 或 wget
    if command -v huggingface-cli &> /dev/null; then
        huggingface-cli download Qwen/Qwen2-7B-Instruct-GGUF qwen2-7b-instruct-q4_k_m.gguf \
            --local-dir "$MODEL_DIR" --local-dir-use-symlinks False
    else
        echo "请安装 huggingface-hub: pip install huggingface-hub"
        echo "或手动从以下地址下载:"
        echo "  https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF/resolve/main/qwen2-7b-instruct-q4_k_m.gguf"
        exit 1
    fi
    echo "✅ Qwen2-7B 下载完成"
}

# Llama3-8B-Instruct Q4_K_M (~4.9GB)
download_llama3() {
    echo "📥 下载 Llama3-8B-Instruct Q4_K_M ..."
    if command -v huggingface-cli &> /dev/null; then
        huggingface-cli download QuantFactory/Meta-Llama-3-8B-Instruct-GGUF Meta-Llama-3-8B-Instruct-Q4_K_M.gguf \
            --local-dir "$MODEL_DIR" --local-dir-use-symlinks False
    else
        echo "请安装 huggingface-hub: pip install huggingface-hub"
        echo "或手动从以下地址下载:"
        echo "  https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf"
        exit 1
    fi
    echo "✅ Llama3-8B 下载完成"
}

# 显示帮助
show_help() {
    echo "AI Agent 模型下载脚本"
    echo ""
    echo "用法: bash scripts/download_model.sh [模型]"
    echo ""
    echo "可用模型:"
    echo "  qwen2   - Qwen2-7B-Instruct Q4_K_M (~4.4GB)"
    echo "  llama3  - Llama3-8B-Instruct Q4_K_M (~4.9GB)"
    echo "  all     - 下载所有模型"
    echo ""
    echo "环境变量:"
    echo "  MODEL_DIR  - 模型存储目录 (默认: ./data/models)"
}

case "${1:-help}" in
    qwen2)
        download_qwen2
        ;;
    llama3)
        download_llama3
        ;;
    all)
        download_qwen2
        download_llama3
        ;;
    *)
        show_help
        ;;
esac
