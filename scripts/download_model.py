"""
模型下载脚本 (支持国内镜像)

用法:
    python scripts/download_model.py                    # 下载默认 Qwen2-7B
    python scripts/download_model.py --model llama3     # 下载 Llama3-8B
    python scripts/download_model.py --model qwen2-1.5b # 下载小模型 (测试用)
    python scripts/download_model.py --source modelscope # 阿里源 (需先装 modelscope)
"""

import argparse
import os
import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MODEL_DIR = PROJECT_ROOT / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 可用模型配置
MODELS = {
    "qwen2": {
        "name": "Qwen2-7B-Instruct Q4_K_M",
        "repo": "Qwen/Qwen2-7B-Instruct-GGUF",
        "file": "qwen2-7b-instruct-q4_k_m.gguf",
        "size_gb": 4.4,
        "hf_mirror_url": "https://hf-mirror.com/Qwen/Qwen2-7B-Instruct-GGUF/resolve/main/qwen2-7b-instruct-q4_k_m.gguf",
    },
    "llama3": {
        "name": "Llama3-8B-Instruct Q4_K_M",
        "repo": "QuantFactory/Meta-Llama-3-8B-Instruct-GGUF",
        "file": "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
        "size_gb": 4.9,
        "hf_mirror_url": "https://hf-mirror.com/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
    },
    "qwen2-1.5b": {
        "name": "Qwen2-1.5B-Instruct Q4_K_M (测试用)",
        "repo": "Qwen/Qwen2-1.5B-Instruct-GGUF",
        "file": "qwen2-1.5b-instruct-q4_k_m.gguf",
        "size_gb": 1.0,
        "hf_mirror_url": "https://hf-mirror.com/Qwen/Qwen2-1.5B-Instruct-GGUF/resolve/main/qwen2-1.5b-instruct-q4_k_m.gguf",
    },
}


def download_hf_mirror(model_key: str):
    """通过 hf-mirror.com 下载"""
    model = MODELS[model_key]
    url = model["hf_mirror_url"]
    output_path = MODEL_DIR / model["file"]

    print(f"\n{'='*60}")
    print(f"  下载模型: {model['name']}")
    print(f"  大小: ~{model['size_gb']} GB")
    print(f"  源: hf-mirror.com (HuggingFace 国内镜像)")
    print(f"  目标: {output_path}")
    print(f"{'='*60}\n")

    if output_path.exists():
        existing_size = output_path.stat().st_size
        print(f"  已有文件: {existing_size / (1024**3):.1f} GB (断点续传)")

    import subprocess
    # 使用支持断点续传的 curl
    cmd = [
        "curl", "-L", "-C", "-",
        "-o", str(output_path),
        url,
        "--connect-timeout", "30",
        "--max-time", "1800",  # 30分钟超时
        "-#",  # 进度条
    ]
    result = subprocess.run(cmd)
    return result.returncode == 0


def download_huggingface(model_key: str):
    """通过 HuggingFace 官方下载 (需要网络通畅)"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("请安装 huggingface-hub: pip install huggingface-hub")
        return False

    model = MODELS[model_key]
    print(f"\n下载 {model['name']} from HuggingFace...")
    try:
        hf_hub_download(
            repo_id=model["repo"],
            filename=model["file"],
            local_dir=str(MODEL_DIR),
        )
        return True
    except Exception as e:
        print(f"HuggingFace 下载失败: {e}")
        return False


def download_modelscope(model_key: str):
    """通过 ModelScope (阿里源) 下载"""
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("请安装 modelscope: pip install modelscope")
        return False

    model = MODELS[model_key]
    print(f"\n下载 {model['name']} from ModelScope...")
    try:
        snapshot_download(
            model["repo"],
            cache_dir=str(MODEL_DIR),
            allow_patterns=f"*{model['file']}*",
        )
        return True
    except Exception as e:
        print(f"ModelScope 下载失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="AI Agent 模型下载工具")
    parser.add_argument(
        "--model", "-m",
        choices=list(MODELS.keys()),
        default="qwen2",
        help="选择模型 (默认: qwen2)"
    )
    parser.add_argument(
        "--source", "-s",
        choices=["hf-mirror", "huggingface", "modelscope"],
        default="hf-mirror",
        help="下载源 (默认: hf-mirror, 国内推荐)"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="列出可用模型"
    )
    args = parser.parse_args()

    if args.list:
        print("\n可用模型:")
        for key, info in MODELS.items():
            size = f"{info['size_gb']} GB"
            print(f"  {key:15s} - {info['name']:35s} ({size})")
        return

    # 下载
    if args.source == "hf-mirror":
        success = download_hf_mirror(args.model)
    elif args.source == "huggingface":
        success = download_huggingface(args.model)
    elif args.source == "modelscope":
        success = download_modelscope(args.model)
    else:
        print(f"未知下载源: {args.source}")
        success = False

    if success:
        model = MODELS[args.model]
        output_path = MODEL_DIR / model["file"]
        print(f"\n  下载完成! 模型文件: {output_path}")
        print(f"  请在 .env 中设置: MODEL_PATH={output_path}")
    else:
        print(f"\n下载失败，请尝试其他下载源或手动下载")
        print(f"  手动下载地址: {MODELS[args.model]['hf_mirror_url']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
