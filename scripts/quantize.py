"""
GGUF 量化工具脚本

使用 llama.cpp 的 convert 工具对模型进行量化。
此脚本需要安装 llama.cpp。

用法:
    python scripts/quantize.py --model ./model.gguf --quant q4_k_m
"""

import argparse
import subprocess
import sys
from pathlib import Path

QUANT_TYPES = ["q2_k", "q3_k_m", "q4_k_m", "q5_k_m", "q8_0"]

QUANT_DESC = {
    "q2_k": "2-bit 量化 - 极致压缩 (~4x), 适合 4GB 内存设备",
    "q3_k_m": "3-bit 量化 (~3.5x), 适合 8GB 内存设备",
    "q4_k_m": "4-bit 量化 (~3x) ★推荐 - 精度与速度最佳平衡",
    "q5_k_m": "5-bit 量化 (~2.5x), 几乎无损, 适合 16GB+ 设备",
    "q8_0": "8-bit 量化 (~2x), 近似无损, 适合 GPU 推理",
}


def main():
    parser = argparse.ArgumentParser(description="GGUF 模型量化工具")
    parser.add_argument("--model", "-m", required=True, help="输入模型路径 (.gguf 或 .safetensors)")
    parser.add_argument("--quant", "-q", default="q4_k_m", choices=QUANT_TYPES, help="量化类型")
    parser.add_argument("--output", "-o", help="输出文件路径")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"错误: 模型文件不存在: {args.model}")
        sys.exit(1)

    output_path = args.output or f"{model_path.stem}-{args.quant}.gguf"

    print(f"模型: {model_path}")
    print(f"量化类型: {args.quant} - {QUANT_DESC.get(args.quant, '')}")
    print(f"输出: {output_path}")
    print()

    # 检查 llama.cpp 是否安装
    try:
        subprocess.run(["llama-quantize", "--help"], capture_output=True, check=False)
    except FileNotFoundError:
        print("错误: 未找到 llama-quantize 工具")
        print("请安装 llama.cpp: https://github.com/ggerganov/llama.cpp")
        print()
        print("替代方案 - 使用 llama-cpp-python 转换:")
        print("  from llama_cpp import Llama")
        print("  llm = Llama(model_path=str(model_path))")
        print("  # llama-cpp-python 会自动加载 GGUF 模型进行推理, 无需额外转换")
        sys.exit(1)

    print("开始量化...")
    try:
        result = subprocess.run(
            ["llama-quantize", str(model_path), output_path, args.quant],
            check=True,
        )
        print(f"\n✅ 量化完成! 输出文件: {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"量化失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
