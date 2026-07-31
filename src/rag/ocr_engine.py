"""
OCR 引擎模块

提供多模态文档的光学字符识别 (OCR) 能力，支持:
- Tesseract OCR (轻量，需要安装系统级 Tesseract)
- EasyOCR (纯 Python，自动下载模型，支持 80+ 语言)
- 图片预处理 (灰度化、二值化、对比度增强、去噪、纠偏)
- 批量识别
- 多语言混合识别

技术选型:
- 首选 Tesseract (快速、准确、资源占用小)
- 备选 EasyOCR (无需系统依赖，适合离线部署)
- Pillow (PIL) 用于图片加载与预处理
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


class OCREngine:
    """
    多后端 OCR 引擎

    自动检测可用的 OCR 后端，提供统一的识别接口。

    使用示例:
        engine = OCREngine(backend="tesseract")
        text = engine.extract_text("images/report.png")
        texts = engine.batch_extract(["img1.png", "img2.jpg"])

        # 使用 EasyOCR (无需系统依赖)
        engine = OCREngine(backend="easyocr", languages=["ch_sim", "en"])
        text = engine.extract_text("images/contract.jpg")
    """

    # 支持的图片格式
    SUPPORTED_IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp", ".gif"}

    # 可用的 OCR 后端
    AVAILABLE_BACKENDS = ("tesseract", "easyocr")

    # Tesseract → EasyOCR 语言代码映射
    TESSERACT_TO_EASYOCR_LANG = {
        "chi_sim": "ch_sim",
        "chi_tra": "ch_tra",
        "eng": "en",
        "jpn": "ja",
        "kor": "ko",
        "fra": "fr",
        "deu": "de",
        "spa": "es",
        "ita": "it",
        "por": "pt",
        "rus": "ru",
        "ara": "ar",
        "hin": "hi",
        "vie": "vi",
        "tha": "th",
        "tur": "tr",
        "nld": "nl",
        "pol": "pl",
        "swe": "sv",
        "dan": "da",
        "fin": "fi",
        "nor": "no",
        "ces": "cz",
        "hun": "hu",
        "ron": "ro",
        "ukr": "uk",
        "bul": "bg",
        "hrv": "hr",
        "srp": "sr",
        "slk": "sk",
        "slv": "sl",
        "lit": "lt",
        "lav": "lv",
        "est": "et",
        "ell": "el",
        "heb": "he",
        "ind": "id",
        "msa": "ms",
        "ben": "bn",
        "tam": "ta",
        "tel": "te",
        "kan": "kn",
        "mar": "mr",
        "guj": "gu",
        "pan": "pa",
        "mal": "ml",
    }

    def __init__(
        self,
        backend: Optional[str] = None,
        languages: Optional[List[str]] = None,
        tesseract_cmd: Optional[str] = None,
        dpi: int = 300,
        preprocess: bool = True,
    ):
        """
        初始化 OCR 引擎

        Args:
            backend: OCR 后端 ("tesseract" / "easyocr"), None 则自动检测
            languages: 识别语言列表，如 ["chi_sim", "eng"] 或 ["ch_sim", "en"]
            tesseract_cmd: Tesseract 可执行文件路径
            dpi: 图片处理 DPI
            preprocess: 是否启用图片预处理
        """
        from config.settings import settings

        self.backend = backend or settings.OCR_BACKEND
        self.languages = languages or settings.OCR_LANGUAGES
        self.tesseract_cmd = tesseract_cmd or settings.TESSERACT_CMD
        self.dpi = dpi or settings.OCR_DPI
        self.preprocess = preprocess

        # 后端初始化状态
        self._tesseract_available = False
        self._easyocr_available = False
        self._easyocr_reader = None

        # 检测可用性
        self._init_backend()

        logger.info(
            f"OCR 引擎初始化 | 后端: {self.backend} | "
            f"语言: {self.languages} | 预处理: {self.preprocess}"
        )

    # ============================================
    # 后端检测与初始化
    # ============================================

    def _init_backend(self):
        """检测并初始化 OCR 后端"""
        if self.backend == "tesseract":
            self._init_tesseract()
            if not self._tesseract_available:
                logger.warning("Tesseract 不可用，回退到 EasyOCR")
                self.backend = "easyocr"
                self._init_easyocr()
        elif self.backend == "easyocr":
            self._init_easyocr()
            if not self._easyocr_available:
                logger.warning("EasyOCR 不可用，回退到 Tesseract")
                self.backend = "tesseract"
                self._init_tesseract()
        else:
            raise ValueError(
                f"不支持的 OCR 后端: {self.backend}。"
                f"可选: {self.AVAILABLE_BACKENDS}"
            )

        if not self._tesseract_available and not self._easyocr_available:
            logger.warning(
                "⚠ 所有 OCR 后端均不可用。请安装:\n"
                "  Tesseract: https://github.com/tesseract-ocr/tesseract\n"
                "  EasyOCR:   pip install easyocr"
            )

    def _init_tesseract(self):
        """初始化 Tesseract 后端"""
        try:
            import pytesseract

            # 配置 Tesseract 路径（Windows 下需要手动指定）
            if self.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            elif os.name == "nt":
                # Windows 常见安装路径
                common_paths = [
                    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                    os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
                ]
                for path in common_paths:
                    if os.path.exists(path):
                        pytesseract.pytesseract.tesseract_cmd = path
                        break

            # 验证 Tesseract 是否可用
            version = pytesseract.get_tesseract_version()
            self._tesseract_available = True
            logger.info(f"✅ Tesseract OCR 可用 (v{version})")

        except ImportError:
            logger.debug("pytesseract 未安装: pip install pytesseract")
        except Exception as e:
            logger.debug(f"Tesseract 不可用: {e}")

    def _init_easyocr(self):
        """初始化 EasyOCR 后端（延迟加载，首次使用时才下载模型）"""
        try:
            import easyocr
            self._easyocr_available = True
            logger.info("✅ EasyOCR 可用 (延迟加载)")
        except ImportError:
            logger.debug("easyocr 未安装: pip install easyocr")
        except Exception as e:
            logger.debug(f"EasyOCR 不可用: {e}")

    def _get_easyocr_reader(self):
        """延迟创建 EasyOCR reader（首次调用时才下载模型）"""
        if self._easyocr_reader is None and self._easyocr_available:
            try:
                import easyocr

                # 转换语言代码格式 (Tesseract 风格 → EasyOCR 风格)
                # Tesseract: chi_sim+eng  →  EasyOCR: ['ch_sim', 'en']
                easyocr_langs = []
                for lang in (self.languages or ["eng"]):
                    mapped = self.TESSERACT_TO_EASYOCR_LANG.get(lang, lang)
                    easyocr_langs.append(mapped)

                # 去重并保持顺序
                seen = set()
                easyocr_langs = [l for l in easyocr_langs if not (l in seen or seen.add(l))]

                logger.info(f"加载 EasyOCR 模型 (语言: {easyocr_langs})...")
                self._easyocr_reader = easyocr.Reader(
                    easyocr_langs,
                    gpu=False,  # CPU 模式，避免 GPU 依赖
                    verbose=False,
                )
                logger.info("✅ EasyOCR 模型加载完成")
            except Exception as e:
                logger.error(f"EasyOCR 模型加载失败: {e}")
                self._easyocr_available = False
        return self._easyocr_reader

    # ============================================
    # 主接口: 文字提取
    # ============================================

    def extract_text(self, image_path: str) -> str:
        """
        从单张图片中提取文字

        Args:
            image_path: 图片文件路径

        Returns:
            识别出的文字内容

        Raises:
            FileNotFoundError: 图片文件不存在
            ValueError: 不支持的文件格式
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_IMAGE_FORMATS:
            raise ValueError(
                f"不支持的图片格式: {ext}。"
                f"支持的格式: {self.SUPPORTED_IMAGE_FORMATS}"
            )

        logger.info(f"🔍 OCR 识别: {path.name}")

        # 预处理
        if self.preprocess:
            image = self._preprocess_image(str(path))
        else:
            from PIL import Image
            image = Image.open(str(path))

        # 根据后端执行识别
        if self.backend == "tesseract" and self._tesseract_available:
            text = self._ocr_tesseract(image)
        elif self.backend == "easyocr" and self._easyocr_available:
            text = self._ocr_easyocr(image)
        else:
            raise RuntimeError(
                "没有可用的 OCR 后端。请安装 Tesseract 或 EasyOCR:\n"
                "  Tesseract: https://github.com/tesseract-ocr/tesseract\n"
                "  EasyOCR:   pip install easyocr"
            )

        if text:
            logger.info(f"  ✅ 识别: {len(text)} 个字符")
        else:
            logger.warning(f"  ⚠ 未能识别文字内容")

        return text.strip()

    def batch_extract(self, image_paths: List[str]) -> List[Tuple[str, str]]:
        """
        批量提取图片文字

        Args:
            image_paths: 图片文件路径列表

        Returns:
            [(文件路径, 识别文字), ...] 列表
        """
        results = []
        for path in image_paths:
            try:
                text = self.extract_text(path)
                results.append((path, text))
            except Exception as e:
                logger.warning(f"跳过 {path}: {e}")
                results.append((path, ""))
        return results

    def extract_from_pdf_page(
        self,
        pdf_path: str,
        page_number: int,
    ) -> str:
        """
        对 PDF 指定页面进行 OCR（用于扫描版 PDF）

        使用 PyMuPDF (fitz) 将页面渲染为图片后用 OCR 识别。

        Args:
            pdf_path: PDF 文件路径
            page_number: 页码 (从 0 开始)

        Returns:
            识别出的文字内容
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("请安装 PyMuPDF: pip install PyMuPDF")

        doc = fitz.open(pdf_path)
        try:
            if page_number < 0 or page_number >= len(doc):
                raise ValueError(
                    f"页码 {page_number} 超出范围 (共 {len(doc)} 页)"
                )

            page = doc[page_number]
            # 渲染页面为图片 (DPI 越高，识别越准确)
            mat = fitz.Matrix(self.dpi / 72, self.dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")

            # 保存为临时 PIL Image
            from PIL import Image
            import io
            image = Image.open(io.BytesIO(img_bytes))

            if self.backend == "tesseract" and self._tesseract_available:
                return self._ocr_tesseract(image)
            elif self.backend == "easyocr" and self._easyocr_available:
                return self._ocr_easyocr(image)
            else:
                raise RuntimeError("没有可用的 OCR 后端")
        finally:
            doc.close()

    # ============================================
    # OCR 后端实现
    # ============================================

    def _ocr_tesseract(self, image) -> str:
        """
        使用 Tesseract 进行 OCR 识别

        Args:
            image: PIL Image 对象

        Returns:
            识别文字
        """
        import pytesseract

        # 合并语言列表为 Tesseract 格式: "chi_sim+eng"
        lang_str = "+".join(self.languages) if self.languages else "eng"

        try:
            # 配置参数: PSM (页面分割模式), OEM (引擎模式)
            config = (
                "--psm 3"     # 自动页面分割 (默认)
                " --oem 3"     # LSTM + Legacy 引擎
            )
            text = pytesseract.image_to_string(
                image,
                lang=lang_str,
                config=config,
            )
            return text
        except Exception as e:
            logger.error(f"Tesseract OCR 失败: {e}")
            raise

    def _ocr_easyocr(self, image) -> str:
        """
        使用 EasyOCR 进行 OCR 识别

        Args:
            image: PIL Image 对象

        Returns:
            识别文字
        """
        import numpy as np

        reader = self._get_easyocr_reader()
        if reader is None:
            raise RuntimeError("EasyOCR 模型加载失败")

        # 转换 PIL Image → numpy array
        img_array = np.array(image)

        try:
            results = reader.readtext(img_array, detail=0)  # detail=0 只返回文字
            text = "\n".join(results)
            return text
        except Exception as e:
            logger.error(f"EasyOCR 失败: {e}")
            raise

    # ============================================
    # 图片预处理
    # ============================================

    def _preprocess_image(self, image_path: str):
        """
        图片预处理流水线

        提升 OCR 识别准确率:
        1. 转换为灰度图
        2. 对比度增强 (CLAHE)
        3. 自适应二值化
        4. 降噪
        5. 锐化

        Args:
            image_path: 图片文件路径

        Returns:
            预处理后的 PIL Image
        """
        from PIL import Image, ImageFilter, ImageEnhance
        import numpy as np

        image = Image.open(image_path)

        # 1. 转灰度
        if image.mode != "L":
            image = image.convert("L")

        # 2. 对比度增强 (CLAHE 效果的最简近似: 拉伸直方图)
        try:
            img_array = np.array(image)
            p2, p98 = np.percentile(img_array, (2, 98))
            if p98 > p2:
                img_array = np.clip((img_array - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
            image = Image.fromarray(img_array)
        except Exception:
            pass  # 如果增强失败，使用原图

        # 3. 降噪 (轻微模糊)
        try:
            image = image.filter(ImageFilter.MedianFilter(3))
        except Exception:
            pass

        # 4. 锐化
        try:
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.5)
        except Exception:
            pass

        return image

    # ============================================
    # 工具方法
    # ============================================

    @property
    def is_available(self) -> bool:
        """是否至少有一个 OCR 后端可用"""
        return self._tesseract_available or self._easyocr_available

    @property
    def status(self) -> dict:
        """获取 OCR 引擎状态"""
        return {
            "backend": self.backend,
            "tesseract_available": self._tesseract_available,
            "easyocr_available": self._easyocr_available,
            "languages": self.languages,
            "preprocessing": self.preprocess,
            "dpi": self.dpi,
        }

    def print_status(self):
        """打印 OCR 引擎状态"""
        s = self.status
        print("\n" + "=" * 50)
        print("  OCR 引擎状态")
        print("=" * 50)
        print(f"  当前后端:   {s['backend']}")
        print(f"  Tesseract:  {'[OK] 可用' if s['tesseract_available'] else '[X] 不可用'}")
        print(f"  EasyOCR:    {'[OK] 可用' if s['easyocr_available'] else '[X] 不可用'}")
        print(f"  识别语言:   {s['languages']}")
        print(f"  预处理:     {'开' if s['preprocessing'] else '关'}")
        print(f"  渲染 DPI:   {s['dpi']}")
        print("=" * 50 + "\n")

    @staticmethod
    def check_system_tesseract() -> Optional[str]:
        """检测系统中是否安装了 Tesseract"""
        try:
            import pytesseract
            version = pytesseract.get_tesseract_version()
            return str(version)
        except Exception:
            return None


__all__ = ["OCREngine"]
