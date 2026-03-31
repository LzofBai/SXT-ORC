# SXT-ORC - OCR 字体识别系统

一款专业的 OCR 字体分析工具，能够自动识别图片或 PDF 文档中的文字内容，区分**手写体**与**打印体**，并对字体进行细分类别分析。

## 功能特点

- **文字检测与识别**：支持 JPG、PNG、BMP、TIFF 等多种图片格式，以及 PDF 文档
- **手写体/打印体分类**：基于多维度特征分析，自动判断文本为手写体（HANDWRITING）或打印体（PRINT）
- **中文字体细分**：
  - 手写体：楷书、行书、草书、隶书、篆书、手写印刷体、艺术手写体
  - 打印体：宋体、黑体、楷体、仿宋、圆体、等线体、美术体
- **西文字体识别**：衬线体、无衬线体、等宽字体
- **OCR 文本校正**：内置手写数字校正器，自动纠正常见 OCR 错误（如 `O`→`0`、`l`→`1`）
- **结构化输出**：符合 JSON Schema 规范的标准化结果，包含置信度评分

## 特征分析维度

| 特征指标 | 说明 |
|---------|------|
| 笔画规律性 | 打印体笔画更规则，手写体变化更大 |
| 间距一致性 | 打印体字符间距更均匀 |
| 对齐分数 | 打印体通常更水平对齐 |
| 大小一致性 | 打印体字符大小更统一 |
| 笔画粗细变化 | 手写体笔画粗细变化大 |
| 倾斜一致性 | 打印体倾斜角度更一致 |

## 安装

### 依赖安装

```bash
pip install -r requirements.txt
```

### 可选依赖

- **EasyOCR**：提供文字识别能力（首次运行会自动下载模型）
- **PyMuPDF**：提供 PDF 文件处理支持

如不安装可选依赖，系统将自动切换到基于 OpenCV 的备用检测模式。

## 使用方法

### 命令行

```bash
# 处理单张图片
python font_recognizer.py image.jpg

# 处理多张图片
python font_recognizer.py image1.jpg image2.png

# 处理目录下所有图片
python font_recognizer.py ./images/

# 处理 PDF 文件
python font_recognizer.py document.pdf

# 指定 PDF 页码
python font_recognizer.py doc.pdf --pages 1,3-5,8

# 使用备用检测模式（无需下载模型）
python font_recognizer.py image.jpg -f

# 自定义输出目录
python font_recognizer.py image.jpg -o ./output/
```

### 参数说明

| 参数 | 说明 |
|-----|------|
| `-o, --output` | 输出目录路径 |
| `-l, --languages` | OCR 语言列表，逗号分隔（默认：`ch_sim,en`） |
| `-f, --fallback` | 使用备用检测模式（纯 OpenCV，无需网络） |
| `--dpi` | PDF 渲染分辨率（默认：300） |
| `--pages` | PDF 页码选择（如：`1,3-5,8`） |

### Python API

```python
from font_recognizer import FontRecognizer
from text_corrector import HandwritingNumberCorrector

# 创建识别器
recognizer = FontRecognizer()

# （可选）创建并注入文本校正器
corrector = HandwritingNumberCorrector(number_format="####")
corrector.add_to_dictionary(["2024001", "2024002"])
recognizer.set_text_corrector(corrector)

# 识别图片
result = recognizer.recognize("image.jpg")
```

## 输出格式

系统输出标准化 JSON 结果：

```json
{
  "version": "1.0.0",
  "image_info": {
    "width": 1280,
    "height": 2812,
    "format": "jpeg",
    "dpi": 72
  },
  "detection_summary": {
    "total_regions": 50,
    "handwriting_count": 36,
    "print_count": 14,
    "mixed_regions": 0
  },
  "text_regions": [
    {
      "region_id": "R001",
      "text_content": "识别的文字内容",
      "font_classification": {
        "type": "HANDWRITING",
        "primary_family": "楷书",
        "script_type": "中文"
      },
      "confidence_scores": {
        "overall": 0.75,
        "type_detection": 0.80,
        "font_family": 0.65,
        "text_recognition": 0.70
      }
    }
  ]
}
```

## 项目结构

```
SXT-ORC/
├── font_recognizer.py      # 主程序：字体识别与分类
├── text_corrector.py        # 文本校正器：OCR 后处理
├── demo_corrector.py        # 校正器演示脚本
├── validate_json.py         # JSON 输出验证工具
├── requirements.txt         # Python 依赖
├── CORRECTOR_USAGE.md       # 校正器使用指南
├── images_test/             # 测试图片目录
└── testoutput/              # 测试输出目录
```

## 文本校正器

内置的 `TextCorrector` 模块专门用于改善手写数字 OCR 识别准确率：

- 自动纠正常见字符混淆（`O`→`0`、`l`→`1`、`S`→`5` 等）
- 支持自定义词典匹配
- 支持批量校正（适合表格数据）
- 支持数字格式验证

详见 [CORRECTOR_USAGE.md](CORRECTOR_USAGE.md)。

## 技术栈

- **Python 3.x**
- **OpenCV** - 图像处理与特征分析
- **NumPy** - 数值计算
- **Pillow** - 图片信息读取
- **EasyOCR**（可选） - 文字识别引擎
- **PyMuPDF**（可选） - PDF 文件处理

## 开源协议

本项目采用 [MIT License](LICENSE) 开源协议。
