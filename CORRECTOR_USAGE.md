# OCR 文本校正器使用指南

本项目新增了 `text_corrector.py` 模块，用于后处理 OCR 识别结果，**特别针对手写数字识别准确率进行优化**。

---

## 功能特点

| 功能 | 说明 |
|------|------|
| **字符混淆纠正** | 自动将 `O`→`0`, `l`→`1`, `S`→`5` 等 |
| **空格去除** | 自动去除数字中的空格 |
| **词典匹配** | 支持自定义词典，匹配最接近的词汇 |
| **格式验证** | 验证数字位数是否符合预期 |
| **批量处理** | 支持表格整列数据的批量校正 |

---

## 快速开始

### 1. 独立使用校正器

```python
from text_corrector import HandwritingNumberCorrector

# 创建校正器
corrector = HandwritingNumberCorrector()

# 单条校正
result = corrector.correct("O123", context="number")
print(result['corrected'])  # 输出: 0123

# 批量校正
texts = ["l23", "O45", "S678"]
results = corrector.correct_sequence(texts)
for r in results:
    print(f"{r['original']} -> {r['corrected']}")
```

### 2. 集成到 FontRecognizer

```python
from font_recognizer import FontRecognizer
from text_corrector import HandwritingNumberCorrector

# 创建识别器
recognizer = FontRecognizer()

# 创建校正器
corrector = HandwritingNumberCorrector(number_format="####")

# 添加自定义词典（如样本编号）
corrector.add_to_dictionary(["2024001", "2024002"])

# 注入校正器
recognizer.set_text_corrector(corrector)

# 正常识别，校正会自动应用
result = recognizer.recognize("image.jpg")
```

---

## 支持的混淆字符映射

### 数字类混淆

| 错误字符 | 纠正为 | 常见原因 |
|----------|--------|----------|
| `O`, `o`, `Q` | `0` | 字母O与数字0混淆 |
| `I`, `l`, `\|`, `/` | `1` | 字母I、小写L与数字1混淆 |
| `Z`, `z` | `2` | 字母Z与手写2混淆 |
| `S`, `s` | `5` | 字母S与数字5混淆 |
| `b` | `6` | 字母b与数字6混淆 |
| `B` | `8` | 字母B与数字8混淆 |
| `g`, `q` | `9` | 字母g/q与数字9混淆 |

### 手写体特有多音字

| 错误字符 | 纠正为 | 常见原因 |
|----------|--------|----------|
| `D`, `)` | `0` | 封闭圆圈 |
| `[`, `]`, `J` | `1` | 竖线形状 |
| `?` | `2` | 潦草的2 |
| `"` | `11` | 双引号像两个1 |
| `E` | `3` | 镜像3 |
| `H` | `4` | 带横杠的4 |

---

## 输出结果格式

校正后的结果会包含在 JSON 输出的 `metadata.text_correction` 字段中：

```json
{
  "text_content": "0123",
  "metadata": {
    "text_correction": {
      "original": "O123",
      "corrected": "0123",
      "is_changed": true,
      "confidence": 0.88,
      "method": "number_correction",
      "changes": [
        "字符纠正: 'O' -> '0'"
      ]
    }
  }
}
```

---

## 使用场景示例

### 场景1：手写编号识别

```python
# 预期4位编号
corrector = HandwritingNumberCorrector(number_format="####")
result = corrector.correct("l234")
# 结果: "1234"

# 验证格式
validation = corrector.validate_format("123")
# 结果: {"valid": false, "issues": ["位数不足: 预期4位, 实际3位"]}
```

### 场景2：表格数据列

```python
# 表格中的一列测量值
column_data = ["l23", "O45", "S67", "89/"]
results = corrector.correct_sequence(column_data)
# 结果: ["123", "045", "567", "891"]
```

### 场景3：带前缀的编号

```python
corrector = TextCorrector()
corrector.add_to_dictionary(["HY2024001", "HY2024002"])

result = corrector.correct("HY2O24OO1")
# 结果: "HY2024001"（先字符纠正，再词典匹配）
```

---

## 运行演示

```bash
# 运行完整演示
python demo_corrector.py

# 测试校正器
python text_corrector.py
```

---

## 扩展开发

如需支持更多混淆字符或自定义纠正规则，可以继承 `TextCorrector` 类：

```python
class CustomCorrector(TextCorrector):
    def __init__(self):
        super().__init__()
        # 添加自定义映射
        self.char_confusion_map['$'] = '5'
        self.char_confusion_map['@'] = '0'
```

---

## 注意事项

1. **校正顺序**：先进行字符级纠正，再进行词典匹配
2. **置信度计算**：修改越多，置信度越低
3. **词典优先级**：词典匹配会覆盖字符纠正结果（如果相似度>0.8）
4. **性能影响**：启用校正器会增加约 5-10% 的处理时间
