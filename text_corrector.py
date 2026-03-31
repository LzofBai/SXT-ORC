#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OCR 文本校正器 - 基于规则和词典的后处理模块
用于提高手写数字和特定格式文本的识别准确率
"""

import re
from typing import List, Dict, Optional, Pattern
from difflib import SequenceMatcher


class TextCorrector:
    """
    文本校正引擎
    
    功能：
    1. 字符混淆纠正（如 O->0, l->1）
    2. 模式匹配纠正（如电话号码、日期格式）
    3. 词典匹配纠正（基于自定义词典）
    """
    
    def __init__(self):
        # 常见字符混淆映射（OCR错误 -> 正确字符）
        self.char_confusion_map = {
            # 数字类混淆
            'O': '0',  # 字母O -> 数字0
            'o': '0',
            'Q': '0',
            'I': '1',  # 字母I -> 数字1
            'l': '1',  # 小写L -> 数字1
            'i': '1',
            '|': '1',
            '/': '1',
            'Z': '2',  # 字母Z -> 数字2
            'z': '2',
            'S': '5',  # 字母S -> 数字5
            's': '5',
            'b': '6',
            'B': '8',
            'g': '9',
            'q': '9',
        }
        
        # 预定义的正则模式（用于格式验证和提取）
        self.patterns = {
            'phone': re.compile(r'^(\+?86)?[-\s]?1[3-9]\d{9}$'),
            'date': re.compile(r'^\d{4}[-/]\d{2}[-/]\d{2}$'),
            'number_sequence': re.compile(r'^\d{3,}$'),  # 3位以上数字序列
        }
        
        # 用户自定义词典
        self.custom_dict: List[str] = []
        
    def add_to_dictionary(self, words: List[str]):
        """添加词汇到自定义词典"""
        self.custom_dict.extend(words)
        
    def correct(self, text: str, context: str = "general") -> Dict:
        """
        对文本进行校正
        
        Args:
            text: OCR识别的原始文本
            context: 上下文类型（"number", "phone", "general"等）
            
        Returns:
            {
                "original": 原始文本,
                "corrected": 校正后文本,
                "confidence": 校正置信度,
                "method": 使用的校正方法,
                "changes": 变更详情列表
            }
        """
        if not text:
            return self._create_result(text, text, 1.0, "empty", [])
            
        changes = []
        
        # 步骤1：基础字符清理（去除空格）
        cleaned = text.replace(' ', '').strip()
        if cleaned != text:
            changes.append(f"去除空格: '{text}' -> '{cleaned}'")
            
        # 步骤2：根据上下文选择校正策略
        if context == "number" or self._looks_like_numbers(cleaned):
            corrected, change_list = self._correct_as_numbers(cleaned)
            changes.extend(change_list)
            method = "number_correction"
            confidence = self._calculate_confidence(len(changes), len(cleaned))
        else:
            corrected = cleaned
            method = "basic_clean"
            confidence = 0.8
            
        # 步骤3：词典匹配（如果有自定义词典）
        if self.custom_dict:
            dict_match = self._find_best_dict_match(corrected)
            if dict_match['similarity'] > 0.8:
                if dict_match['word'] != corrected:
                    changes.append(f"词典匹配: '{corrected}' -> '{dict_match['word']}' (相似度:{dict_match['similarity']:.2f})")
                    corrected = dict_match['word']
                    method = "dictionary_match"
                    confidence = dict_match['similarity']
                    
        return self._create_result(text, corrected, confidence, method, changes)
    
    def _looks_like_numbers(self, text: str) -> bool:
        """判断文本是否看起来像数字序列"""
        # 如果超过70%是数字或数字混淆字符，认为是数字
        number_like_chars = set('0123456789OIl|/ZzSs')
        if not text:
            return False
        count = sum(1 for c in text if c in number_like_chars)
        return count / len(text) > 0.7
    
    def _correct_as_numbers(self, text: str) -> tuple:
        """
        按数字序列进行校正
        将字母混淆字符替换为对应的数字
        """
        corrected = []
        changes = []
        
        for char in text:
            if char in self.char_confusion_map:
                new_char = self.char_confusion_map[char]
                changes.append(f"字符纠正: '{char}' -> '{new_char}'")
                corrected.append(new_char)
            else:
                corrected.append(char)
                
        return ''.join(corrected), changes
    
    def _find_best_dict_match(self, text: str) -> Dict:
        """在词典中找到最相似的词汇"""
        best_match = {"word": text, "similarity": 0.0}
        
        for word in self.custom_dict:
            similarity = SequenceMatcher(None, text.lower(), word.lower()).ratio()
            if similarity > best_match["similarity"]:
                best_match = {"word": word, "similarity": similarity}
                
        return best_match
    
    def _calculate_confidence(self, change_count: int, text_length: int) -> float:
        """计算校正置信度"""
        if text_length == 0:
            return 1.0
        # 修改越多，置信度越低
        error_rate = change_count / text_length
        confidence = max(0.5, 1.0 - error_rate * 0.5)
        return round(confidence, 2)
    
    def _create_result(self, original: str, corrected: str, 
                       confidence: float, method: str, changes: List[str]) -> Dict:
        """创建标准化结果"""
        return {
            "original": original,
            "corrected": corrected,
            "is_changed": original != corrected,
            "confidence": confidence,
            "method": method,
            "changes": changes
        }


class HandwritingNumberCorrector(TextCorrector):
    """
    专门针对手写数字的校正器
    
    适用于：
    - 手写编号识别
    - 表格数字填写
    - 测量数据记录
    """
    
    def __init__(self, number_format: Optional[str] = None):
        """
        Args:
            number_format: 预期的数字格式，如 "####" 表示4位数字
        """
        super().__init__()
        self.number_format = number_format
        
        # 手写数字特有的混淆（基于常见书写习惯）
        self.handwriting_confusion = {
            'D': '0',   # 封闭的D像0
            ')': '0',
            '[': '1',
            ']': '1',
            'J': '1',
            '?': '2',   # 潦草的2
            '"': '11',  # 双引号像两个1
            "'": '1',
            'E': '3',   # 镜像3
            'A': '4',
            'H': '4',   # 带横杠的4
            '&': '8',
            'a': '9',
        }
        
        # 合并到主映射
        self.char_confusion_map.update(self.handwriting_confusion)
    
    def correct_sequence(self, texts: List[str]) -> List[Dict]:
        """
        批量校正多个文本（如识别出的多个数字区域）
        
        适用于：表格中的一列数字
        """
        results = []
        for text in texts:
            result = self.correct(text, context="number")
            results.append(result)
        return results
    
    def validate_format(self, text: str) -> Dict:
        """
        验证文本是否符合预期的数字格式
        
        例如：预期4位数字，输入 "123" -> 提示可能漏识别
        """
        if not self.number_format:
            return {"valid": True, "message": "无格式要求"}
            
        expected_length = len(self.number_format)
        actual_length = len(text)
        
        issues = []
        
        if actual_length < expected_length:
            issues.append(f"位数不足: 预期{expected_length}位, 实际{actual_length}位")
        elif actual_length > expected_length:
            issues.append(f"位数过多: 预期{expected_length}位, 实际{actual_length}位")
            
        # 检查是否全是数字
        if not text.isdigit():
            issues.append("包含非数字字符")
            
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "expected_format": self.number_format
        }


# ============================================================================
# 便捷函数
# ============================================================================

def quick_correct(text: str, is_number: bool = True) -> str:
    """
    快速校正函数
    
    示例:
        >>> quick_correct("l23")  # 返回 "123"
        >>> quick_correct("O56")  # 返回 "056"
    """
    corrector = TextCorrector()
    result = corrector.correct(text, context="number" if is_number else "general")
    return result["corrected"]


# ============================================================================
# 测试示例
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("OCR 文本校正器测试")
    print("=" * 60)
    
    # 测试1：基础数字校正
    print("\n【测试1：手写数字校正】")
    corrector = HandwritingNumberCorrector()
    test_cases = [
        "O123",      # 0被识别为O
        "l23",       # 1被识别为l
        "12/4",      # 4被识别为/
        "S678",      # 5被识别为S
        "12 34",     # 带空格
    ]
    
    for text in test_cases:
        result = corrector.correct(text)
        print(f"  输入: '{result['original']}' -> 输出: '{result['corrected']}'")
        print(f"       方法: {result['method']}, 置信度: {result['confidence']}")
        if result['changes']:
            print(f"       变更: {', '.join(result['changes'][:2])}")
    
    # 测试2：使用自定义词典
    print("\n【测试2：自定义词典匹配】")
    corrector.add_to_dictionary(["2024001", "2024002", "2024003"])
    result = corrector.correct("2O24OO1")  # 类似词典中的词汇
    print(f"  输入: '2O24OO1' -> 输出: '{result['corrected']}'")
    print(f"       匹配方法: {result['method']}")
    
    # 测试3：格式验证
    print("\n【测试3：格式验证】")
    corrector = HandwritingNumberCorrector(number_format="####")
    test = corrector.correct("123")
    validation = corrector.validate_format(test['corrected'])
    print(f"  输入 '123' -> 验证结果: {validation}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
