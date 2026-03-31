#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
手写数字校正演示脚本

演示如何使用 TextCorrector 提高手写数字识别准确率
"""

import os
import json
from font_recognizer import FontRecognizer
from text_corrector import HandwritingNumberCorrector, TextCorrector


def demo_basic_correction():
    """演示基础校正功能"""
    print("=" * 60)
    print("演示1：基础数字校正")
    print("=" * 60)
    
    # 创建校正器（预期4位数字格式）
    corrector = HandwritingNumberCorrector(number_format="####")
    
    # 模拟OCR识别结果（包含常见错误）
    ocr_results = [
        "O123",     # 0被识别为O
        "l456",     # 1被识别为l
        "78/9",     # 4被识别为/
        "12 34",    # 包含空格
        "S567",     # 5被识别为S
    ]
    
    print("\n模拟OCR识别结果校正：")
    print("-" * 50)
    
    for original in ocr_results:
        result = corrector.correct(original, context="number")
        status = "[已校正]" if result['is_changed'] else "[无变化]"
        print(f"  {original:10} -> {result['corrected']:10} {status}")
        if result['changes']:
            for change in result['changes'][:1]:  # 只显示第一个变更
                print(f"             ({change})")


def demo_with_recognizer():
    """演示与 FontRecognizer 集成使用"""
    print("\n" + "=" * 60)
    print("演示2：与 FontRecognizer 集成")
    print("=" * 60)
    
    # 检查测试图片是否存在
    test_image = "03da117822d722aa5b7b958b1c2598ce.jpg"
    if not os.path.exists(test_image):
        print(f"测试图片不存在: {test_image}")
        print("跳过此演示，请先运行主程序生成识别结果")
        return
    
    # 创建识别器（使用备用模式以快速演示）
    print("\n初始化识别器...")
    recognizer = FontRecognizer(use_fallback=True)
    
    # 创建并设置校正器
    print("配置手写数字校正器...")
    corrector = HandwritingNumberCorrector()
    
    # 添加自定义词典（如常见的测量值）
    corrector.add_to_dictionary(["120", "411", "1245", "3241"])
    
    # 注入校正器
    recognizer.set_text_corrector(corrector)
    
    # 处理图片
    print(f"\n处理图片: {test_image}")
    print("-" * 50)
    
    result = recognizer.recognize(test_image)
    
    # 显示部分校正结果
    print("\n校正示例（前5个区域）：")
    for region in result['text_regions'][:5]:
        text = region['text_content']
        correction_info = region['metadata'].get('text_correction')
        
        if correction_info and correction_info['is_changed']:
            print(f"  区域 {region['region_id']}:")
            print(f"    原始: '{correction_info['original']}'")
            print(f"    校正: '{correction_info['corrected']}'")
            print(f"    置信: {correction_info['confidence']}")
        else:
            print(f"  区域 {region['region_id']}: '{text}' (无需校正)")


def demo_batch_correction():
    """演示批量校正"""
    print("\n" + "=" * 60)
    print("演示3：批量校正（适合表格数据）")
    print("=" * 60)
    
    # 模拟表格中的一列数字
    column_data = [
        "l23",      # 应为 123
        "O45",      # 应为 045
        "67/",      # 应为 674
        "89S",      # 应为 895
    ]
    
    corrector = HandwritingNumberCorrector()
    results = corrector.correct_sequence(column_data)
    
    print("\n表格列数据校正：")
    print("-" * 50)
    print(f"  {'原始值':<15} {'校正值':<15} {'状态':<10}")
    print("-" * 50)
    
    for i, result in enumerate(results):
        status = "[已校正]" if result['is_changed'] else "[-]"
        print(f"  {result['original']:<15} {result['corrected']:<15} {status:<10}")


def demo_dict_correction():
    """演示词典匹配校正"""
    print("\n" + "=" * 60)
    print("演示4：词典匹配校正")
    print("=" * 60)
    
    corrector = TextCorrector()
    
    # 添加专业词汇词典
    sample_ids = ["HY2024001", "HY2024002", "HY2024003", "HY2024004"]
    corrector.add_to_dictionary(sample_ids)
    
    # 模拟识别错误的样本编号
    test_inputs = [
        "HY2O24OO1",   # O和0混淆
        "HY2O24OO2",   # O和0混淆
        "HY2024OO3",   # 部分正确
    ]
    
    print("\n样本编号校正（带词典）：")
    print("-" * 50)
    
    for text in test_inputs:
        result = corrector.correct(text)
        match_info = "匹配词典" if result['method'] == 'dictionary_match' else "仅字符纠正"
        print(f"  '{result['original']}' -> '{result['corrected']}' ({match_info})")


def export_corrected_result():
    """演示导出校正后的完整结果"""
    print("\n" + "=" * 60)
    print("演示5：导出校正结果")
    print("=" * 60)
    
    # 模拟一个简单的识别结果校正
    corrector = HandwritingNumberCorrector()
    
    sample_regions = [
        {"id": "R001", "text": "O123", "bbox": {"x": 100, "y": 200}},
        {"id": "R002", "text": "l456", "bbox": {"x": 150, "y": 250}},
        {"id": "R003", "text": "正常文本", "bbox": {"x": 200, "y": 300}},
    ]
    
    print("\n原始 vs 校正后：")
    print("-" * 50)
    
    corrected_regions = []
    for region in sample_regions:
        result = corrector.correct(region["text"], context="number")
        corrected_region = {
            **region,
            "original_text": result["original"],
            "corrected_text": result["corrected"],
            "correction_confidence": result["confidence"],
            "correction_method": result["method"]
        }
        corrected_regions.append(corrected_region)
        
        change_mark = "[改]" if result["is_changed"] else "[-]"
        print(f"  {region['id']}: '{result['original']}' -> '{result['corrected']}' {change_mark}")
    
    # 保存到文件
    output_path = "testoutput/corrected_sample.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(corrected_regions, f, ensure_ascii=False, indent=2)
    
    print(f"\n校正结果已保存到: {output_path}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("手写数字文本校正演示")
    print("=" * 60)
    print("\n本演示展示如何使用 TextCorrector 提高OCR识别准确率")
    print("特别适用于：手写编号、测量数据、表格填写等场景\n")
    
    try:
        # 运行所有演示
        demo_basic_correction()
        demo_batch_correction()
        demo_dict_correction()
        demo_with_recognizer()
        export_corrected_result()
        
        print("\n" + "=" * 60)
        print("所有演示完成！")
        print("=" * 60)
        print("\n使用建议：")
        print("1. 对于手写数字，使用 HandwritingNumberCorrector")
        print("2. 对于特定领域，使用 add_to_dictionary() 添加专业词汇")
        print("3. 集成到 FontRecognizer 后，校正信息会自动包含在结果中")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n演示出错: {e}")
        import traceback
        traceback.print_exc()
