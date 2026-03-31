#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OCR字体识别程序 - Font Recognizer
功能：识别图片中的文字，区分手写体与打印体，输出JSON格式结果

作者：Font Recognizer System
版本：1.0.0
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
from PIL import Image

# OCR引擎导入（可能失败）
EASYOCR_AVAILABLE = False
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    pass

# PDF处理引擎导入（可能失败）
PYMUPDF_AVAILABLE = False
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    pass

# ============================================================================
# 常量定义
# ============================================================================

VERSION = "1.0.0"
MODEL_VERSION = "font-detector-v2.1"

# 字体类型定义
FONT_TYPE_HANDWRITING = "HANDWRITING"
FONT_TYPE_PRINT = "PRINT"
FONT_TYPE_MIXED = "MIXED"
FONT_TYPE_UNKNOWN = "UNKNOWN"

# 手写体细分类别
HANDWRITING_FAMILIES = [
    "楷书", "行书", "草书", "隶书", "篆书", "手写印刷体", "艺术手写体"
]

# 打印体细分类别
PRINT_FAMILIES = [
    "宋体", "黑体", "楷体", "仿宋", "圆体", "等线体", "美术体",
    "西文衬线体", "西文无衬线体", "等宽字体"
]


# ============================================================================
# 图像信息提取
# ============================================================================

def get_image_info(image_path: str) -> Dict[str, Any]:
    """
    获取图片基本信息（宽高、格式、DPI）
    
    Args:
        image_path: 图片文件路径
        
    Returns:
        包含图片信息的字典
    """
    with Image.open(image_path) as img:
        width, height = img.size
        
        # 获取格式
        img_format = img.format.lower() if img.format else os.path.splitext(image_path)[1][1:].lower()
        
        # 获取DPI（如果有的话）
        dpi = 72  # 默认DPI
        if 'dpi' in img.info:
            dpi_info = img.info['dpi']
            if isinstance(dpi_info, tuple):
                dpi = int(dpi_info[0])
            else:
                dpi = int(dpi_info)
        
        return {
            "width": width,
            "height": height,
            "format": img_format,
            "dpi": dpi
        }


# ============================================================================
# 字体特征分析
# ============================================================================

class FontFeatureAnalyzer:
    """字体特征分析器 - 用于区分手写体和打印体"""
    
    def __init__(self, image: np.ndarray):
        """
        初始化分析器
        
        Args:
            image: OpenCV格式的图像（BGR）
        """
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
    def analyze_region(self, bbox: List[List[int]]) -> Dict[str, Any]:
        """
        分析指定区域的字体特征
        
        Args:
            bbox: 边界框坐标 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            
        Returns:
            字体特征分析结果
        """
        # 提取ROI区域
        roi, rect = self._extract_roi(bbox)
        if roi is None or roi.size == 0:
            return self._get_default_features()
        
        # 计算各项特征指标
        stroke_regularity = self._analyze_stroke_regularity(roi)
        spacing_consistency = self._analyze_spacing_consistency(roi)
        alignment_score = self._analyze_alignment(bbox)
        size_consistency = self._analyze_size_consistency(roi)
        stroke_width_variance = self._analyze_stroke_width_variance(roi)
        slant_consistency = self._analyze_slant_consistency(roi)
        
        # 综合评估字体类型
        font_type, type_confidence = self._classify_font_type(
            stroke_regularity,
            spacing_consistency,
            alignment_score,
            size_consistency,
            stroke_width_variance,
            slant_consistency
        )
        
        # 推断字体族
        font_family, family_confidence = self._infer_font_family(
            font_type, roi, stroke_regularity, stroke_width_variance
        )
        
        return {
            "type": font_type,
            "type_confidence": type_confidence,
            "family": font_family,
            "family_confidence": family_confidence,
            "features": {
                "stroke_regularity": stroke_regularity,
                "spacing_consistency": spacing_consistency,
                "alignment_score": alignment_score,
                "size_consistency": size_consistency,
                "stroke_width_variance": stroke_width_variance,
                "slant_consistency": slant_consistency
            }
        }
    
    def _extract_roi(self, bbox: List[List[int]]) -> Tuple[Optional[np.ndarray], Optional[Tuple]]:
        """从边界框提取ROI区域"""
        try:
            # 获取边界框的矩形范围
            points = np.array(bbox, dtype=np.float32)
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            
            x_min = max(0, int(np.min(x_coords)))
            x_max = min(self.gray.shape[1], int(np.max(x_coords)))
            y_min = max(0, int(np.min(y_coords)))
            y_max = min(self.gray.shape[0], int(np.max(y_coords)))
            
            if x_max <= x_min or y_max <= y_min:
                return None, None
                
            roi = self.gray[y_min:y_max, x_min:x_max]
            return roi, (x_min, y_min, x_max - x_min, y_max - y_min)
        except Exception:
            return None, None
    
    def _analyze_stroke_regularity(self, roi: np.ndarray) -> float:
        """
        分析笔画规律性
        打印体笔画更规则，手写体变化更大
        """
        try:
            # 二值化
            _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # 计算轮廓
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) == 0:
                return 0.5
            
            # 计算轮廓面积的方差
            areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 5]
            
            if len(areas) < 2:
                return 0.5
            
            # 归一化方差（低方差 = 高规律性 = 打印体）
            mean_area = np.mean(areas)
            if mean_area == 0:
                return 0.5
                
            cv = np.std(areas) / mean_area  # 变异系数
            regularity = max(0, min(1, 1 - cv / 2))  # 转换为0-1分数
            
            return regularity
        except Exception:
            return 0.5
    
    def _analyze_spacing_consistency(self, roi: np.ndarray) -> float:
        """
        分析字符间距一致性
        打印体间距更均匀
        """
        try:
            # 垂直投影
            _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            projection = np.sum(binary, axis=0)
            
            # 找到间隙位置
            threshold = np.max(projection) * 0.1
            gaps = []
            in_gap = False
            gap_start = 0
            
            for i, val in enumerate(projection):
                if val < threshold and not in_gap:
                    in_gap = True
                    gap_start = i
                elif val >= threshold and in_gap:
                    in_gap = False
                    gap_width = i - gap_start
                    if gap_width > 2:
                        gaps.append(gap_width)
            
            if len(gaps) < 2:
                return 0.7
            
            # 计算间隙宽度的变异系数
            mean_gap = np.mean(gaps)
            if mean_gap == 0:
                return 0.7
                
            cv = np.std(gaps) / mean_gap
            consistency = max(0, min(1, 1 - cv / 2))
            
            return consistency
        except Exception:
            return 0.5
    
    def _analyze_alignment(self, bbox: List[List[int]]) -> float:
        """
        分析边界框对齐度
        打印体通常更水平对齐
        """
        try:
            points = np.array(bbox, dtype=np.float32)
            
            # 计算顶边和底边的倾斜角度
            top_angle = np.arctan2(points[1][1] - points[0][1], points[1][0] - points[0][0])
            bottom_angle = np.arctan2(points[2][1] - points[3][1], points[2][0] - points[3][0])
            
            # 转换为度数
            top_deg = abs(np.degrees(top_angle))
            bottom_deg = abs(np.degrees(bottom_angle))
            
            # 计算平均倾斜（越接近0越好）
            avg_slant = (top_deg + bottom_deg) / 2
            
            # 转换为对齐分数（0度 = 1.0, 10度 = 0）
            alignment = max(0, min(1, 1 - avg_slant / 10))
            
            return alignment
        except Exception:
            return 0.5
    
    def _analyze_size_consistency(self, roi: np.ndarray) -> float:
        """
        分析字符大小一致性
        打印体字符大小更统一
        """
        try:
            _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) < 2:
                return 0.7
            
            # 获取每个轮廓的边界框高度
            heights = []
            for c in contours:
                _, _, w, h = cv2.boundingRect(c)
                if h > 3 and w > 2:  # 过滤噪点
                    heights.append(h)
            
            if len(heights) < 2:
                return 0.7
            
            # 计算高度的变异系数
            mean_height = np.mean(heights)
            if mean_height == 0:
                return 0.7
                
            cv = np.std(heights) / mean_height
            consistency = max(0, min(1, 1 - cv))
            
            return consistency
        except Exception:
            return 0.5
    
    def _analyze_stroke_width_variance(self, roi: np.ndarray) -> float:
        """
        分析笔画粗细变化
        手写体笔画粗细变化大，打印体更均匀
        返回值：低 = 均匀（打印体），高 = 变化大（手写体）
        """
        try:
            _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # 使用距离变换估算笔画粗细
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            
            # 获取非零像素的距离值
            stroke_widths = dist_transform[dist_transform > 0]
            
            if len(stroke_widths) < 10:
                return 0.5
            
            # 计算变异系数
            mean_width = np.mean(stroke_widths)
            if mean_width == 0:
                return 0.5
                
            cv = np.std(stroke_widths) / mean_width
            
            # 归一化到0-1（高变化 = 高值）
            variance_score = min(1, cv)
            
            return variance_score
        except Exception:
            return 0.5
    
    def _analyze_slant_consistency(self, roi: np.ndarray) -> float:
        """
        分析字符倾斜角度一致性
        打印体倾斜更一致
        """
        try:
            _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) < 2:
                return 0.7
            
            angles = []
            for c in contours:
                if len(c) >= 5:
                    try:
                        ellipse = cv2.fitEllipse(c)
                        angle = ellipse[2]
                        # 归一化角度到 -45 到 45 度范围
                        if angle > 90:
                            angle = angle - 180
                        angles.append(angle)
                    except Exception:
                        pass
            
            if len(angles) < 2:
                return 0.7
            
            # 计算角度的标准差
            std_angle = np.std(angles)
            
            # 转换为一致性分数（低标准差 = 高一致性）
            consistency = max(0, min(1, 1 - std_angle / 45))
            
            return consistency
        except Exception:
            return 0.5
    
    def _classify_font_type(
        self,
        stroke_regularity: float,
        spacing_consistency: float,
        alignment_score: float,
        size_consistency: float,
        stroke_width_variance: float,
        slant_consistency: float
    ) -> Tuple[str, float]:
        """
        综合各项指标判断字体类型
        
        Returns:
            (字体类型, 置信度)
        """
        # 打印体指标（高值表示打印体特征）
        print_indicators = [
            stroke_regularity,
            spacing_consistency,
            alignment_score,
            size_consistency,
            1 - stroke_width_variance,  # 低笔画变化 = 打印体
            slant_consistency
        ]
        
        # 计算打印体得分
        print_score = np.mean(print_indicators)
        
        # 判断阈值
        if print_score > 0.7:
            return FONT_TYPE_PRINT, min(0.99, print_score)
        elif print_score < 0.4:
            return FONT_TYPE_HANDWRITING, min(0.99, 1 - print_score)
        elif 0.4 <= print_score <= 0.55:
            return FONT_TYPE_HANDWRITING, 0.6 + (0.55 - print_score) * 0.5
        elif 0.55 < print_score <= 0.7:
            return FONT_TYPE_PRINT, 0.6 + (print_score - 0.55) * 0.5
        else:
            return FONT_TYPE_UNKNOWN, 0.5
    
    def _infer_font_family(
        self,
        font_type: str,
        roi: np.ndarray,
        stroke_regularity: float,
        stroke_width_variance: float
    ) -> Tuple[str, float]:
        """
        推断具体字体族
        
        基于笔画特征进行启发式推断
        """
        if font_type == FONT_TYPE_HANDWRITING:
            # 根据笔画变化推断手写体类型
            if stroke_width_variance > 0.6:
                # 笔画变化大 -> 行书或草书
                if stroke_regularity < 0.3:
                    return "草书", 0.55
                else:
                    return "行书", 0.60
            elif stroke_width_variance > 0.3:
                # 中等变化 -> 楷书
                return "楷书", 0.65
            else:
                # 变化小 -> 手写印刷体
                return "手写印刷体", 0.60
                
        elif font_type == FONT_TYPE_PRINT:
            # 根据笔画粗细推断打印体类型
            if stroke_width_variance < 0.2:
                if stroke_regularity > 0.8:
                    return "黑体", 0.65
                else:
                    return "等线体", 0.60
            elif stroke_width_variance < 0.35:
                return "宋体", 0.60
            else:
                return "楷体", 0.55
        
        return "未知", 0.3
    
    def _get_default_features(self) -> Dict[str, Any]:
        """返回默认特征值"""
        return {
            "type": FONT_TYPE_UNKNOWN,
            "type_confidence": 0.3,
            "family": "未知",
            "family_confidence": 0.2,
            "features": {
                "stroke_regularity": 0.5,
                "spacing_consistency": 0.5,
                "alignment_score": 0.5,
                "size_consistency": 0.5,
                "stroke_width_variance": 0.5,
                "slant_consistency": 0.5
            }
        }


# ============================================================================
# OpenCV文字区域检测（备用方案）
# ============================================================================

class OpenCVTextDetector:
    """基于OpenCV的文字区域检测器（不依赖网络模型）"""
    
    def __init__(self, easyocr_reader=None):
        """
        初始化检测器
        
        Args:
            easyocr_reader: 可选的 EasyOCR Reader 实例，用于对检测到的区域进行文字识别
        """
        self.easyocr_reader = easyocr_reader
    
    def detect(self, image: np.ndarray) -> List[Tuple[List[List[int]], str, float]]:
        """
        检测图片中的文字区域
        
        Args:
            image: OpenCV格式的图像（BGR）
            
        Returns:
            列表，每项为 (边界框坐标, 文字内容, 置信度)
            如果提供了 EasyOCR reader，则进行实际文字识别；否则返回占位符
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 使用MSER检测文字区域
        regions = self._detect_with_mser(gray)
        
        # 使用轮廓检测补充
        contour_regions = self._detect_with_contours(gray)
        
        # 合并区域
        all_regions = regions + contour_regions
        
        # 去重和合并重叠区域
        merged_regions = self._merge_overlapping_regions(all_regions, gray.shape)
        
        # 转换为统一格式，并尝试进行文字识别
        results = []
        for bbox in merged_regions:
            x, y, w, h = bbox
            # 构造四点边界框
            points = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
            
            # 尝试使用 EasyOCR 进行文字识别
            text, confidence = self._recognize_region(image, x, y, w, h)
            
            results.append((points, text, confidence))
        
        return results
    
    def _recognize_region(self, image: np.ndarray, x: int, y: int, w: int, h: int) -> Tuple[str, float]:
        """
        对检测到的区域进行文字识别
        
        Args:
            image: 原始图像
            x, y, w, h: 区域坐标和大小
            
        Returns:
            (识别文字, 置信度)
        """
        # 提取区域
        roi = image[y:y+h, x:x+w]
        if roi.size == 0:
            return self._estimate_text_content(roi), 0.5
        
        # 如果有 EasyOCR reader，尝试识别
        if self.easyocr_reader is not None:
            try:
                # EasyOCR 需要 RGB 格式
                if len(roi.shape) == 3:
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                else:
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
                
                # 对单个区域进行识别
                result = self.easyocr_reader.readtext(roi_rgb)
                
                if result:
                    # 合并识别结果
                    texts = []
                    confidences = []
                    for r in result:
                        if len(r) == 3:
                            _, text, conf = r
                            texts.append(text)
                            confidences.append(conf)
                    
                    if texts:
                        combined_text = ' '.join(texts)
                        avg_confidence = sum(confidences) / len(confidences)
                        return combined_text, round(avg_confidence, 2)
                
                # 识别失败，返回占位符
                return self._estimate_text_content(roi), 0.5
                
            except Exception as e:
                # EasyOCR 识别失败，使用占位符
                return self._estimate_text_content(roi), 0.5
        else:
            # 没有 EasyOCR，使用占位符
            return self._estimate_text_content(roi), 0.5
    
    def _detect_with_mser(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """使用MSER检测文字区域"""
        regions = []
        try:
            mser = cv2.MSER.create()
            # 调整参数以更好地检测文字
            mser.setMinArea(50)
            mser.setMaxArea(50000)
            
            detected_regions, _ = mser.detectRegions(gray)
            
            for region in detected_regions:
                x, y, w, h = cv2.boundingRect(region)
                # 过滤太小或太大的区域
                if w > 10 and h > 10 and w < gray.shape[1] * 0.9 and h < gray.shape[0] * 0.3:
                    # 过滤不合理的宽高比
                    aspect_ratio = w / h
                    if 0.1 < aspect_ratio < 20:
                        regions.append((x, y, w, h))
        except Exception:
            pass
        
        return regions
    
    def _detect_with_contours(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """使用轮廓检测文字区域"""
        regions = []
        try:
            # 二值化
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # 膨胀以连接相邻字符
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
            dilated = cv2.dilate(binary, kernel, iterations=1)
            
            # 找轮廓
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                # 过滤条件
                if w > 20 and h > 8 and w < gray.shape[1] * 0.95:
                    area = cv2.contourArea(contour)
                    if area > 100:
                        regions.append((x, y, w, h))
        except Exception:
            pass
        
        return regions
    
    def _merge_overlapping_regions(
        self, 
        regions: List[Tuple[int, int, int, int]], 
        image_shape: Tuple[int, int]
    ) -> List[Tuple[int, int, int, int]]:
        """合并重叠的区域"""
        if not regions:
            return []
        
        # 转换为numpy数组便于处理
        boxes = np.array(regions)
        
        # 按y坐标排序，然后按x坐标
        sorted_indices = np.lexsort((boxes[:, 0], boxes[:, 1]))
        boxes = boxes[sorted_indices]
        
        merged = []
        current_box = list(boxes[0])
        
        for i in range(1, len(boxes)):
            x, y, w, h = boxes[i]
            cx, cy, cw, ch = current_box
            
            # 检查是否重叠或相邻（在同一行）
            if (abs(y - cy) < max(h, ch) * 0.5 and 
                x < cx + cw + 20):  # 相邻阈值
                # 合并
                new_x = min(cx, x)
                new_y = min(cy, y)
                new_w = max(cx + cw, x + w) - new_x
                new_h = max(cy + ch, y + h) - new_y
                current_box = [new_x, new_y, new_w, new_h]
            else:
                merged.append(tuple(current_box))
                current_box = [x, y, w, h]
        
        merged.append(tuple(current_box))
        
        # 过滤太小的区域
        filtered = [b for b in merged if b[2] > 30 and b[3] > 10]
        
        return filtered[:50]  # 限制数量
    
    def _estimate_text_content(self, roi: np.ndarray) -> str:
        """估算区域的文字内容（占位符）"""
        # 由于没有真正的OCR，返回占位符
        # 可以根据区域大小估算可能的字符数
        h, w = roi.shape[:2]
        estimated_chars = max(1, w // 15)  # 假设每个字符约15像素宽
        return f"[检测到约{estimated_chars}个字符]"


# ============================================================================
# OCR识别与字体分类主类
# ============================================================================

class FontRecognizer:
    """字体识别主类"""
    
    def __init__(self, languages: List[str] = None, use_fallback: bool = False):
        """
        初始化字体识别器
        
        Args:
            languages: OCR支持的语言列表，默认['ch_sim', 'en']
            use_fallback: 强制使用备用检测器（不依赖网络）
                          备用模式 = OpenCV区域检测 + EasyOCR文字识别（如果可用）
        """
        if languages is None:
            languages = ['ch_sim', 'en']
        
        self.reader = None
        self.fallback_detector = None
        self.use_easyocr = False
        self.use_fallback = use_fallback
        self.text_corrector = None  # 文本校正器（可选）
        
        if not use_fallback and EASYOCR_AVAILABLE:
            # 正常模式：EasyOCR 区域检测 + EasyOCR 文字识别
            try:
                print("正在初始化OCR引擎（首次运行会下载模型，请耐心等待）...")
                self.reader = easyocr.Reader(languages, gpu=False, verbose=False)
                self.use_easyocr = True
                print("OCR引擎初始化完成！")
            except Exception as e:
                print(f"EasyOCR初始化失败: {e}")
                print("切换到备用检测模式（OpenCV区域检测 + EasyOCR文字识别）...")
                self._init_fallback_detector(languages)
        else:
            # 备用模式：OpenCV 区域检测 + 尝试使用 EasyOCR 文字识别
            if use_fallback:
                print("使用备用检测模式（OpenCV区域检测 + EasyOCR文字识别）...")
            else:
                print("EasyOCR不可用，使用备用检测模式（OpenCV区域检测）...")
            self._init_fallback_detector(languages)
    
    def set_text_corrector(self, corrector):
        """
        设置文本校正器
        
        Args:
            corrector: TextCorrector 实例，用于后处理OCR识别结果
            
        示例:
            from text_corrector import HandwritingNumberCorrector
            
            recognizer = FontRecognizer()
            corrector = HandwritingNumberCorrector(number_format="####")
            recognizer.set_text_corrector(corrector)
        """
        self.text_corrector = corrector
        print(f"已设置文本校正器: {type(corrector).__name__}")
    
    def _init_fallback_detector(self, languages: List[str]):
        """
        初始化备用检测器
        
        尝试初始化 EasyOCR 用于文字识别，即使区域检测使用 OpenCV
        """
        easyocr_reader = None
        
        if EASYOCR_AVAILABLE:
            try:
                print("尝试初始化 EasyOCR 用于文字识别...")
                easyocr_reader = easyocr.Reader(languages, gpu=False, verbose=False)
                print("EasyOCR 文字识别引擎初始化完成！")
            except Exception as e:
                print(f"EasyOCR 初始化失败，将使用占位符: {e}")
        else:
            print("EasyOCR 未安装，文字识别将使用占位符")
        
        self.fallback_detector = OpenCVTextDetector(easyocr_reader=easyocr_reader)
    
    def recognize(self, image_path: str) -> Dict[str, Any]:
        """
        识别图片中的文字并分析字体
        
        Args:
            image_path: 图片文件路径
            
        Returns:
            符合JSON Schema的识别结果
        """
        start_time = datetime.now()
        
        # 验证文件存在
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        # 获取图片信息
        image_info = get_image_info(image_path)
        
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")
        
        # 创建字体特征分析器
        analyzer = FontFeatureAnalyzer(image)
        
        # OCR识别
        print("正在进行文字检测...")
        if self.use_easyocr and self.reader:
            ocr_results = self.reader.readtext(image_path)
        else:
            ocr_results = self.fallback_detector.detect(image)
        print(f"检测到 {len(ocr_results)} 个文本区域")
        
        # 处理识别结果
        text_regions = []
        handwriting_count = 0
        print_count = 0
        mixed_count = 0
        
        for idx, (bbox, text, confidence) in enumerate(ocr_results):
            region_id = f"R{idx + 1:03d}"
            
            # 分析字体特征
            font_analysis = analyzer.analyze_region(bbox)
            
            # 统计字体类型
            if font_analysis["type"] == FONT_TYPE_HANDWRITING:
                handwriting_count += 1
            elif font_analysis["type"] == FONT_TYPE_PRINT:
                print_count += 1
            elif font_analysis["type"] == FONT_TYPE_MIXED:
                mixed_count += 1
            
            # 转换边界框格式
            points = np.array(bbox, dtype=np.float32)
            x_min = int(np.min(points[:, 0]))
            y_min = int(np.min(points[:, 1]))
            x_max = int(np.max(points[:, 0]))
            y_max = int(np.max(points[:, 1]))
            
            bbox_dict = {
                "x": x_min,
                "y": y_min,
                "width": x_max - x_min,
                "height": y_max - y_min
            }
            
            # 判断文字类型
            script_type = self._detect_script_type(text)
            
            # 判断区域类型
            region_type = self._detect_region_type(text, bbox_dict, image_info)
            
            # 应用文本校正器（如果已设置）
            corrected_text_info = None
            if self.text_corrector:
                # 根据字体类型选择合适的上下文
                context = "number" if font_analysis["type"] == FONT_TYPE_HANDWRITING else "general"
                corrected_text_info = self.text_corrector.correct(text, context=context)
                text = corrected_text_info["corrected"]
            
            # 构建区域信息
            region = {
                "region_id": region_id,
                "bbox": bbox_dict,
                "text_content": text,
                "font_classification": {
                    "type": font_analysis["type"],
                    "primary_family": font_analysis["family"],
                    "secondary_family": None,
                    "script_type": script_type,
                    "style_attributes": {
                        "weight": "normal",
                        "slant": "upright",
                        "width": "normal"
                    }
                },
                "confidence_scores": {
                    "overall": round((confidence + font_analysis["type_confidence"]) / 2, 2),
                    "type_detection": round(font_analysis["type_confidence"], 2),
                    "font_family": round(font_analysis["family_confidence"], 2),
                    "text_recognition": round(confidence, 2)
                },
                "metadata": {
                    "region_type": region_type,
                    "language": "zh-CN" if script_type in ["中文", "混合"] else "en-US",
                    "encoding": "UTF-8",
                    "text_correction": corrected_text_info  # 添加校正详情
                }
            }
            
            text_regions.append(region)
        
        # 计算处理时间
        end_time = datetime.now()
        processing_time_ms = int((end_time - start_time).total_seconds() * 1000)
        
        # 构建完整结果
        result = {
            "version": VERSION,
            "image_info": image_info,
            "detection_summary": {
                "total_regions": len(text_regions),
                "handwriting_count": handwriting_count,
                "print_count": print_count,
                "mixed_regions": mixed_count
            },
            "text_regions": text_regions,
            "analysis_metadata": {
                "model_version": MODEL_VERSION,
                "processing_time_ms": processing_time_ms,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "custom_tags": []
            },
            "extensibility": {
                "plugin_hooks": {
                    "pre_processing": None,
                    "post_processing": None,
                    "custom_classifier": None
                },
                "export_formats": ["json", "xml", "csv", "pdf_report"]
            }
        }
        
        return result
    
    def _detect_script_type(self, text: str) -> str:
        """
        检测文字类型（中文/英文/日文/混合）
        """
        chinese_count = 0
        english_count = 0
        
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                chinese_count += 1
            elif char.isascii() and char.isalpha():
                english_count += 1
        
        total = chinese_count + english_count
        if total == 0:
            return "混合"
        
        chinese_ratio = chinese_count / total
        
        if chinese_ratio > 0.8:
            return "中文"
        elif chinese_ratio < 0.2:
            return "英文"
        else:
            return "混合"
    
    def _detect_region_type(
        self,
        text: str,
        bbox: Dict[str, int],
        image_info: Dict[str, Any]
    ) -> str:
        """
        推断区域类型（标题/正文/标注/签名/印章）
        """
        # 基于位置和大小启发式判断
        img_width = image_info["width"]
        img_height = image_info["height"]
        
        # 相对位置
        rel_y = bbox["y"] / img_height
        rel_width = bbox["width"] / img_width
        rel_height = bbox["height"] / img_height
        
        # 顶部大字 -> 标题
        if rel_y < 0.15 and rel_width > 0.3:
            return "标题"
        
        # 底部小区域 -> 签名
        if rel_y > 0.85 and rel_width < 0.3:
            return "签名"
        
        # 很小的区域 -> 标注
        if rel_width < 0.1 and rel_height < 0.05:
            return "标注"
        
        # 默认为正文
        return "正文"


# ============================================================================
# PDF处理器
# ============================================================================

def parse_page_range(page_spec: str, total_pages: int) -> List[int]:
    """
    解析页码范围字符串
    
    Args:
        page_spec: 页码规格字符串，如 "1,3,5" 或 "1-5" 或 "1,3-5,8"
        total_pages: PDF总页数
        
    Returns:
        页码列表（从1开始）
        
    Examples:
        parse_page_range("1,3,5", 10) -> [1, 3, 5]
        parse_page_range("1-5", 10) -> [1, 2, 3, 4, 5]
        parse_page_range("1,3-5,8", 10) -> [1, 3, 4, 5, 8]
    """
    pages = set()
    
    for part in page_spec.split(','):
        part = part.strip()
        if not part:
            continue
        
        if '-' in part:
            # 范围格式: "1-5"
            try:
                start, end = part.split('-', 1)
                start = int(start.strip())
                end = int(end.strip())
                # 确保范围有效
                start = max(1, min(start, total_pages))
                end = max(1, min(end, total_pages))
                if start <= end:
                    pages.update(range(start, end + 1))
            except ValueError:
                continue
        else:
            # 单个页码: "3"
            try:
                page_num = int(part)
                if 1 <= page_num <= total_pages:
                    pages.add(page_num)
            except ValueError:
                continue
    
    return sorted(pages) if pages else list(range(1, total_pages + 1))


class PDFProcessor:
    """
    PDF 文件处理器
    
    将 PDF 每页渲染为图片，然后调用 FontRecognizer 进行字体识别。
    输出结构包含所有页面的识别结果和整体汇总。
    """
    
    def __init__(self, recognizer: FontRecognizer):
        """
        初始化 PDF 处理器
        
        Args:
            recognizer: FontRecognizer 实例，用于处理各页图片
        """
        self.recognizer = recognizer
        
        # 检查 PyMuPDF 是否可用
        if not PYMUPDF_AVAILABLE:
            raise ImportError(
                "PyMuPDF (fitz) 未安装，无法处理 PDF 文件。\n"
                "请运行: pip install PyMuPDF"
            )
    
    def process_pdf(
        self, 
        pdf_path: str, 
        output_dir: str = None,
        dpi: int = 300,
        page_spec: str = None
    ) -> Dict[str, Any]:
        """
        处理 PDF 文件，对每页进行字体识别
        
        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录（用于保存中间图片，可选）
            dpi: 渲染分辨率，默认 300
            page_spec: 页码规格，如 "1,3,5" 或 "1-5"，None 表示全部页面
            
        Returns:
            包含所有页面识别结果的字典
        """
        start_time = datetime.now()
        
        # ==================== 输入验证 ====================
        
        # 验证文件存在
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")
        
        # 获取文件信息
        file_size = os.path.getsize(pdf_path)
        file_name = os.path.basename(pdf_path)
        
        # ==================== 打开 PDF ====================
        
        try:
            pdf_doc = fitz.open(pdf_path)
        except Exception as e:
            # 检查是否加密
            if "encrypted" in str(e).lower() or "password" in str(e).lower():
                raise PermissionError(f"PDF 文件已加密/受保护，无法处理: {pdf_path}")
            raise RuntimeError(f"无法打开 PDF 文件: {pdf_path}\n错误: {e}")
        
        try:
            total_pages = pdf_doc.page_count
            
            # 检查页数
            if total_pages == 0:
                raise ValueError(f"PDF 文件页数为 0: {pdf_path}")
            
            if total_pages > 1000:
                print(f"警告: PDF 页数较多 ({total_pages} 页)，处理可能需要较长时间")
            
            # 解析页码范围
            if page_spec:
                pages_to_process = parse_page_range(page_spec, total_pages)
            else:
                pages_to_process = list(range(1, total_pages + 1))
            
            print(f"\nPDF 信息: {file_name}")
            print(f"  - 总页数: {total_pages}")
            print(f"  - 待处理: {len(pages_to_process)} 页")
            print(f"  - 渲染 DPI: {dpi}")
            
            # ==================== 逐页处理 ====================
            
            pages_results = []
            total_regions_all = 0
            total_handwriting = 0
            total_print = 0
            total_mixed = 0
            
            # 计算缩放矩阵（根据 DPI）
            zoom = dpi / 72.0  # PDF 默认 72 DPI
            matrix = fitz.Matrix(zoom, zoom)
            
            for idx, page_num in enumerate(pages_to_process):
                print(f"\n处理页面 {page_num}/{total_pages} ({idx + 1}/{len(pages_to_process)})...")
                
                try:
                    # 获取页面 (fitz 页码从 0 开始)
                    page = pdf_doc[page_num - 1]
                    
                    # 渲染为图片
                    pix = page.get_pixmap(matrix=matrix)
                    
                    # 转换为 numpy 数组 (BGR 格式用于 OpenCV)
                    img_array = np.frombuffer(pix.samples, dtype=np.uint8)
                    img_array = img_array.reshape(pix.height, pix.width, pix.n)
                    
                    # 处理通道（RGB/RGBA -> BGR）
                    if pix.n == 4:  # RGBA
                        image = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
                    elif pix.n == 3:  # RGB
                        image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    else:  # 灰度图
                        image = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
                    
                    # 保存中间图片（可选）
                    if output_dir:
                        temp_image_path = os.path.join(
                            output_dir, 
                            f"{os.path.splitext(file_name)[0]}_page{page_num:04d}.png"
                        )
                        cv2.imwrite(temp_image_path, image)
                    
                    # 调用字体识别
                    page_result = self._recognize_image_array(image, page_num, pix.width, pix.height, dpi)
                    
                    # 统计
                    summary = page_result.get("detection_summary", {})
                    total_regions_all += summary.get("total_regions", 0)
                    total_handwriting += summary.get("handwriting_count", 0)
                    total_print += summary.get("print_count", 0)
                    total_mixed += summary.get("mixed_regions", 0)
                    
                    pages_results.append({
                        "page_number": page_num,
                        "image_info": page_result.get("image_info", {}),
                        "detection_summary": summary,
                        "text_regions": page_result.get("text_regions", []),
                        "analysis_metadata": page_result.get("analysis_metadata", {})
                    })
                    
                    print(f"  识别完成: {summary.get('total_regions', 0)} 个区域")
                    
                except MemoryError:
                    print(f"  警告: 页面 {page_num} 内存不足，跳过")
                    pages_results.append({
                        "page_number": page_num,
                        "error": "内存不足，无法处理"
                    })
                except Exception as e:
                    print(f"  警告: 页面 {page_num} 处理失败: {e}")
                    pages_results.append({
                        "page_number": page_num,
                        "error": str(e)
                    })
            
            # ==================== 汇总结果 ====================
            
            end_time = datetime.now()
            processing_time_ms = int((end_time - start_time).total_seconds() * 1000)
            
            result = {
                "version": VERSION,
                "document_info": {
                    "type": "pdf",
                    "total_pages": total_pages,
                    "processed_pages": len(pages_to_process),
                    "file_name": file_name,
                    "file_size_bytes": file_size,
                    "render_dpi": dpi
                },
                "pages": pages_results,
                "overall_summary": {
                    "total_regions_all_pages": total_regions_all,
                    "total_handwriting": total_handwriting,
                    "total_print": total_print,
                    "total_mixed": total_mixed
                },
                "analysis_metadata": {
                    "model_version": MODEL_VERSION,
                    "processing_time_ms": processing_time_ms,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "custom_tags": []
                },
                "extensibility": {
                    "plugin_hooks": {
                        "pre_processing": None,
                        "post_processing": None,
                        "custom_classifier": None
                    },
                    "export_formats": ["json", "xml", "csv", "pdf_report"]
                }
            }
            
            return result
            
        finally:
            pdf_doc.close()
    
    def _recognize_image_array(
        self, 
        image: np.ndarray, 
        page_num: int,
        width: int,
        height: int,
        dpi: int
    ) -> Dict[str, Any]:
        """
        识别 numpy 数组格式的图片
        
        这是对 FontRecognizer.recognize() 的内部调用，
        直接处理内存中的图片而非文件。
        
        Args:
            image: OpenCV 格式的图片（BGR）
            page_num: 页码
            width: 图片宽度
            height: 图片高度
            dpi: 渲染分辨率
            
        Returns:
            识别结果字典
        """
        start_time = datetime.now()
        
        # 图片信息
        image_info = {
            "width": width,
            "height": height,
            "format": "pdf_rendered_png",
            "dpi": dpi,
            "page_number": page_num
        }
        
        # 创建字体特征分析器
        analyzer = FontFeatureAnalyzer(image)
        
        # OCR 识别
        if self.recognizer.use_easyocr and self.recognizer.reader:
            ocr_results = self.recognizer.reader.readtext(image)
        else:
            ocr_results = self.recognizer.fallback_detector.detect(image)
        
        # 处理识别结果
        text_regions = []
        handwriting_count = 0
        print_count = 0
        mixed_count = 0
        
        for idx, (bbox, text, confidence) in enumerate(ocr_results):
            region_id = f"P{page_num:03d}R{idx + 1:03d}"
            
            # 分析字体特征
            font_analysis = analyzer.analyze_region(bbox)
            
            # 统计字体类型
            if font_analysis["type"] == FONT_TYPE_HANDWRITING:
                handwriting_count += 1
            elif font_analysis["type"] == FONT_TYPE_PRINT:
                print_count += 1
            elif font_analysis["type"] == FONT_TYPE_MIXED:
                mixed_count += 1
            
            # 转换边界框格式
            points = np.array(bbox, dtype=np.float32)
            x_min = int(np.min(points[:, 0]))
            y_min = int(np.min(points[:, 1]))
            x_max = int(np.max(points[:, 0]))
            y_max = int(np.max(points[:, 1]))
            
            bbox_dict = {
                "x": x_min,
                "y": y_min,
                "width": x_max - x_min,
                "height": y_max - y_min
            }
            
            # 检测文字类型
            script_type = self.recognizer._detect_script_type(text)
            
            # 检测区域类型
            region_type = self.recognizer._detect_region_type(text, bbox_dict, image_info)
            
            # 构建区域信息
            region = {
                "region_id": region_id,
                "bbox": bbox_dict,
                "text_content": text,
                "font_classification": {
                    "type": font_analysis["type"],
                    "primary_family": font_analysis["family"],
                    "secondary_family": None,
                    "script_type": script_type,
                    "style_attributes": {
                        "weight": "normal",
                        "slant": "upright",
                        "width": "normal"
                    }
                },
                "confidence_scores": {
                    "overall": round((confidence + font_analysis["type_confidence"]) / 2, 2),
                    "type_detection": round(font_analysis["type_confidence"], 2),
                    "font_family": round(font_analysis["family_confidence"], 2),
                    "text_recognition": round(confidence, 2)
                },
                "metadata": {
                    "region_type": region_type,
                    "language": "zh-CN" if script_type in ["中文", "混合"] else "en-US",
                    "encoding": "UTF-8"
                }
            }
            
            text_regions.append(region)
        
        # 计算处理时间
        end_time = datetime.now()
        processing_time_ms = int((end_time - start_time).total_seconds() * 1000)
        
        return {
            "image_info": image_info,
            "detection_summary": {
                "total_regions": len(text_regions),
                "handwriting_count": handwriting_count,
                "print_count": print_count,
                "mixed_regions": mixed_count
            },
            "text_regions": text_regions,
            "analysis_metadata": {
                "model_version": MODEL_VERSION,
                "processing_time_ms": processing_time_ms,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "custom_tags": []
            }
        }


# ============================================================================
# 命令行接口
# ============================================================================

def save_result(result: Dict[str, Any], output_path: str):
    """保存结果到JSON文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到: {output_path}")


def process_image(recognizer: FontRecognizer, image_path: str, output_dir: str = None):
    """处理单张图片"""
    print(f"\n{'='*60}")
    print(f"处理图片: {image_path}")
    print('='*60)
    
    try:
        # 识别
        result = recognizer.recognize(image_path)
        
        # 输出到控制台
        print("\n识别结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        # 保存到文件
        if output_dir:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}.json")
        else:
            output_path = os.path.splitext(image_path)[0] + ".json"
        
        save_result(result, output_path)
        
        # 输出摘要
        summary = result["detection_summary"]
        print(f"\n摘要:")
        print(f"  - 总区域数: {summary['total_regions']}")
        print(f"  - 手写体: {summary['handwriting_count']}")
        print(f"  - 打印体: {summary['print_count']}")
        print(f"  - 混合区域: {summary['mixed_regions']}")
        
        return result
        
    except Exception as e:
        print(f"处理失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def process_directory(recognizer: FontRecognizer, directory: str):
    """处理目录下所有图片"""
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    
    image_files = []
    for f in os.listdir(directory):
        if f.lower().endswith(supported_formats):
            image_files.append(os.path.join(directory, f))
    
    if not image_files:
        print(f"目录中没有找到支持的图片文件: {directory}")
        return
    
    print(f"找到 {len(image_files)} 张图片")
    
    results = []
    for image_path in image_files:
        result = process_image(recognizer, image_path)
        if result:
            results.append(result)
    
    print(f"\n处理完成！成功处理 {len(results)}/{len(image_files)} 张图片")


def process_pdf_file(
    recognizer: FontRecognizer, 
    pdf_path: str, 
    output_dir: str = None,
    dpi: int = 300,
    page_spec: str = None
):
    """
    处理单个 PDF 文件
    
    Args:
        recognizer: 字体识别器实例
        pdf_path: PDF 文件路径
        output_dir: 输出目录
        dpi: 渲染分辨率
        page_spec: 页码规格
    """
    print(f"\n{'='*60}")
    print(f"处理 PDF: {pdf_path}")
    print('='*60)
    
    try:
        # 创建 PDF 处理器
        pdf_processor = PDFProcessor(recognizer)
        
        # 处理 PDF
        result = pdf_processor.process_pdf(
            pdf_path, 
            output_dir=output_dir,
            dpi=dpi,
            page_spec=page_spec
        )
        
        # 输出到控制台
        print("\n识别结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        # 保存到文件
        if output_dir:
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}.json")
        else:
            output_path = os.path.splitext(pdf_path)[0] + ".json"
        
        save_result(result, output_path)
        
        # 输出汇总
        summary = result.get("overall_summary", {})
        doc_info = result.get("document_info", {})
        print(f"\n汇总:")
        print(f"  - PDF 总页数: {doc_info.get('total_pages', 0)}")
        print(f"  - 处理页数: {doc_info.get('processed_pages', 0)}")
        print(f"  - 总区域数: {summary.get('total_regions_all_pages', 0)}")
        print(f"  - 手写体: {summary.get('total_handwriting', 0)}")
        print(f"  - 打印体: {summary.get('total_print', 0)}")
        print(f"  - 混合区域: {summary.get('total_mixed', 0)}")
        
        return result
        
    except ImportError as e:
        print(f"\n错误: {e}")
        print("请安装 PyMuPDF: pip install PyMuPDF")
        return None
    except PermissionError as e:
        print(f"\n权限错误: {e}")
        return None
    except Exception as e:
        print(f"\n处理失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def is_pdf_file(path: str) -> bool:
    """检查文件是否为 PDF"""
    return path.lower().endswith('.pdf')


def is_image_file(path: str) -> bool:
    """检查文件是否为支持的图片格式"""
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    return path.lower().endswith(supported_formats)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="OCR字体识别程序 - 识别图片/PDF中的文字并区分手写体与打印体",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 图片处理
  python font_recognizer.py image.jpg              # 处理单张图片
  python font_recognizer.py image1.jpg image2.png  # 处理多张图片
  python font_recognizer.py ./images/              # 处理目录下所有图片
  
  # PDF 处理
  python font_recognizer.py document.pdf           # 处理 PDF 全部页面
  python font_recognizer.py doc.pdf --dpi 150      # 低分辨率处理（更快）
  python font_recognizer.py doc.pdf --pages 1,3,5  # 处理指定页码
  python font_recognizer.py doc.pdf --pages 1-10   # 处理页码范围
  python font_recognizer.py doc.pdf --pages 1,3-5,8  # 混合指定
        """
    )
    
    parser.add_argument(
        'paths',
        nargs='*',
        help='图片/PDF文件路径或目录路径（可多个）'
    )
    
    parser.add_argument(
        '-o', '--output',
        help='输出目录（默认与输入文件同目录）'
    )
    
    parser.add_argument(
        '-l', '--languages',
        default='ch_sim,en',
        help='OCR语言列表，逗号分隔（默认: ch_sim,en）'
    )
    
    parser.add_argument(
        '-f', '--fallback',
        action='store_true',
        help='使用备用检测模式（基于OpenCV，无需网络下载模型）'
    )
    
    parser.add_argument(
        '--dpi',
        type=int,
        default=300,
        help='PDF渲染分辨率（默认: 300，越高越清晰但越慢）'
    )
    
    parser.add_argument(
        '--pages',
        type=str,
        default=None,
        help='PDF页码选择，如 "1,3,5" 或 "1-5" 或 "1,3-5,8"（默认: 全部页面）'
    )
    
    args = parser.parse_args()
    
    # 解析语言
    languages = [lang.strip() for lang in args.languages.split(',')]
    
    # 初始化识别器
    recognizer = FontRecognizer(languages=languages, use_fallback=args.fallback)
    
    # 确定要处理的路径
    paths = args.paths if args.paths else ['.']
    
    for path in paths:
        if os.path.isfile(path):
            # 检测文件类型
            if is_pdf_file(path):
                # 处理 PDF 文件
                process_pdf_file(
                    recognizer, 
                    path, 
                    output_dir=args.output,
                    dpi=args.dpi,
                    page_spec=args.pages
                )
            elif is_image_file(path):
                # 处理图片文件
                process_image(recognizer, path, args.output)
            else:
                print(f"不支持的文件格式: {path}")
        elif os.path.isdir(path):
            # 处理目录
            process_directory(recognizer, path)
        else:
            print(f"路径不存在: {path}")


if __name__ == "__main__":
    main()
