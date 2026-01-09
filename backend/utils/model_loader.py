#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型加载工具
处理路径映射，确保后端能正确找到模型
"""

import os
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelLoader:
    """模型加载工具类"""
    
    @staticmethod
    def get_model_path(model_name="detector_model"):
        """
        获取模型路径
        
        参数:
            model_name: str - 模型名称
            
        返回:
            str - 模型完整路径
        """
        # 获取当前文件的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 构造模型路径: backend/utils/../model_training/models/model_name
        model_path = os.path.abspath(
            os.path.join(
                current_dir, 
                "../../model_training/models", 
                model_name
            )
        )
        
        logger.info(f"模型路径: {model_path}")
        
        return model_path
    
    @staticmethod
    def model_exists(model_path):
        """
        检查模型是否存在
        
        参数:
            model_path: str - 模型路径
            
        返回:
            bool - 模型是否存在
        """
        return os.path.exists(model_path)
    
    @staticmethod
    def get_pretrained_model_name(model_type="classification"):
        """
        获取预训练模型名称
        
        参数:
            model_type: str - 模型类型
            
        返回:
            str - 预训练模型名称
        """
        # 根据模型类型返回对应的预训练模型名称
        if model_type == "classification":
            return "bert-base-chinese"
        elif model_type == "multi-class":
            return "bert-base-chinese"
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
