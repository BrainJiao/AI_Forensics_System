#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的模型验证脚本
"""

import torch
import logging
import os
from transformers import BertTokenizer, BertForSequenceClassification

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """主函数"""
    logger.info("=== 开始验证模型 ===")
    
    model_path = './models/detector_model'
    
    try:
        # 1. 检查模型文件
        logger.info("检查模型文件...")
        required_files = ['config.json', 'model.safetensors', 'vocab.txt', 'tokenizer_config.json']
        
        for file in required_files:
            file_path = os.path.join(model_path, file)
            if os.path.exists(file_path):
                logger.info(f"✓ {file}")
            else:
                logger.error(f"✗ {file}")
                return False
        
        # 2. 加载模型和分词器
        logger.info("加载模型...")
        model = BertForSequenceClassification.from_pretrained(model_path)
        
        logger.info("加载分词器...")
        tokenizer = BertTokenizer.from_pretrained(model_path)
        
        # 3. 测试预测
        logger.info("测试模型预测...")
        test_texts = [
            "我认为人工智能是未来科技发展的重要方向，它将改变我们生活的方方面面。",
            "本文探讨了机器学习在金融领域的应用，包括风险评估和投资策略优化。",
            "在当今数字化时代，数据已经成为一种重要的资产，如何有效利用数据成为企业竞争的关键。"
        ]
        
        for text in test_texts:
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
            
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                prediction = torch.argmax(probabilities, dim=-1).item()
            
            logger.info(f"文本: {text[:50]}...")
            logger.info(f"预测: {'AI生成' if prediction == 1 else '人类撰写'}")
            logger.info(f"概率: 人类={probabilities[0][0]:.4f}, AI={probabilities[0][1]:.4f}")
            logger.info("-" * 60)
        
        logger.info("=== 模型验证成功！ ===")
        return True
        
    except Exception as e:
        logger.error(f"模型验证失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    main()
