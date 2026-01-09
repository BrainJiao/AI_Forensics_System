#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证模型是否可用的脚本
"""

import torch
import logging
from transformers import BertTokenizer, BertForSequenceClassification

# 设置日志
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('verify_model.log'),
                              logging.StreamHandler()])
logger = logging.getLogger(__name__)


def verify_model():
    """验证模型是否可用"""
    logger.info("=== 开始验证模型 ===")
    
    model_path = './models/detector_model'
    
    try:
        # 1. 检查模型文件是否存在
        import os
        required_files = ['config.json', 'model.safetensors', 'vocab.txt', 'tokenizer_config.json']
        
        for file in required_files:
            file_path = os.path.join(model_path, file)
            if os.path.exists(file_path):
                logger.info(f"✓ 找到文件: {file}")
            else:
                logger.error(f"✗ 缺少文件: {file}")
                return False
        
        # 2. 加载模型和分词器
        logger.info("加载模型...")
        model = BertForSequenceClassification.from_pretrained(model_path)
        
        logger.info("加载分词器...")
        tokenizer = BertTokenizer.from_pretrained(model_path)
        
        # 3. 测试模型预测
        logger.info("测试模型预测...")
        test_text = "这是一个测试文本，用于验证模型是否正常工作。"
        
        # 准备输入
        inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True, max_length=128)
        
        # 进行预测
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            prediction = torch.argmax(probabilities, dim=-1)
        
        logger.info(f"测试文本: {test_text}")
        logger.info(f"预测结果: {'AI生成' if prediction.item() == 1 else '人类撰写'}")
        logger.info(f"概率分布: 人类={probabilities[0][0]:.4f}, AI={probabilities[0][1]:.4f}")
        
        # 4. 修复train_bert.py中的compute_metrics函数
        logger.info("修复train_bert.py中的compute_metrics函数...")
        fix_train_bert_compute_metrics()
        
        logger.info("=== 模型验证成功！ ===")
        return True
        
    except Exception as e:
        logger.error(f"模型验证失败: {str(e)}")
        logger.exception("详细错误信息:")
        return False


def fix_train_bert_compute_metrics():
    """修复train_bert.py中的compute_metrics函数"""
    
    file_path = './train_bert.py'
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 旧的compute_metrics函数
        old_function = """def compute_metrics(pred):
    """计算评估指标"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }"""
        
        # 新的compute_metrics函数
        new_function = """def compute_metrics(pred):
    """计算评估指标"""
    labels = pred.label_ids
    # 处理predictions可能为元组的情况
    if isinstance(pred.predictions, tuple):
        logits = pred.predictions[0]
    else:
        logits = pred.predictions
    preds = logits.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }"""
        
        # 替换函数
        new_content = content.replace(old_function, new_function)
        
        # 保存文件
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        logger.info("✓ compute_metrics函数已修复")
        
    except Exception as e:
        logger.error(f"修复compute_metrics函数失败: {str(e)}")


def main():
    """主函数"""
    if verify_model():
        logger.info("模型验证通过，可以正常使用！")
    else:
        logger.error("模型验证失败，需要重新处理！")


if __name__ == '__main__':
    main()

