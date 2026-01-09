#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测服务模块
使用单例模式加载BERT模型进行推理
"""

import torch
from transformers import BertTokenizer, BertModel, BertPreTrainedModel
import os
import logging
from torch import nn
from ..utils.model_loader import ModelLoader

# 设置日志
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 定义与训练脚本相同的增强BERT模型类
class EnhancedBertForSequenceClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config)
        
        # 增强分类头：Dropout -> Linear(256) -> ReLU -> Classifier
        self.dropout = nn.Dropout(0.1)
        self.hidden_layer = nn.Linear(config.hidden_size, 256)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(256, config.num_labels)
        
        self.post_init()
    
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, **kwargs):
        outputs = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs[1] # 获取[CLS]向量
        
        pooled_output = self.dropout(pooled_output)
        hidden_output = self.relu(self.hidden_layer(pooled_output))
        logits = self.classifier(hidden_output)
        
        loss = None
        if labels is not None:
            # 引入 Label Smoothing 提升泛化能力
            loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1)
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            
        return (logits,) + outputs[2:]

class DetectionService:
    """
    检测服务类
    使用单例模式确保模型只加载一次
    """
    
    # 单例实例
    _instance = None
    
    def __new__(cls):
        """单例模式实现"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """初始化服务"""
        logger.info("初始化检测服务...")
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 模型配置
        self.model_name = ModelLoader.get_pretrained_model_name("classification")
        self.model_path = ModelLoader.get_model_path("detector_model")  # 使用新的模型路径
        self.max_length = 128
        
        # 加载模型和分词器
        self._load_model()
        
        logger.info("检测服务初始化完成")
    
    def _load_model(self):
        """加载BERT模型"""
        try:
            # 首先尝试加载本地模型
            if ModelLoader.model_exists(self.model_path):
                logger.info(f"加载本地模型: {self.model_path}")
                self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
                self.model = EnhancedBertForSequenceClassification.from_pretrained(
                    self.model_path,
                    output_attentions=True,
                    output_hidden_states=True
                )
            else:
                # 如果本地模型不存在，加载预训练模型
                logger.info(f"本地模型不存在，加载预训练模型: {self.model_name}")
                self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
                self.model = EnhancedBertForSequenceClassification.from_pretrained(
                    self.model_name,
                    num_labels=2,
                    output_attentions=True,
                    output_hidden_states=True
                )
            
            # 将模型移动到设备
            self.model.to(self.device)
            self.model.eval()
            
        except Exception as e:
            logger.error(f"加载模型失败: {str(e)}")
            raise e
    
    def predict(self, text):
        """
        预测文本是否由AI生成
        
        参数:
            text: str - 需要检测的文本
            
        返回:
            dict - 包含预测结果、概率和深度诊断报告
        """
        try:
            # 开始计时
            import time
            start_time = time.time()
            
            # 文本预处理
            inputs = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            # 将输入移动到设备
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            
            # 模型推理
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            
            # 处理结果
            logits = outputs[0]  # 从元组中获取logits
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
            # 0: 人类, 1: AI
            probability_human = float(probabilities[0])
            probability_ai = float(probabilities[1])
            
            # 设置自定义阈值：AI判定阈值为0.7
            if probability_ai > 0.7:
                predicted_label = 1  # AI生成
                label = "AI 生成"
                confidence = probability_ai
            else:
                predicted_label = 0  # 人类原创
                label = "人类原创"
                confidence = 1 - probability_ai  # 显示人类原创的置信度
            
            # 转换为百分比格式
            confidence_percentage = f"{confidence * 100:.1f}%"
            
            # 计算检测耗时
            detect_time = int((time.time() - start_time) * 1000)  # 毫秒
            
            # 置信度分级
            def get_confidence_level(prob):
                if prob > 0.8:
                    return "absolute"
                elif prob > 0.6:
                    return "suspicious"
                else:
                    return "neutral"
            
            confidence_level = get_confidence_level(confidence)
            
            # 分析建议
            def get_analysis_suggestion(label, level):
                suggestions = {
                    "human": {
                        "absolute": "文本高度符合人类书写特征，无AI生成嫌疑。",
                        "suspicious": "文本可能由人类生成，但存在部分AI特征，建议进一步检查。",
                        "neutral": "文本特征模糊，无法明确判断来源，建议人工复核。"
                    },
                    "ai": {
                        "absolute": "文本高度符合AI生成特征，建议进一步核实来源。",
                        "suspicious": "文本可能由AI生成，存在部分人类特征，建议人工审核。",
                        "neutral": "文本特征模糊，无法明确判断来源，建议人工复核。"
                    }
                }
                return suggestions["ai"] if label == "AI 生成" else suggestions["human"][level]
            
            analysis_suggestion = get_analysis_suggestion(label, confidence_level)
            
            # AI倾向
            ai_tendencies = [
                "文本结构高度对称，用词过于规范",
                "缺乏明显的情感波动或个性化表达",
                "句式结构单一，缺乏自然的口语化表达",
                "内容过于全面，缺乏人类常见的思维跳跃"
            ]
            
            # 人类倾向
            human_tendencies = [
                "语序自然，存在轻微的语法或用词不一致",
                "有明显的个性化表达或情感色彩",
                "存在思维跳跃或话题转换，符合人类思考模式",
                "用词更加灵活多样，包含口语化表达"
            ]
            
            # 构建结果
            result = {
                'label': label,  # 中文描述
                'confidence': confidence_percentage,  # 百分比格式的置信度
                'confidence_raw': confidence,  # 原始置信度值
                'id': predicted_label,  # 对应的标签索引
                'probability_human': probability_human,  # 保留原始概率
                'probability_ai': probability_ai,  # 保留原始概率
                'confidence_level': confidence_level,  # 置信度分级
                'analysis_suggestion': analysis_suggestion,  # 分析建议
                'ai_tendencies': ai_tendencies,  # AI倾向特征
                'human_tendencies': human_tendencies,  # 人类倾向特征
                'text_length': len(text),  # 文本长度
                'detect_time': detect_time  # 检测耗时（毫秒）
            }
            
            return result
            
        except Exception as e:
            logger.error(f"预测失败: {str(e)}")
            raise e
    
    def predict_batch(self, texts):
        """
        批量预测文本是否由AI生成
        
        参数:
            texts: list[str] - 需要检测的文本列表
            
        返回:
            list[dict] - 包含多个预测结果和概率
        """
        try:
            results = []
            
            for text in texts:
                result = self.predict(text)
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"批量预测失败: {str(e)}")
            raise e
    
    def reload_model(self):
        """
        重新加载模型
        """
        logger.info("重新加载模型...")
        self._load_model()
        logger.info("模型重新加载完成")


# 测试代码
if __name__ == '__main__':
    # 测试检测服务
    service = DetectionService()
    
    # 测试文本
    test_texts = [
        "这是一个关于人工智能的研究项目，旨在开发更智能的系统。",
        "人工智能是计算机科学的一个分支，它尝试开发能够模拟人类智能的机器。"
    ]
    
    for text in test_texts:
        print(f"\n文本: {text}")
        result = service.predict(text)
        print(f"预测结果: {result['label']}")
        print(f"置信度: {result['confidence']}")
        print(f"人类概率: {result['probability_human']:.4f}")
        print(f"AI概率: {result['probability_ai']:.4f}")