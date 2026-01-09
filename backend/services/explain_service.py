#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可解释性服务模块
提取BERT模型的Attention权重和梯度重要性
"""

import torch
import numpy as np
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

class ExplainService:
    """
    可解释性服务类
    提取BERT模型的Attention权重和梯度重要性
    """
    
    def __init__(self):
        """初始化服务"""
        logger.info("初始化可解释性服务...")
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 模型配置
        self.model_name = ModelLoader.get_pretrained_model_name("classification")
        self.model_path = ModelLoader.get_model_path("detector_model")  # 使用新的模型路径
        self.max_length = 128
        self.top_k = 10  # 返回前10个权重最高的Token
        
        # 加载模型和分词器
        self._load_model()
        
        logger.info("可解释性服务初始化完成")
    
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
    
    def get_token_attention(self, text):
        """
        提取文本中每个Token的Attention权重
        
        参数:
            text: str - 需要分析的文本
            
        返回:
            dict - 包含Token和对应的Attention权重
        """
        try:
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
            
            # 获取Attention权重
            attentions = outputs[2]  # 从元组中获取attentions (logits, loss, attentions, hidden_states)
            
            # 计算平均Attention权重（所有层，所有头）
            attention_weights = []
            for layer in attentions:
                # layer shape: [batch_size, num_heads, seq_len, seq_len]
                # 取第一个头的注意力权重（或者可以取所有头的平均）
                layer_weights = layer[0][0].detach().cpu().numpy()
                # 确保所有值都是Python原生类型
                layer_weights = layer_weights.tolist()
                attention_weights.append(layer_weights)
            
            # 计算所有层的平均注意力权重
            avg_attention = np.mean(attention_weights, axis=0).tolist()  # 转换为Python列表
            
            # 计算每个Token的平均Attention权重
            token_attention = np.mean(avg_attention, axis=1)
            
            # 获取Token列表
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
            
            # 过滤特殊Token和填充Token
            filtered_tokens = []
            filtered_weights = []
            
            for token, weight, attention in zip(tokens, token_attention, attention_mask[0].cpu().numpy()):
                if attention == 1 and token not in ['[CLS]', '[SEP]', '[PAD]']:
                    # 合并子词
                    if token.startswith('##') and filtered_tokens:
                        filtered_tokens[-1] += token[2:]
                    else:
                        filtered_tokens.append(token)
                        filtered_weights.append(weight)
            
            # 归一化权重
            if filtered_weights:
                max_weight = max(filtered_weights)
                min_weight = min(filtered_weights)
                if max_weight != min_weight:
                    filtered_weights = [(w - min_weight) / (max_weight - min_weight) for w in filtered_weights]
                else:
                    filtered_weights = [0.5 for _ in filtered_weights]
            
            return {
                'tokens': filtered_tokens,
                'weights': filtered_weights
            }
            
        except Exception as e:
            logger.error(f"提取Attention权重失败: {str(e)}")
            raise e
    
    def get_gradient_based_importance(self, text):
        """
        使用梯度法计算Token的重要性
        
        参数:
            text: str - 需要分析的文本
            
        返回:
            dict - 包含Token和对应的重要性权重
        """
        try:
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
            
            # 确保模型处于训练模式以获取梯度
            self.model.train()
            
            # 注册钩子获取嵌入层输出
            embeddings_output = None
            
            def hook(module, input, output):
                nonlocal embeddings_output
                embeddings_output = output[0]  # 获取嵌入层输出
            
            # 注册嵌入层钩子
            handle = self.model.bert.embeddings.register_forward_hook(hook)
            
            try:
                # 前向传播
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # 检查嵌入层输出是否正确获取
                if embeddings_output is None:
                    raise RuntimeError("未能获取嵌入层输出")
                
                # 保存嵌入层输出以便后续计算梯度
                embeddings_output.retain_grad()
                
                # 获取预测概率
                logits = outputs[0]  # 从元组中获取logits
                probabilities = torch.softmax(logits, dim=1)
                ai_probability = probabilities[0][1]
                
                # 反向传播，计算梯度
                self.model.zero_grad()
                ai_probability.backward(retain_graph=True)  # 添加retain_graph=True
                
                # 获取嵌入层的梯度
                embeddings_grad = None
                
                # 尝试多种方式获取梯度
                if embeddings_output.grad is not None:
                    embeddings_grad = embeddings_output.grad
                else:
                    # 如果直接获取梯度失败，尝试使用autograd.grad计算
                    embeddings_grad = torch.autograd.grad(
                        ai_probability, 
                        embeddings_output, 
                        retain_graph=True,  # 添加retain_graph=True
                        allow_unused=True
                    )[0]
                
                # 检查梯度是否正确获取
                if embeddings_grad is None:
                    logger.warning("未能获取嵌入层梯度，将返回均匀权重")
                    # 返回均匀权重
                    tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
                    filtered_tokens = []
                    for token, attention in zip(tokens, attention_mask[0].cpu().numpy()):
                        if attention == 1 and token not in ['[CLS]', '[SEP]', '[PAD]']:
                            if token.startswith('##') and filtered_tokens:
                                filtered_tokens[-1] += token[2:]
                            else:
                                filtered_tokens.append(token)
                    return {
                        'tokens': filtered_tokens,
                        'weights': [0.5] * len(filtered_tokens)
                    }
                
                # 计算每个Token的梯度重要性（梯度的L2范数）
                token_importance = torch.norm(embeddings_grad, dim=2).squeeze().cpu().numpy()
                
                # 确保所有值都是Python原生类型
                token_importance = token_importance.tolist()
            finally:
                # 移除钩子
                handle.remove()
                # 恢复模型到评估模式
                self.model.eval()
            
            # 获取Token列表
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
            
            # 过滤特殊Token和填充Token
            filtered_tokens = []
            filtered_weights = []
            
            for token, weight, attention in zip(tokens, token_importance, attention_mask[0].cpu().numpy()):
                if attention == 1 and token not in ['[CLS]', '[SEP]', '[PAD]']:
                    # 合并子词
                    if token.startswith('##') and filtered_tokens:
                        filtered_tokens[-1] += token[2:]
                    else:
                        filtered_tokens.append(token)
                        filtered_weights.append(weight)
            
            # 归一化权重
            if filtered_weights:
                max_weight = max(filtered_weights)
                min_weight = min(filtered_weights)
                if max_weight != min_weight:
                    filtered_weights = [(w - min_weight) / (max_weight - min_weight) for w in filtered_weights]
                else:
                    filtered_weights = [0.5 for _ in filtered_weights]
            
            return {
                'tokens': filtered_tokens,
                'weights': filtered_weights
            }
            
        except Exception as e:
            logger.error(f"计算梯度重要性失败: {str(e)}")
            # 如果出现任何错误，返回空结果
            return {
                'tokens': [],
                'weights': []
            }
    
    def explain_prediction(self, text):
        """
        综合分析预测结果和可解释性
        
        参数:
            text: str - 需要分析的文本
            
        返回:
            dict - 包含Token列表、权重列表和Top K Token
        """
        try:
            # 获取Attention权重
            attention_result = self.get_token_attention(text)
            
            # 获取梯度重要性
            gradient_result = self.get_gradient_based_importance(text)
            
            # 综合两种方法的权重（取平均）
            tokens = attention_result['tokens']
            weights = []
            
            for i in range(len(tokens)):
                if i < len(attention_result['weights']) and i < len(gradient_result['weights']):
                    avg_weight = (attention_result['weights'][i] + gradient_result['weights'][i]) / 2
                    weights.append(avg_weight)
                elif i < len(attention_result['weights']):
                    weights.append(attention_result['weights'][i])
                elif i < len(gradient_result['weights']):
                    weights.append(gradient_result['weights'][i])
            
            # 获取Top K权重最高的Token
            if tokens and weights:
                # 按权重排序
                sorted_indices = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)
                top_k_indices = sorted_indices[:self.top_k]
                
                top_k_tokens = [tokens[i] for i in top_k_indices]
                top_k_weights = [weights[i] for i in top_k_indices]
            else:
                top_k_tokens = []
                top_k_weights = []
            
            return {
                'tokens': tokens,
                'weights': weights,
                'top_k_tokens': top_k_tokens,
                'top_k_weights': top_k_weights
            }
            
        except Exception as e:
            logger.error(f"可解释性分析失败: {str(e)}")
            raise e


# 测试代码
if __name__ == '__main__':
    # 创建服务实例
    service = ExplainService()
    
    # 测试可解释性分析
    test_text = "人工智能是计算机科学的一个分支，它尝试开发能够模拟人类智能的机器。"
    print(f"文本: {test_text}")
    
    result = service.explain_prediction(test_text)
    print(f"\n所有Token: {result['tokens']}")
    print(f"Token权重: {[f'{w:.4f}' for w in result['weights']]}")
    print(f"\nTop {service.top_k} Token:")
    for token, weight in zip(result['top_k_tokens'], result['top_k_weights']):
        print(f"  {token}: {weight:.4f}")









