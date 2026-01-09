#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模型管理器 - 实现Task A和Task B双模型独立调度
基于认知安全与被动指纹识别理论框架

架构设计:
- 单例模式确保全局唯一实例
- 懒加载机制减少内存占用
- 线程安全设计支持并发请求
- 动态切换策略支持A/B测试

参考文献:
- Raffel, C., et al. (2020). "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." JMLR
- Vaswani, A., et al. (2017). "Attention Is All You Need." NeurIPS
"""

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
import logging
import threading
from typing import Dict, List, Tuple, Optional
import json
import os

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedBertForMultiClassification(nn.Module):
    """增强版BERT多分类模型 - 与训练脚本保持一致"""
    
    def __init__(self, num_classes=5, dropout_rate=0.3):
        super(EnhancedBertForMultiClassification, self).__init__()
        
        self.bert = BertModel.from_pretrained('bert-base-chinese')
        self.style_feature_dim = 4
        
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size + self.style_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        self.style_extractor = nn.Sequential(
            nn.Linear(self.style_feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
    
    def forward(self, input_ids, attention_mask, style_features=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        
        if style_features is not None:
            style_encoded = self.style_extractor(style_features)
            combined_features = torch.cat([pooled_output, style_encoded], dim=1)
        else:
            combined_features = pooled_output
        
        output = self.classifier(combined_features)
        return output

class ModelLoader:
    """模型加载器 - 负责加载和初始化模型"""
    
    @staticmethod
    def load_taskA_model(model_path: str) -> nn.Module:
        """加载Task A二分类模型"""
        try:
            from backend.services.detection_service import EnhancedBertForSequenceClassification
            
            # 加载模型配置
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 创建模型实例
            model = EnhancedBertForSequenceClassification(num_labels=2)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            logger.info(f"Task A模型加载成功: {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"加载Task A模型失败: {e}")
            raise
    
    @staticmethod
    def load_taskB_model(model_path: str) -> nn.Module:
        """加载Task B多分类模型"""
        try:
            # 加载模型配置
            checkpoint = torch.load(model_path, map_location='cpu')
            num_classes = checkpoint.get('num_classes', 5)
            
            # 创建模型实例
            model = EnhancedBertForMultiClassification(num_classes=num_classes)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            logger.info(f"Task B模型加载成功: {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"加载Task B模型失败: {e}")
            raise

class MultiModelManager:
    """多模型管理器 - 单例模式实现"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(MultiModelManager, cls).__new__(cls)
                cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        self._initialized = True
        self._lock = threading.Lock()
        
        # 模型存储
        self.models: Dict[str, nn.Module] = {}
        self.tokenizers: Dict[str, BertTokenizer] = {}
        self.model_configs: Dict[str, Dict] = {}
        
        # 默认模型路径
        self.default_paths = {
            'taskA': 'models/detector_model/bert_binary.pth',
            'taskB': 'models/bert_taskB_multi.pth'
        }
        
        # 标签映射
        self.label_mappings = {
            'taskA': {0: 'Human', 1: 'AI'},
            'taskB': {
                0: 'Human',      # 人类原创
                1: 'GPT-4',      # ChatGPT/GPT-4
                2: 'Claude',     # Anthropic Claude
                3: 'Llama',      # Meta Llama
                4: 'ERNIE'       # 百度文心一言
            }
        }
        
        logger.info("多模型管理器初始化完成")
    
    def load_model(self, task_type: str, model_path: Optional[str] = None) -> bool:
        """加载指定任务类型的模型"""
        with self._lock:
            try:
                if task_type in self.models:
                    logger.info(f"{task_type}模型已加载，跳过重复加载")
                    return True
                
                # 确定模型路径
                if model_path is None:
                    model_path = self.default_paths.get(task_type)
                    if model_path is None:
                        logger.error(f"未知任务类型: {task_type}")
                        return False
                
                # 检查文件是否存在
                if not os.path.exists(model_path):
                    logger.error(f"模型文件不存在: {model_path}")
                    return False
                
                # 加载模型
                if task_type == 'taskA':
                    model = ModelLoader.load_taskA_model(model_path)
                elif task_type == 'taskB':
                    model = ModelLoader.load_taskB_model(model_path)
                else:
                    logger.error(f"不支持的任务类型: {task_type}")
                    return False
                
                # 加载tokenizer
                tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
                
                # 存储模型和配置
                self.models[task_type] = model
                self.tokenizers[task_type] = tokenizer
                self.model_configs[task_type] = {
                    'path': model_path,
                    'num_classes': len(self.label_mappings[task_type])
                }
                
                logger.info(f"{task_type}模型加载成功")
                return True
                
            except Exception as e:
                logger.error(f"加载{task_type}模型失败: {e}")
                return False
    
    def predict(self, task_type: str, text: str) -> Dict:
        """使用指定模型进行预测"""
        with self._lock:
            try:
                # 检查模型是否已加载
                if task_type not in self.models:
                    if not self.load_model(task_type):
                        return self._create_error_response(f"{task_type}模型加载失败")
                
                model = self.models[task_type]
                tokenizer = self.tokenizers[task_type]
                
                # Tokenize文本
                encoding = tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=512,
                    return_tensors='pt'
                )
                
                # 预测
                with torch.no_grad():
                    outputs = model(encoding['input_ids'], encoding['attention_mask'])
                    probabilities = torch.softmax(outputs, dim=1)
                    predicted_class = torch.argmax(probabilities, dim=1).item()
                    confidence = probabilities[0][predicted_class].item()
                
                # 构建响应
                return self._create_prediction_response(
                    task_type, predicted_class, confidence, probabilities[0].tolist()
                )
                
            except Exception as e:
                logger.error(f"{task_type}预测失败: {e}")
                return self._create_error_response(str(e))
    
    def predict_batch(self, task_type: str, texts: List[str]) -> List[Dict]:
        """批量预测"""
        results = []
        for text in texts:
            result = self.predict(task_type, text)
            results.append(result)
        return results
    
    def _create_prediction_response(self, task_type: str, predicted_class: int, 
                                   confidence: float, probabilities: List[float]) -> Dict:
        """创建预测响应"""
        label_mapping = self.label_mappings[task_type]
        
        if task_type == 'taskA':
            # Task A响应格式
            return {
                'success': True,
                'label': label_mapping.get(predicted_class, 'Unknown'),
                'confidence': confidence,
                'is_ai': predicted_class == 1,
                'analysis': self._get_taskA_analysis(predicted_class, confidence),
                'probabilities': {
                    'human': probabilities[0],
                    'ai': probabilities[1]
                }
            }
        else:
            # Task B响应格式
            return {
                'success': True,
                'label': label_mapping.get(predicted_class, 'Unknown'),
                'confidence': confidence,
                'source_distribution': self._get_source_distribution(probabilities),
                'analysis': self._get_taskB_analysis(predicted_class, confidence),
                'probabilities': {
                    label_mapping[i]: prob for i, prob in enumerate(probabilities)
                }
            }
    
    def _get_taskA_analysis(self, predicted_class: int, confidence: float) -> str:
        """生成Task A分析建议"""
        if predicted_class == 0:  # Human
            if confidence > 0.8:
                return "文本表现出明显的人类写作特征，语言自然流畅"
            else:
                return "文本可能为人类创作，但存在一定的不确定性"
        else:  # AI
            if confidence > 0.8:
                return "文本具有典型的AI生成特征，建议进一步验证"
            else:
                return "文本可能为AI生成，但需要更多证据支持"
    
    def _get_taskB_analysis(self, predicted_class: int, confidence: float) -> str:
        """生成Task B分析建议"""
        source_names = {0: '人类', 1: 'GPT-4', 2: 'Claude', 3: 'Llama', 4: 'ERNIE'}
        source_name = source_names.get(predicted_class, '未知')
        
        if confidence > 0.7:
            return f"文本具有明显的{source_name}特征，溯源结果可靠"
        elif confidence > 0.5:
            return f"文本可能来源于{source_name}，但存在其他可能性"
        else:
            return f"文本来源不确定，{source_name}仅为可能性之一"
    
    def _get_source_distribution(self, probabilities: List[float]) -> Dict[str, float]:
        """获取来源分布"""
        return {
            self.label_mappings['taskB'][i]: round(prob * 100, 2)
            for i, prob in enumerate(probabilities)
        }
    
    def _create_error_response(self, error_msg: str) -> Dict:
        """创建错误响应"""
        return {
            'success': False,
            'error': error_msg,
            'label': 'Error',
            'confidence': 0.0
        }
    
    def get_model_info(self, task_type: str) -> Dict:
        """获取模型信息"""
        if task_type not in self.model_configs:
            return {'error': f'模型{task_type}未加载'}
        
        config = self.model_configs[task_type]
        return {
            'task_type': task_type,
            'model_path': config['path'],
            'num_classes': config['num_classes'],
            'label_mapping': self.label_mappings[task_type],
            'status': 'loaded'
        }
    
    def unload_model(self, task_type: str) -> bool:
        """卸载模型"""
        with self._lock:
            if task_type in self.models:
                del self.models[task_type]
                del self.tokenizers[task_type]
                del self.model_configs[task_type]
                logger.info(f"{task_type}模型已卸载")
                return True
            return False
    
    def get_loaded_models(self) -> List[str]:
        """获取已加载的模型列表"""
        return list(self.models.keys())

# 全局实例
global_model_manager = MultiModelManager()

def get_model_manager() -> MultiModelManager:
    """获取全局模型管理器实例"""
    return global_model_manager

if __name__ == "__main__":
    # 测试代码
    manager = get_model_manager()
    
    # 测试模型加载
    print("测试模型加载...")
    print("Task A加载状态:", manager.load_model('taskA'))
    print("Task B加载状态:", manager.load_model('taskB'))
    
    # 测试预测
    test_text = "人工智能的发展正在改变我们的生活方式。"
    print("\n测试Task A预测:")
    result_a = manager.predict('taskA', test_text)
    print(json.dumps(result_a, ensure_ascii=False, indent=2))
    
    print("\n测试Task B预测:")
    result_b = manager.predict('taskB', test_text)
    print(json.dumps(result_b, ensure_ascii=False, indent=2))
    
    print("\n已加载模型:", manager.get_loaded_models())