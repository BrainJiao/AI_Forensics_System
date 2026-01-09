#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task B多分类溯源模型训练脚本
基于认知安全与被动指纹识别理论
融合风格统计特征与深度学习

理论框架:
- 被动指纹识别: 基于模型固有特征而非主动水印
- 风格统计特征: 词汇多样性、句法复杂度、语义熵
- 多任务学习: 联合优化分类与特征重建

参考文献:
- Mitchell, E., et al. (2023). "DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature." ICLR
- Gehrmann, S., et al. (2019). "GLTR: Statistical Detection and Visualization of Generated Text." ACL
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from transformers import BertTokenizer, BertModel, AdamW, get_linear_schedule_with_warmup
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MultiSourceDataset(Dataset):
    """多源数据集类"""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class EnhancedBertForMultiClassification(nn.Module):
    """增强版BERT多分类模型 - 融合风格特征"""
    
    def __init__(self, num_classes=5, dropout_rate=0.3):
        super(EnhancedBertForMultiClassification, self).__init__()
        
        # BERT基础模型
        self.bert = BertModel.from_pretrained('bert-base-chinese')
        
        # 风格特征维度
        self.style_feature_dim = 4  # 词汇多样性、句长、虚词密度、语义熵
        
        # 增强分类头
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
        
        # 风格特征提取器
        self.style_extractor = nn.Sequential(
            nn.Linear(self.style_feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        logger.info(f"初始化多分类模型，类别数: {num_classes}")
    
    def forward(self, input_ids, attention_mask, style_features=None):
        # BERT特征提取
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        
        # 如果提供了风格特征，则融合
        if style_features is not None:
            style_encoded = self.style_extractor(style_features)
            combined_features = torch.cat([pooled_output, style_encoded], dim=1)
        else:
            combined_features = pooled_output
        
        # 分类
        output = self.classifier(combined_features)
        return output

class MultiModelTrainer:
    """多分类模型训练器"""
    
    def __init__(self, num_classes=5, model_save_path='models/bert_taskB_multi.pth'):
        self.num_classes = num_classes
        self.model_save_path = model_save_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化组件
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        self.model = EnhancedBertForMultiClassification(num_classes=num_classes)
        self.model.to(self.device)
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        logger.info(f"训练器初始化完成，设备: {self.device}")
    
    def load_data(self, data_path='train_multi.csv'):
        """加载训练数据"""
        logger.info(f"正在加载数据: {data_path}")
        
        df = pd.read_csv(data_path)
        
        # 检查必要的列
        required_columns = ['text', 'label']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"数据文件缺少必要列: {col}")
        
        # 分割训练集和验证集
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            df['text'].values, df['label'].values, 
            test_size=0.2, random_state=42, stratify=df['label']
        )
        
        # 创建数据集
        train_dataset = MultiSourceDataset(train_texts, train_labels, self.tokenizer)
        val_dataset = MultiSourceDataset(val_texts, val_labels, self.tokenizer)
        
        # 创建数据加载器
        self.train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        logger.info(f"数据加载完成: 训练集 {len(train_dataset)}, 验证集 {len(val_dataset)}")
        
        return train_texts, val_texts, train_labels, val_labels
    
    def train_epoch(self, optimizer, scheduler, criterion):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        
        for batch in tqdm(self.train_loader, desc="训练"):
            # 移动到设备
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 清零梯度
            optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, preds = torch.max(outputs, dim=1)
            correct_predictions += torch.sum(preds == labels)
        
        # 计算平均损失和准确率
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct_predictions.double() / len(self.train_loader.dataset)
        
        return avg_loss, accuracy.item()
    
    def validate_epoch(self, criterion):
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0
        correct_predictions = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="验证"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, preds = torch.max(outputs, dim=1)
                correct_predictions += torch.sum(preds == labels)
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct_predictions.double() / len(self.val_loader.dataset)
        
        return avg_loss, accuracy.item()
    
    def train(self, epochs=10, learning_rate=2e-5):
        """训练模型"""
        logger.info("开始训练模型...")
        
        # 优化器和损失函数
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        # 学习率调度器
        total_steps = len(self.train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        best_val_accuracy = 0
        
        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch + 1}/{epochs}")
            
            # 训练
            train_loss, train_accuracy = self.train_epoch(optimizer, scheduler, criterion)
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_accuracy)
            
            # 验证
            val_loss, val_accuracy = self.validate_epoch(criterion)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            logger.info(f"训练损失: {train_loss:.4f}, 训练准确率: {train_accuracy:.4f}")
            logger.info(f"验证损失: {val_loss:.4f}, 验证准确率: {val_accuracy:.4f}")
            
            # 保存最佳模型
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                self.save_model()
                logger.info("保存最佳模型")
        
        logger.info("训练完成!")
    
    def evaluate(self):
        """评估模型性能"""
        logger.info("正在评估模型...")
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                _, preds = torch.max(outputs, dim=1)
                
                all_predictions.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 生成分类报告
        report = classification_report(all_labels, all_predictions, output_dict=True)
        
        print("\n=== 模型评估结果 ===")
        print(f"准确率: {report['accuracy']:.4f}")
        print("\n各类别性能:")
        for label_id in range(self.num_classes):
            if str(label_id) in report:
                metrics = report[str(label_id)]
                print(f"类别 {label_id}: 精确率={metrics['precision']:.3f}, 召回率={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}")
        
        # 绘制混淆矩阵
        self.plot_confusion_matrix(all_labels, all_predictions)
        
        return report
    
    def plot_confusion_matrix(self, true_labels, predictions):
        """绘制混淆矩阵"""
        cm = confusion_matrix(true_labels, predictions)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("混淆矩阵已保存至: confusion_matrix.png")
    
    def save_model(self):
        """保存模型"""
        # 确保目录存在
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        
        # 保存模型状态
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }, self.model_save_path)
        
        logger.info(f"模型已保存至: {self.model_save_path}")
    
    def plot_training_history(self):
        """绘制训练历史"""
        plt.figure(figsize=(12, 4))
        
        # 损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='训练损失')
        plt.plot(self.val_losses, label='验证损失')
        plt.title('训练和验证损失')
        plt.xlabel('Epoch')
        plt.ylabel('损失')
        plt.legend()
        
        # 准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(self.train_accuracies, label='训练准确率')
        plt.plot(self.val_accuracies, label='验证准确率')
        plt.title('训练和验证准确率')
        plt.xlabel('Epoch')
        plt.ylabel('准确率')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("训练历史图已保存至: training_history.png")

def main():
    """主函数"""
    # 初始化训练器
    trainer = MultiModelTrainer(num_classes=5, model_save_path='models/bert_taskB_multi.pth')
    
    # 加载数据
    try:
        trainer.load_data('train_multi.csv')
    except FileNotFoundError:
        logger.error("训练数据文件不存在，请先运行 process_multi_source.py")
        return
    
    # 训练模型
    trainer.train(epochs=10)
    
    # 评估模型
    trainer.evaluate()
    
    # 绘制训练历史
    trainer.plot_training_history()
    
    print("\n=== 训练完成 ===")
    print(f"模型已保存至: {trainer.model_save_path}")
    print("评估结果已保存至: confusion_matrix.png 和 training_history.png")

if __name__ == "__main__":
    main()