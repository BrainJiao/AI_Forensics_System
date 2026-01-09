#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BERT模型训练脚本 - 显卡加速优化版本
"""

import torch
import numpy as np
import pandas as pd
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    BertTokenizer,
    BertModel,
    BertPreTrainedModel,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from torch import nn
from datasets import Dataset

# ==================== 环境自检 ====================
def check_environment():
    print("正在检查环境...")
    if not torch.cuda.is_available():
        print("❌ 错误：检测不到 CUDA！请先运行 pip install torch --index-url https://download.pytorch.org/whl/cu118")
        raise RuntimeError("CUDA 不可用，无法启动显卡加速训练。")
    
    device_name = torch.cuda.get_device_name(0)
    print(f"✅ CUDA 可用！检测到 GPU: {device_name}")
    # 显存优化设置
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# 设置日志
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('bert_training.log'),
                              logging.StreamHandler()])
logger = logging.getLogger(__name__)

# ==================== 增强模型定义 ====================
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
            
        return {"loss": loss, "logits": logits}

# ==================== 核心工具函数 ====================
def compute_metrics(pred):
    labels = pred.label_ids
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    preds = logits.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}

def train_bert():
    check_environment()
    
    # 参数配置
    DATA_PATH = '../dataset/train.csv' # 请确保路径正确
    MODEL_NAME = 'bert-base-chinese'
    OUTPUT_PATH = './models/detector_model'
    
    # 1. 加载数据
    logger.info("正在加载并预处理数据...")
    df = pd.read_csv(DATA_PATH)
    train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = Dataset.from_pandas(train_df).map(tokenize, batched=True)
    eval_ds = Dataset.from_pandas(eval_df).map(tokenize, batched=True)
    
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    eval_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    # 2. 初始化模型
    model = EnhancedBertForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=2,
        id2label={0: "Human", 1: "AI"},
        label2id={"Human": 0, "AI": 1}
    )

    # 3. 训练参数设定 (针对 RTX 3050 4GB 显存优化)
    training_args = TrainingArguments(
        output_dir='./models/checkpoints',
        num_train_epochs=1,
        per_device_train_batch_size=4,        # 调至4配合fp16
        gradient_accumulation_steps=8,        # 4*8=32有效Batch
        learning_rate=3e-5,
        weight_decay=0.01,
        fp16=True,                            # 开启混合精度加速
        logging_steps=50,
        eval_strategy="no",                   # 训练中不考试，减少显存压力
        save_strategy="no",
        report_to=None,
        optim="adamw_torch_fused"             # 显卡加速专用优化器
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics
    )

    # 4. 执行训练与强制保存
    logger.info("🚀 开始显卡加速训练...")
    try:
        trainer.train()
        logger.info("训练完成，正在进行最终评估...")
        results = trainer.evaluate()
        print(f"最终准确率: {results['eval_accuracy']:.4f}")
    except Exception as e:
        logger.error(f"训练中途出错: {e}")
    finally:
        logger.info(f"💾 正在强制保存模型至: {OUTPUT_PATH}")
        trainer.save_model(OUTPUT_PATH)
        tokenizer.save_pretrained(OUTPUT_PATH)
        print("✨ 模型已安全保存到硬盘，现在可以放心关闭窗口或运行网页后端了。")

if __name__ == '__main__':
    train_bert()