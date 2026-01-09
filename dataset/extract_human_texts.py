#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从train.csv中提取label为0的人类生成文本，并保存到单独的CSV文件中
"""

import pandas as pd
import os

def extract_human_texts():
    """提取人类生成文本"""
    # 读取train.csv文件
    train_file = "train.csv"
    
    if not os.path.exists(train_file):
        print(f"错误：文件 {train_file} 不存在")
        return
    
    # 读取CSV文件
    df = pd.read_csv(train_file)
    
    print(f"原始数据集共有 {len(df)} 条记录")
    print(f"标签分布：")
    print(df['label'].value_counts())
    
    # 提取label为0的人类文本
    human_df = df[df['label'] == 0]
    
    print(f"\n提取到 {len(human_df)} 条人类生成文本（label=0）")
    
    # 随机抽取500条记录
    human_500 = human_df.sample(n=500, random_state=42)
    
    print(f"随机抽取500条人类文本")
    
    # 保存到新的CSV文件
    output_file = "human_texts.csv"
    human_500.to_csv(output_file, index=False, encoding='utf-8')
    
    print(f"500条人类文本已保存到 {output_file}")
    
    # 显示前几条记录作为验证
    print("\n前5条抽取的人类文本示例：")
    for i, (text, label) in enumerate(zip(human_500['text'].head(), human_500['label'].head())):
        print(f"{i+1}. 文本长度: {len(text)} 字符")
        print(f"   标签: {label}")
        print(f"   文本预览: {text[:100]}...")
        print()

if __name__ == "__main__":
    extract_human_texts()