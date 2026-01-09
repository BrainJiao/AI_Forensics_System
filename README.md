# AI文本取证系统

## 项目背景

本项目是一个基于BERT模型的AI文本取证系统，旨在检测文本是否由AI生成（如ChatGPT）或人类生成，并提供可解释性分析。该系统是本科毕业设计的一部分，将传统机器学习架构重构为基于BERT的深度学习架构。

## 项目目录结构

```
AI_Forensics_System/
├── dataset/                 # 数据集目录
│   ├── train.csv           # 训练数据集（text, label）
│   ├── all.jsonl           # 原始数据集
│   └── process_hc3.py      # 数据集处理脚本
├── model_training/         # 模型训练模块
│   ├── train_bert.py       # BERT训练脚本
│   ├── models/             # 训练好的模型权重
│   ├── verify_model.py     # 模型验证脚本
│   ├── simple_verify.py    # 简单验证脚本
│   ├── bert_training.log   # 训练日志
│   └── venv/               # 虚拟环境
├── backend/                # 后端服务
│   ├── app.py              # Flask主程序
│   ├── services/           # 业务服务
│   │   ├── detection_service.py  # 检测服务
│   │   └── explain_service.py    # 可解释性服务
│   └── utils/              # 工具函数
├── frontend/               # 前端界面
│   ├── index.html          # 主页面
│   ├── styles.css          # 样式文件
│   ├── app.js              # JavaScript逻辑
│   └── logo.png            # 系统logo
├── requirements.txt        # 项目依赖
├── test_api.py             # API测试脚本
└── README.md               # 项目说明
```

## 功能特性（已实现）

### ✅ 1. 模型训练
- ✅ 基于`bert-base-chinese`模型
- ✅ 支持二分类（人类 vs AI）
- ✅ 预留多分类（溯源）接口
- ✅ 支持混合精度训练（fp16）
- ✅ 批量大小自适应调整
- ✅ 模型验证和测试脚本

### ✅ 2. 推理服务
- ✅ 单例模式加载模型，避免内存溢出
- ✅ 提供RESTful API接口
- ✅ 支持单文本检测
- ✅ 错误处理和日志记录

### ✅ 3. 可解释性分析
- ✅ 提取BERT模型的Attention权重
- ✅ 计算Token级别的梯度重要性
- ✅ 支持可视化关键词热力图
- ✅ 返回Top K权重最高的Token

### ✅ 4. 前端界面
- ✅ **Task A完成**: 检测结果仪表盘（置信度仪表盘）
- ✅ 简洁直观的GitHub Dark主题界面
- ✅ 实时文本输入和检测
- ✅ AI概率仪表盘显示
- ✅ 文本特征和置信度分布展示
- ✅ 深度诊断报告生成
- ✅ 历史记录管理（保存、加载、预览）
- ✅ 响应式布局支持
- ✅ 文件上传支持
- ✅ 加载动画和状态反馈

## 安装步骤

### 1. 环境要求
- Python 3.8+
- PyTorch 2.0+
- 推荐使用GPU加速

### 2. 安装依赖

```bash
# 进入项目目录
cd AI_Forensics_System

# 安装依赖
pip install -r requirements.txt
```

### 3. 数据准备

确保`dataset/train.csv`文件存在，格式如下：

```csv
text,label
"这是一段人类写的文本",0
"这是一段AI生成的文本",1
```

- `text`：文本内容
- `label`：0表示人类生成，1表示AI生成

如果需要处理原始数据集，可以使用`dataset/process_hc3.py`脚本：

```bash
cd dataset
python process_hc3.py
```

## 使用方法

### 1. 训练模型

```bash
# 进入模型训练目录
cd model_training

# 运行训练脚本
python train_bert.py --mode classification --epochs 10 --batch_size 16 --lr 2e-5
```

**训练参数说明：**
- `--mode`: 训练模式，可选`classification`（二分类）或`multi-class`（多分类，预留）
- `--epochs`: 训练轮数
- `--batch_size`: 批量大小
- `--lr`: 学习率
- `--fp16`: 是否使用混合精度训练
- `--max_length`: 文本最大长度

### 2. 启动后端服务

```bash
# 进入后端目录
cd backend

# 启动Flask服务
python app.py --host 0.0.0.0 --port 5000
```

服务将在`http://localhost:5000`启动。

### 3. 启动前端服务

```bash
# 进入前端目录
cd frontend

# 启动HTTP服务器
python -m http.server 8000
```

然后在浏览器中访问`http://localhost:8000`。

## API接口说明（已实现）

### 1. 单文本检测

**URL:** `/api/detect`
**Method:** `POST`
**Content-Type:** `application/json`

**请求体：**
```json
{
  "text": "这是一段需要检测的文本"
}
```

**响应：**
```json
{
  "prediction": {
    "predicted_label": 1,
    "probability_human": 0.15,
    "probability_ai": 0.85
  },
  "interpretability": {
    "tokens": ["[CLS]", "这", "是", "一", "段", "需", "要", "检", "测", "的", "文", "本", "[SEP]"],
    "weights": [0.0, 0.05, 0.08, 0.12, 0.15, 0.20, 0.18, 0.22, 0.15, 0.10, 0.08, 0.05, 0.0],
    "top_k_tokens": ["检", "要", "需", "段", "测"],
    "top_k_weights": [0.22, 0.20, 0.18, 0.15, 0.15]
  }
}
```

## 系统使用流程

1. **启动服务**：分别启动后端和前端服务
2. **输入文本**：在前端界面的文本输入框中输入要检测的文本
3. **运行检测**：点击"Run Analysis"按钮开始检测
4. **查看结果**：
   - 检测结果仪表盘显示AI可能性百分比
   - 文本特征分析显示复杂度、重复度和正式度
   - 深度诊断报告显示AI/Human倾向特征
   - 历史记录自动保存检测结果

## 界面功能详解

### 检测结果仪表盘（Task A，已完成）
- **置信度仪表盘**：直观显示AI生成文本的置信度
- **加载动画**：检测过程中显示取证流程的阶段性动画
- **默认状态**：初始显示"请输入你要检测的文本"提示

### 文本特征分析
- **复杂度**：分析文本的语法和语义复杂度
- **重复度**：分析文本中的重复内容比例
- **正式度**：分析文本的正式程度

### 深度诊断报告
- **AI倾向特征**：列出文本中可能由AI生成的特征
- **人类倾向特征**：列出文本中可能由人类生成的特征

### 历史记录管理
- **侧边栏预览**：显示最近3条检测记录
- **完整历史**：支持查看所有历史检测记录
- **动态更新**：检测完成后自动更新历史记录

## 性能优化

### 1. 显存管理
- 模型训练时自动检测GPU显存，调整batch_size
- 支持混合精度训练

### 2. 推理速度
- 单例模式加载模型，避免重复加载
- 批处理推理支持

### 3. 前端优化
- 异步加载和渲染
- 响应式设计，支持不同屏幕尺寸
- 优化的用户体验，包括加载状态和操作反馈

## 技术栈

- **深度学习框架**：PyTorch
- **预训练模型**：BERT (bert-base-chinese)
- **Web框架**：Flask
- **前端**：HTML, CSS, JavaScript, ECharts
- **数据处理**：pandas, numpy
- **可视化**：ECharts

## 已解决的问题

1. **前端界面问题**：
   - ✅ 修复了检测结果仪表盘默认显示加载动画的问题
   - ✅ 移除了历史记录中的虚假数据
   - ✅ 实现了历史记录的动态生成和更新
   - ✅ 优化了用户体验，添加了明确的操作反馈

2. **性能问题**：
   - ✅ 优化了模型加载和推理速度
   - ✅ 实现了显存自适应管理

3. **功能完整性**：
   - ✅ 完成了Task A（检测结果仪表盘）
   - ✅ 实现了完整的检测流程
   - ✅ 实现了历史记录管理功能

## 未来改进

1. 支持更多预训练模型（如ERNIE、RoBERTa）
2. 添加多分类（溯源）功能
3. 优化前端界面，添加更多可视化效果
4. 增加批量导入和导出功能
5. 支持更多语言

## 许可证

MIT License

## 联系方式

如有问题，请联系项目负责人。