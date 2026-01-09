#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI文本取证系统后端主程序 - 支持双模型独立调度
基于Flask框架实现RESTful API接口

架构更新:
- 集成MultiModelManager实现Task A/B双模型调度
- 新增task_type参数支持动态模型切换
- 保持Task A代码完全不动，Task B独立扩展
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 使用绝对导入路径
# 添加当前目录到Python路径，确保services模块可以被导入
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 使用相对路径导入
try:
    from services.detection_service import DetectionService
    from services.explain_service import ExplainService
    from services.multi_model_manager import get_model_manager
    from services.multi_model_manager import MultiModelManager
    from services.multi_model_manager import EnhancedBertForMultiClassification
    from services.multi_model_manager import ModelLoader
except ImportError:
    # 如果相对路径导入失败，尝试绝对路径
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from backend.services.detection_service import DetectionService
    from backend.services.explain_service import ExplainService
    from backend.services.multi_model_manager import get_model_manager
    from backend.services.multi_model_manager import MultiModelManager
    from backend.services.multi_model_manager import EnhancedBertForMultiClassification
    from backend.services.multi_model_manager import ModelLoader

# 初始化Flask应用
app = Flask(__name__, static_folder='../frontend', template_folder='../frontend')
CORS(app)  # 启用CORS，允许跨域请求

# 初始化服务实例
detection_service = DetectionService()
explain_service = ExplainService()
multi_model_manager = get_model_manager()

# 定义静态文件路由
@app.route('/styles.css')
def serve_styles():
    return send_from_directory(app.static_folder, 'styles.css')

@app.route('/app.js')
def serve_js():
    return send_from_directory(app.static_folder, 'app.js')

@app.route('/logo.png')
def serve_logo():
    return send_from_directory(app.static_folder, 'logo.png')

@app.route('/')
def index():
    """首页路由"""
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect_text():
    """
    单文本检测API - 支持双模型调度
    POST /api/detect
    请求体: {
        "text": "需要检测的文本", 
        "task_type": "binary"或"multi"
    }
    """
    try:
        # 获取请求数据
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': '请求体中缺少text字段'}), 400
        
        text = data['text'].strip()
        if not text:
            return jsonify({'error': '文本内容不能为空'}), 400
        
        # 获取任务类型，默认为binary（保持Task A兼容性）
        task_type = data.get('task_type', 'binary')
        
        # 根据任务类型选择模型
        if task_type == 'binary':
            # 使用Task A模型（保持原有逻辑）
            prediction = detection_service.predict(text)
            interpretability = explain_service.explain_prediction(text)
            
            result = {
                'task_type': 'binary',
                'prediction': prediction,
                'interpretability': interpretability
            }
            
        elif task_type == 'multi':
            # 使用Task B多分类模型
            taskB_result = multi_model_manager.predict('taskB', text)
            
            if not taskB_result['success']:
                return jsonify({'error': taskB_result['error']}), 500
            
            # 构建Task B响应格式
            result = {
                'task_type': 'multi',
                'prediction': {
                    'label': taskB_result['label'],
                    'confidence': taskB_result['confidence'],
                    'is_ai': taskB_result['label'] != 'Human',
                    'probability_ai': sum(prob for label, prob in taskB_result['probabilities'].items() 
                                         if label != 'Human'),
                    'probability_human': taskB_result['probabilities'].get('Human', 0.0)
                },
                'interpretability': {
                    'model_distribution': taskB_result['source_distribution'],
                    'analysis': taskB_result['analysis'],
                    'key_features': [
                        f"来源识别: {taskB_result['label']}",
                        f"置信度: {taskB_result['confidence']:.2%}",
                        taskB_result['analysis']
                    ]
                }
            }
            
        else:
            return jsonify({'error': f'不支持的任务类型: {task_type}'}), 400
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect/batch', methods=['POST'])
def detect_batch_text():
    """
    批量文本检测API - 支持双模型调度
    POST /api/detect/batch
    请求体: {
        "texts": ["文本1", "文本2", ...],
        "task_type": "binary"或"multi"
    }
    """
    try:
        # 获取请求数据
        data = request.get_json()
        if not data or 'texts' not in data:
            return jsonify({'error': '请求体中缺少texts字段'}), 400
        
        texts = data['texts']
        if not isinstance(texts, list) or len(texts) == 0:
            return jsonify({'error': 'texts必须是非空列表'}), 400
        
        # 获取任务类型，默认为binary
        task_type = data.get('task_type', 'binary')
        
        # 执行批量检测
        results = []
        for text in texts:
            if isinstance(text, str) and text.strip():
                if task_type == 'binary':
                    # Task A批量检测
                    prediction = detection_service.predict(text.strip())
                    results.append({
                        'text': text.strip(),
                        'prediction': prediction
                    })
                else:
                    # Task B批量检测
                    taskB_result = multi_model_manager.predict('taskB', text.strip())
                    if taskB_result['success']:
                        results.append({
                            'text': text.strip(),
                            'prediction': {
                                'label': taskB_result['label'],
                                'confidence': taskB_result['confidence'],
                                'is_ai': taskB_result['label'] != 'Human',
                                'source_distribution': taskB_result['source_distribution']
                            }
                        })
                    else:
                        results.append({
                            'text': text.strip(),
                            'error': taskB_result['error']
                        })
            else:
                results.append({
                    'text': text,
                    'error': '无效的文本内容'
                })
        
        return jsonify({'task_type': task_type, 'results': results}), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/status', methods=['GET'])
def get_models_status():
    """获取模型状态API"""
    try:
        # 获取已加载的模型信息
        loaded_models = multi_model_manager.get_loaded_models()
        
        model_info = {}
        for model_type in ['taskA', 'taskB']:
            model_info[model_type] = multi_model_manager.get_model_info(model_type)
        
        return jsonify({
            'loaded_models': loaded_models,
            'model_info': model_info,
            'system_status': 'running'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/load', methods=['POST'])
def load_model():
    """加载指定模型API"""
    try:
        data = request.get_json()
        task_type = data.get('task_type')
        
        if not task_type or task_type not in ['taskA', 'taskB']:
            return jsonify({'error': '无效的任务类型'}), 400
        
        success = multi_model_manager.load_model(task_type)
        
        if success:
            return jsonify({
                'success': True,
                'message': f'{task_type}模型加载成功',
                'model_info': multi_model_manager.get_model_info(task_type)
            }), 200
        else:
            return jsonify({'error': f'{task_type}模型加载失败'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/explain', methods=['POST'])
def explain_text():
    """
    可解释性分析API
    POST /api/explain
    请求体: {"text": "需要分析的文本", "method": "attention"}
    """
    try:
        # 获取请求数据
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': '请求体中缺少text字段'}), 400
        
        text = data['text'].strip()
        if not text:
            return jsonify({'error': '文本内容不能为空'}), 400
        
        # 执行可解释性分析
        interpretability = explain_service.explain_prediction(text)
        
        return jsonify(interpretability), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查API"""
    return jsonify({'status': 'ok', 'message': 'AI文本取证系统运行正常'}), 200

if __name__ == '__main__':
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI文本取证系统后端服务')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='服务监听地址')
    parser.add_argument('--port', type=int, default=5000, help='服务监听端口')
    parser.add_argument('--debug', type=bool, default=False, help='是否启用调试模式')
    
    args = parser.parse_args()
    
    print(f"\nAI文本取证系统后端服务启动中...")
    print(f"服务地址: http://{args.host}:{args.port}")
    print(f"调试模式: {args.debug}")
    
    # 预加载模型
    print("正在预加载模型...")
    try:
        multi_model_manager.load_model('taskA')
        print("✓ Task A模型加载成功")
    except Exception as e:
        print(f"✗ Task A模型加载失败: {e}")
    
    try:
        multi_model_manager.load_model('taskB')
        print("✓ Task B模型加载成功")
    except Exception as e:
        print(f"✗ Task B模型加载失败: {e}")
    
    print(f"\n按 Ctrl+C 停止服务\n")
    
    app.run(host=args.host, port=args.port, debug=args.debug)