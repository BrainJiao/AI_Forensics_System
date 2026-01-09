// AI文本取证系统 - GitHub Dark风格前端 - 支持双模型独立调度

// 全局变量
let confidenceGauge = null;
let attributionChart = null;
let sourceDistributionChart = null; // Task B溯源分布图
let isAnalysisRunning = false;
let currentTaskType = 'binary'; // 当前任务类型: binary 或 multi

// DOM元素
const elements = {
    textInput: document.getElementById('textInput'),
    fileUpload: document.getElementById('fileUpload'),
    runAnalysisBtn: document.getElementById('runAnalysis'),
    clearInputBtn: document.getElementById('clearInput'),
    saveResultsBtn: document.getElementById('saveResults'),
    loading: document.getElementById('loading'),
    results: document.getElementById('results'),
    confidenceValue: document.getElementById('confidenceValue'),
    timeValue: document.getElementById('timeValue'),
    lengthValue: document.getElementById('lengthValue'),
    depthValue: document.getElementById('depthValue'),
    statusBadge: document.getElementById('statusBadge'),
    confidenceGauge: document.getElementById('confidenceGauge'),
    attributionChart: document.getElementById('attributionChart'),
    explanationText: document.getElementById('explanationText'),
    textFeatures: document.getElementById('textFeatures'),
    confidenceDistribution: document.getElementById('confidenceDistribution'),
    historyTableBody: document.getElementById('historyTableBody'),
    taskBResult: document.getElementById('taskBResult'),
    expandExplanation: document.getElementById('expandExplanation'),
    explanationSection: document.getElementById('explanationSection'),
    settingsBtn: document.getElementById('settingsBtn'),
    closeSettings: document.getElementById('closeSettings'),
    settingsPanel: document.getElementById('settingsPanel'),
    detectionTypeRadios: document.querySelectorAll('input[name="detection-type"]'),
    confidenceThreshold: document.getElementById('confidence-threshold'),
    thresholdValue: document.getElementById('threshold-num'),
    clearHistoryBtn: document.getElementById('clearHistory'),
    // Task B相关元素
    taskTypeRadios: document.querySelectorAll('input[name="task-type"]'),
    sourceDistributionChart: document.getElementById('sourceDistributionChart'),
    taskBResults: document.getElementById('taskBResults'),
    modelSourceInfo: document.getElementById('modelSourceInfo')
};

// 初始化函数
document.addEventListener('DOMContentLoaded', () => {
    // 默认隐藏结果区域
    elements.results.style.display = 'none';
    
    // 隐藏Task B结果区域
    if (elements.taskBResults) {
        elements.taskBResults.style.display = 'none';
    }
    
    // 清空可能存在的默认历史记录（仅在开发环境使用，实际部署时可移除）
    localStorage.removeItem('analysisHistory');
    
    initializeCharts();
    bindEvents();
    loadHistory();
    updateThresholdValue();
    
    // 初始状态下禁用分析按钮
    elements.runAnalysisBtn.disabled = true;
    
    // 监听任务类型切换
    if (elements.taskTypeRadios) {
        elements.taskTypeRadios.forEach(radio => {
            radio.addEventListener('change', handleTaskTypeChange);
        });
    }
});

// 处理任务类型切换
function handleTaskTypeChange(event) {
    currentTaskType = event.target.value;
    
    // 更新界面显示
    updateUIForTaskType();
    
    console.log(`切换到任务类型: ${currentTaskType}`);
}

// 根据任务类型更新界面
function updateUIForTaskType() {
    if (currentTaskType === 'binary') {
        // Task A: 显示基础检测界面
        if (elements.taskBResults) {
            elements.taskBResults.style.display = 'none';
        }
        if (elements.results) {
            elements.results.style.display = 'block';
        }
        // 更新按钮文本
        elements.runAnalysisBtn.textContent = '开始检测';
    } else {
        // Task B: 显示溯源分析界面
        if (elements.results) {
            elements.results.style.display = 'none';
        }
        if (elements.taskBResults) {
            elements.taskBResults.style.display = 'block';
        }
        // 更新按钮文本
        elements.runAnalysisBtn.textContent = '开始溯源分析';
    }
}

// 初始化图表
function initializeCharts() {
    // 置信度仪表盘
    confidenceGauge = echarts.init(elements.confidenceGauge);
    const gaugeOption = {
        backgroundColor: 'transparent',
        animation: false, // 默认不显示动画
        series: [{
            type: 'gauge',
            radius: '85%',
            startAngle: 180,
            endAngle: 0,
            pointer: {
                show: false // 默认隐藏指针
            },
            axisLine: {
                lineStyle: {
                    width: 25,
                    color: [
                        [0.4, '#2da44e'], // 人类 (0-40%)
                        [0.7, '#d9901a'], // 模糊 (40-70%)
                        [1, '#d73a49']   // AI (70-100%)
                    ]
                }
            },
            axisLabel: {
                show: true,
                fontSize: 14,
                color: '#adbac7',
                distance: 15, // 调整标签与仪表盘的距离
                formatter: function (value) {
                    // 只显示关键刻度
                    if (value % 20 === 0) {
                        return value;
                    }
                    return '';
                }
            },
            axisTick: {
                show: true,
                splitNumber: 10, // 减少刻度数量
                length: 8,
                lineStyle: {
                    color: '#30363d',
                    width: 2
                }
            },
            splitLine: {
                show: true,
                length: 20,
                splitNumber: 5, // 减少分割线数量
                lineStyle: {
                    width: 3,
                    color: '#30363d'
                }
            },
            detail: {
                show: false // 默认隐藏详情
            },
            data: [{
                value: 0,
                name: '请输入你要检测的文本',
                nameTextStyle: {
                    fontSize: 18,
                    color: '#adbac7',
                    offsetCenter: [0, '75%']
                }
            }]
        }]
    };
    confidenceGauge.setOption(gaugeOption);

    // 溯源分析饼图
    attributionChart = echarts.init(elements.attributionChart);
    const pieOption = {
        backgroundColor: 'transparent',
        tooltip: {
            trigger: 'item',
            formatter: '{b}: {c}%'
        },
        legend: {
            orient: 'vertical',
            right: 10,
            top: 'center',
            textStyle: {
                color: '#adbac7'
            }
        },
        series: [{
            name: '来源分布',
            type: 'pie',
            radius: ['40%', '70%'],
            center: ['40%', '50%'],
            avoidLabelOverlap: false,
            label: {
                show: false
            },
            emphasis: {
                label: {
                    show: true,
                    fontSize: 18,
                    fontWeight: 'bold'
                }
            },
            labelLine: {
                show: false
            },
            data: []
        }]
    };
    attributionChart.setOption(pieOption);

    // Task B溯源分布柱状图
    if (elements.sourceDistributionChart) {
        sourceDistributionChart = echarts.init(elements.sourceDistributionChart);
        const barOption = {
            backgroundColor: 'transparent',
            tooltip: {
                trigger: 'axis',
                axisPointer: {
                    type: 'shadow'
                },
                formatter: function(params) {
                    return `${params[0].name}: ${params[0].value}%`;
                }
            },
            grid: {
                left: '3%',
                right: '4%',
                bottom: '3%',
                containLabel: true
            },
            xAxis: {
                type: 'category',
                data: ['Human', 'GPT-4', 'Claude', 'Llama', 'ERNIE'],
                axisLabel: {
                    color: '#adbac7',
                    fontSize: 12
                },
                axisLine: {
                    lineStyle: {
                        color: '#444c56'
                    }
                }
            },
            yAxis: {
                type: 'value',
                max: 100,
                axisLabel: {
                    color: '#adbac7',
                    formatter: '{value}%'
                },
                axisLine: {
                    lineStyle: {
                        color: '#444c56'
                    }
                },
                splitLine: {
                    lineStyle: {
                        color: '#30363d',
                        type: 'dashed'
                    }
                }
            },
            series: [{
                data: [0, 0, 0, 0, 0],
                type: 'bar',
                barWidth: '60%',
                itemStyle: {
                    color: function(params) {
                        const colors = ['#2da44e', '#d73a49', '#8250df', '#d9901a', '#0969da'];
                        return colors[params.dataIndex] || '#555';
                    }
                },
                label: {
                    show: true,
                    position: 'top',
                    formatter: '{c}%',
                    color: '#adbac7'
                }
            }]
        };
        sourceDistributionChart.setOption(barOption);
    }
}

// 绑定事件
function bindEvents() {
    // 文本输入监听
    elements.textInput.addEventListener('input', function() {
        const hasText = this.value.trim().length > 0;
        elements.runAnalysisBtn.disabled = !hasText;
        
        // 实时更新文本统计
        updateTextStats(this.value);
    });
    
    // 文件上传监听
    elements.fileUpload.addEventListener('change', handleFileUpload);
    
    // 按钮事件
    elements.runAnalysisBtn.addEventListener('click', runAnalysis);
    elements.clearInputBtn.addEventListener('click', clearInput);
    elements.saveResultsBtn.addEventListener('click', saveResults);
    elements.clearHistoryBtn.addEventListener('click', clearHistory);
    
    // 设置面板事件
    elements.settingsBtn.addEventListener('click', toggleSettings);
    elements.closeSettings.addEventListener('click', toggleSettings);
    
    // 置信度阈值滑动条
    elements.confidenceThreshold.addEventListener('input', updateThresholdValue);
    
    // 检测类型切换
    elements.detectionTypeRadios.forEach(radio => {
        radio.addEventListener('change', function() {
            console.log('检测类型切换为:', this.value);
        });
    });
    
    // 解释展开/收起
    if (elements.expandExplanation) {
        elements.expandExplanation.addEventListener('click', function() {
            const isExpanded = elements.explanationSection.style.display === 'block';
            elements.explanationSection.style.display = isExpanded ? 'none' : 'block';
            this.textContent = isExpanded ? '展开解释' : '收起解释';
        });
    }
}

// 处理文件上传
function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    
    // 检查文件类型
    if (!file.type.includes('text') && !file.name.endsWith('.txt')) {
        showNotification('请上传文本文件(.txt)', 'error');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = function(e) {
        const content = e.target.result;
        elements.textInput.value = content;
        
        // 启用分析按钮
        elements.runAnalysisBtn.disabled = false;
        
        // 更新文本统计
        updateTextStats(content);
        
        showNotification('文件加载成功', 'success');
    };
    
    reader.onerror = function() {
        showNotification('文件读取失败', 'error');
    };
    
    reader.readAsText(file);
}

// 运行分析
async function runAnalysis() {
    const text = elements.textInput.value.trim();
    if (!text) {
        showNotification('请输入要分析的文本', 'error');
        return;
    }
    
    isAnalysisRunning = true;
    elements.runAnalysisBtn.disabled = true;
    elements.loading.style.display = 'block';
    
    try {
        // 根据当前任务类型选择API
        const apiUrl = '/api/detect';
        const requestBody = {
            text: text,
            task_type: currentTaskType
        };
        
        const response = await fetch(apiUrl, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestBody)
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        
        // 根据任务类型显示结果
        if (currentTaskType === 'binary') {
            displayResults(result);
        } else {
            displayTaskBResults(result);
        }
        
        // 保存到历史记录
        saveToHistory(text, result);
        
    } catch (error) {
        console.error('分析失败:', error);
        showNotification('分析失败，请检查网络连接或稍后重试', 'error');
    } finally {
        isAnalysisRunning = false;
        elements.runAnalysisBtn.disabled = false;
        elements.loading.style.display = 'none';
    }
}

// 显示Task B溯源分析结果
function displayTaskBResults(result) {
    if (!result.prediction || !result.interpretability) {
        showNotification('分析结果格式错误', 'error');
        return;
    }
    
    const prediction = result.prediction;
    const interpretability = result.interpretability;
    
    // 更新溯源分布图
    if (sourceDistributionChart && interpretability.model_distribution) {
        const distribution = interpretability.model_distribution;
        const data = [
            distribution.Human || 0,
            distribution['GPT-4'] || 0,
            distribution.Claude || 0,
            distribution.Llama || 0,
            distribution.ERNIE || 0
        ];
        
        sourceDistributionChart.setOption({
            series: [{
                data: data
            }]
        });
    }
    
    // 更新模型来源信息
    if (elements.modelSourceInfo) {
        elements.modelSourceInfo.innerHTML = `
            <div class="source-info">
                <h4>溯源分析结果</h4>
                <div class="source-details">
                    <div class="source-item">
                        <span class="source-label">识别来源:</span>
                        <span class="source-value ${prediction.label.toLowerCase()}">${prediction.label}</span>
                    </div>
                    <div class="source-item">
                        <span class="source-label">置信度:</span>
                        <span class="source-value">${(prediction.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="source-item">
                        <span class="source-label">分析建议:</span>
                        <span class="source-analysis">${interpretability.analysis}</span>
                    </div>
                </div>
            </div>
        `;
    }
    
    // 显示Task B结果区域
    if (elements.taskBResults) {
        elements.taskBResults.style.display = 'block';
    }
    
    // 显示详细分布信息
    if (interpretability.model_distribution) {
        const distributionHtml = Object.entries(interpretability.model_distribution)
            .map(([source, percentage]) => 
                `<div class="distribution-item">
                    <span class="source-name">${source}:</span>
                    <span class="source-percentage">${percentage}%</span>
                </div>`
            ).join('');
        
        if (elements.modelSourceInfo) {
            elements.modelSourceInfo.innerHTML += `
                <div class="distribution-details">
                    <h5>详细分布</h5>
                    ${distributionHtml}
                </div>
            `;
        }
    }
    
    showNotification('溯源分析完成', 'success');
}

// 更新文本统计信息
function updateTextStats(text) {
    const charCount = text.length;
    const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
    const lineCount = text ? text.split('\n').length : 0;
    
    // 更新统计显示（如果有对应的DOM元素）
    if (elements.lengthValue) {
        elements.lengthValue.textContent = `${charCount}字符 / ${wordCount}词 / ${lineCount}行`;
    }
}

// 显示通知
function showNotification(message, type = 'info') {
    // 创建通知元素
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.innerHTML = `
        <span class="notification-message">${message}</span>
        <button class="notification-close" onclick="this.parentElement.remove()">×</button>
    `;
    
    // 添加样式
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 12px 16px;
        border-radius: 6px;
        color: #adbac7;
        font-size: 14px;
        z-index: 1000;
        max-width: 300px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        ${type === 'error' ? 'background: #d73a49;' : 
          type === 'success' ? 'background: #2da44e;' : 
          'background: #444c56;'}
    `;
    
    // 添加到页面
    document.body.appendChild(notification);
    
    // 3秒后自动移除
    setTimeout(() => {
        if (notification.parentElement) {
            notification.remove();
        }
    }, 3000);
}

// 清空输入
function clearInput() {
    elements.textInput.value = '';
    elements.fileUpload.value = '';
    elements.runAnalysisBtn.disabled = true;
    
    // 重置统计信息
    updateTextStats('');
    
    // 隐藏结果区域
    elements.results.style.display = 'none';
    if (elements.taskBResults) {
        elements.taskBResults.style.display = 'none';
    }
    
    showNotification('输入已清空', 'info');
}

// 保存结果
function saveResults() {
    const text = elements.textInput.value.trim();
    if (!text) {
        showNotification('没有可保存的结果', 'error');
        return;
    }
    
    // 创建保存内容
    const timestamp = new Date().toLocaleString('zh-CN');
    const content = `AI文本取证分析结果\n时间: ${timestamp}\n\n分析文本:\n${text}\n\n`;
    
    // 创建Blob并下载
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ai_forensics_${Date.now()}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    
    showNotification('结果已保存', 'success');
}

// 加载历史记录
function loadHistory() {
    const history = JSON.parse(localStorage.getItem('analysisHistory') || '[]');
    if (elements.historyTableBody) {
        elements.historyTableBody.innerHTML = history.map((item, index) => `
            <tr>
                <td>${index + 1}</td>
                <td>${item.timestamp}</td>
                <td>${item.text.substring(0, 50)}${item.text.length > 50 ? '...' : ''}</td>
                <td>${item.result.prediction?.label || '未知'}</td>
                <td>${(item.result.prediction?.confidence * 100 || 0).toFixed(1)}%</td>
            </tr>
        `).join('');
    }
}

// 切换设置面板
function toggleSettings() {
    const isVisible = elements.settingsPanel.style.display === 'block';
    elements.settingsPanel.style.display = isVisible ? 'none' : 'block';
}

// 更新阈值显示
function updateThresholdValue() {
    if (elements.thresholdValue) {
        elements.thresholdValue.textContent = elements.confidenceThreshold.value + '%';
    }
}

// 保存到历史记录
function saveToHistory(text, result) {
    const history = JSON.parse(localStorage.getItem('analysisHistory') || '[]');
    const newEntry = {
        timestamp: new Date().toLocaleString('zh-CN'),
        text: text,
        result: result
    };
    
    // 限制历史记录数量为50条
    history.unshift(newEntry);
    if (history.length > 50) {
        history.pop();
    }
    
    localStorage.setItem('analysisHistory', JSON.stringify(history));
    loadHistory();
}

// 清空历史记录
function clearHistory() {
    if (confirm('确定要清空所有历史记录吗？')) {
        localStorage.removeItem('analysisHistory');
        if (elements.historyTableBody) {
            elements.historyTableBody.innerHTML = '';
        }
        showNotification('历史记录已清空', 'success');
    }
}

// 显示基础检测结果（保持原有逻辑）
function displayResults(result) {
    if (!result.prediction || !result.interpretability) {
        showNotification('分析结果格式错误', 'error');
        return;
    }
    
    const prediction = result.prediction;
    const interpretability = result.interpretability;
    
    // 更新置信度仪表盘
    if (confidenceGauge) {
        confidenceGauge.setOption({
            animation: true,
            series: [{
                data: [{
                    value: prediction.confidence * 100,
                    name: prediction.label === 'AI' ? 'AI生成内容' : '人类创作',
                    nameTextStyle: {
                        fontSize: 16,
                        color: prediction.label === 'AI' ? '#d73a49' : '#2da44e',
                        offsetCenter: [0, '75%']
                    }
                }],
                detail: {
                    show: true,
                    formatter: '{value}%',
                    fontSize: 24,
                    color: prediction.label === 'AI' ? '#d73a49' : '#2da44e',
                    offsetCenter: [0, '40%']
                }
            }]
        });
    }
    
    // 更新溯源分析饼图
    if (attributionChart && interpretability.model_distribution) {
        const distribution = interpretability.model_distribution;
        const pieData = Object.entries(distribution).map(([name, value]) => ({
            name: name,
            value: value
        }));
        
        attributionChart.setOption({
            series: [{
                data: pieData
            }]
        });
    }
    
    // 更新统计信息
    if (elements.confidenceValue) {
        elements.confidenceValue.textContent = `${(prediction.confidence * 100).toFixed(1)}%`;
    }
    if (elements.statusBadge) {
        elements.statusBadge.textContent = prediction.label;
        elements.statusBadge.className = `status-badge ${prediction.label.toLowerCase()}`;
    }
    
    // 显示结果区域
    elements.results.style.display = 'block';
    
    showNotification('分析完成', 'success');
}

// 页面加载完成后更新任务清单
document.addEventListener('DOMContentLoaded', function() {
    // 延迟执行以确保页面完全加载
    setTimeout(updateTodoList, 1000);
});