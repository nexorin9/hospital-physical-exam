# 医院体检报告生成器

将医院运营指标（床位周转、门诊量、院内感染率、投诉率等）视为「生命体征」，用多变量异常检测算法识别「症候群」，结合 LLM 生成拟人化医院体检报告，帮助管理者快速发现单一指标无法揭示的系统性问题。

## 技术栈

- **Python 3.10+**
- **pandas** - 数据处理
- **numpy** - 数值计算
- **scikit-learn** - 异常检测算法（Isolation Forest、One-Class SVM）
- **matplotlib / plotly** - 数据可视化
- **OpenAI / Anthropic** - LLM 报告生成
- **python-dotenv** - 环境变量管理

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置 API 密钥（可选）

创建 `.env` 文件：

```env
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

如不配置 API 密钥，将使用模板报告模式（dry-run）运行。

### 运行体检报告生成

```bash
python main.py --input data/sample_indicators.json --output output/report.html
```

Dry-run 模式（不调用 LLM）：

```bash
python main.py --input data/sample_indicators.json --output output/report.html --dry-run
```

指定检测方法：

```bash
python main.py --input data/sample_indicators.json --method isolation_forest
python main.py --input data/sample_indicators.json --method one_class_svm
```

## 功能列表

- 多数据格式支持（JSON/CSV）
- 多变量异常检测（Isolation Forest / One-Class SVM）
- 症候群模式识别（周四拥堵综合征、感染聚集期等）
- LLM 生成拟人化体检报告
- 可视化图表（时序图、热力图、雷达图）
- HTML 报告生成

## 技术架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI 入口 (main.py)                       │
│  --input --output --method --api-key --dry-run                  │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                      数据接入层 (data_loader.py)                  │
│  load_json() / load_csv() → normalize() → get_indicator_names() │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                  多变量异常检测 (detector.py)                     │
│  IsolationForestDetector / OneClassSVMDetector                   │
│  compute_anomaly_score() → get_anomaly_threshold()              │
│  get_top_anomalies() → normalize_scores()                        │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                   症候群识别 (syndrome.py)                        │
│  detect_syndrome() / detect_all_syndromes()                      │
│  SyndromeReport → 时间相关性检测                                 │
└─────────────────────────┬───────────────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
┌─────────────────────┐       ┌─────────────────────────┐
│  LLM 报告生成        │       │    可视化模块           │
│  (reporter.py)      │       │    (visualizer.py)     │
│  build_prompt()      │       │  plot_time_series()    │
│  generate_report()   │       │  plot_heatmap()        │
│  generate_summary()  │       │  plot_radar()          │
│  generate_recs()     │       │  plot_anomaly_timeline()│
└─────────┬───────────┘       └────────────┬────────────┘
          │                                │
          └────────────┬────────────────────┘
                       ▼
          ┌─────────────────────────┐
          │   HTML 报告生成          │
          │  generate_html_report()  │
          │  图表 + 文字报告整合      │
          └─────────────────────────┘
```

## 项目结构

```
hospital-physical-exam/
├── .gitignore
├── requirements.txt
├── README.md
├── buymeacoffee.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py    # 数据接入层
│   ├── detector.py       # 异常检测引擎
│   ├── syndrome.py       # 症候群识别
│   ├── reporter.py       # LLM 报告生成
│   ├── visualizer.py     # 可视化模块
│   └── main.py           # CLI 入口
└── data/
    └── sample_indicators.json  # 示例数据
```

## 示例输出

运行后生成的 HTML 报告包含以下内容：

### 报告头部

- **报告周期**：数据时间范围
- **数据记录数**：分析的总记录数
- **异常点数**：检测到的异常记录数
- **症候群数**：识别到的症候群数量
- **风险等级**（彩色徽章）：健康 / 亚健康 / 需关注 / 危险

### 报告正文

1. **报告摘要**：LLM 生成的总体评估，概述医院运营健康状况
2. **异常指标分析**：列出具体异常指标及其偏离程度
3. **症候群解读**：详细说明检测到的症候群（如"感染聚集期""周四拥堵综合征"）
4. **整改建议**：根据症候群类型生成的改进建议
5. **预测回归时间**：预计异常指标恢复正常的时间范围

### 可视化图表

- **时序图**：各指标随时间变化，异常点用红色标注
- **热力图**：指标间的相关性矩阵
- **雷达图**：当前值与基准值的对比
- **异常时间线**：异常分数随时间的变化趋势

### 示例截图

![报告截图](output/report_screenshot.png)

## 算法说明

### 异常检测

使用 Isolation Forest 和 One-Class SVM 两种算法进行多变量异常检测。通过分析多个指标之间的联动关系，识别单一指标无法发现的异常模式。

### 症候群识别

预定义常见医院运营症候群模式：

- **周末低谷症**：周末门诊量、急诊量显著下降
- **周四拥堵综合征**：周四门诊量异常增高
- **感染聚集期**：连续多日感染率上升
- **床位周转下降+投诉上升**：资源紧张与服务下降联动

## 自定义症候群

在 `syndrome.py` 中修改 `syndrome_patterns` 字典即可添加新的症候群模式：

```python
syndrome_patterns = {
    "新症候群名称": {
        "conditions": [
            {"indicator": "指标名", "operator": ">", "threshold": 阈值},
        ],
        "severity": "高/中/低",
        "description": "症候群描述"
    }
}
```

## API 配置

支持 OpenAI 和 Anthropic 两种 LLM：

- OpenAI: 设置 `OPENAI_API_KEY`，默认模型 `gpt-4`
- Anthropic: 设置 `ANTHROPIC_API_KEY`，默认模型 `claude-3-sonnet-20240229`

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
