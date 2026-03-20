# Hospital Physical Exam Report Generator

Treats hospital operational indicators (bed turnover, outpatient volume, infection rate, complaint rate, etc.) as "vital signs," uses multivariate anomaly detection algorithms to identify "syndromes," and combines with LLM to generate human-like hospital physical exam reports, helping managers quickly discover systemic problems that single indicators cannot reveal.

## Tech Stack

- **Python 3.10+**
- **pandas** - Data processing
- **numpy** - Numerical computation
- **scikit-learn** - Anomaly detection algorithms (Isolation Forest, One-Class SVM)
- **matplotlib / plotly** - Data visualization
- **OpenAI / Anthropic** - LLM report generation
- **python-dotenv** - Environment variable management

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure API Keys (Optional)

Create a `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

If API keys are not configured, the program runs in template report mode (dry-run).

### Run Physical Exam Report Generation

```bash
python main.py --input data/sample_indicators.json --output output/report.html
```

Dry-run mode (without LLM calls):

```bash
python main.py --input data/sample_indicators.json --output output/report.html --dry-run
```

Specify detection method:

```bash
python main.py --input data/sample_indicators.json --method isolation_forest
python main.py --input data/sample_indicators.json --method one_class_svm
```

## Features

- Multi-format data support (JSON/CSV)
- Multivariate anomaly detection (Isolation Forest / One-Class SVM)
- Syndrome pattern recognition (Thursday congestion syndrome, infection clustering period, etc.)
- LLM-generated human-like physical exam reports
- Visualization charts (time series, heatmap, radar chart)
- HTML report generation

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI Entry (main.py)                      │
│  --input --output --method --api-key --dry-run                  │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                      Data Layer (data_loader.py)               │
│  load_json() / load_csv() → normalize() → get_indicator_names() │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                  Multivariate Anomaly Detection (detector.py) │
│  IsolationForestDetector / OneClassSVMDetector                   │
│  compute_anomaly_score() → get_anomaly_threshold()              │
│  get_top_anomalies() → normalize_scores()                        │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                   Syndrome Recognition (syndrome.py)            │
│  detect_syndrome() / detect_all_syndromes()                      │
│  SyndromeReport → Temporal correlation detection                │
└─────────────────────────┬───────────────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
┌─────────────────────┐       ┌─────────────────────────┐
│  LLM Report Gen     │       │    Visualization        │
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
          │   HTML Report Gen       │
          │  generate_html_report()  │
          │  Charts + Text Report   │
          └─────────────────────────┘
```

## Project Structure

```
hospital-physical-exam/
├── .gitignore
├── requirements.txt
├── README.md
├── buymeacoffee.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py    # Data layer
│   ├── detector.py       # Anomaly detection engine
│   ├── syndrome.py       # Syndrome recognition
│   ├── reporter.py       # LLM report generation
│   ├── visualizer.py     # Visualization module
│   └── main.py           # CLI entry
└── data/
    └── sample_indicators.json  # Sample data
```

## Sample Output

The generated HTML report contains the following sections:

### Report Header

- **Report Period**: Data time range
- **Record Count**: Total records analyzed
- **Anomaly Count**: Detected anomalous records
- **Syndrome Count**: Identified syndromes
- **Risk Level** (colored badge): Healthy / Sub-healthy / Attention Needed / Dangerous

### Report Body

1. **Report Summary**: LLM-generated overall assessment summarizing hospital operational health
2. **Anomaly Indicator Analysis**: Lists specific anomalous indicators and their deviation levels
3. **Syndrome Interpretation**: Detailed explanation of detected syndromes (e.g., "Infection Clustering Period," "Thursday Congestion Syndrome")
4. **Improvement Recommendations**: Improvement suggestions generated based on syndrome types
5. **Predicted Recovery Time**: Estimated time range for anomalous indicators to return to normal

### Visualization Charts

- **Time Series Chart**: Indicator changes over time, anomalies marked in red
- **Heatmap**: Correlation matrix between indicators
- **Radar Chart**: Comparison between current values and baseline
- **Anomaly Timeline**: Trend of anomaly scores over time

### Sample Screenshot

![Report Screenshot](output/report_screenshot.png)

## Algorithm Description

### Anomaly Detection

Uses Isolation Forest and One-Class SVM algorithms for multivariate anomaly detection. By analyzing the correlations between multiple indicators, it identifies anomaly patterns that cannot be discovered by single indicators.

### Syndrome Recognition

Predefined common hospital operational syndrome patterns:

- **Weekend Low Syndrome**: Significant drop in outpatient and emergency volume on weekends
- **Thursday Congestion Syndrome**: Abnormal increase in outpatient volume on Thursdays
- **Infection Clustering Period**:连续多日感染率上升
- **Bed Turnover Decline + Complaint Increase**: Resource shortage linked with service decline

## Custom Syndromes

Modify the `syndrome_patterns` dictionary in `syndrome.py` to add new syndrome patterns:

```python
syndrome_patterns = {
    "New Syndrome Name": {
        "conditions": [
            {"indicator": "indicator_name", "operator": ">", "threshold": value},
        ],
        "severity": "high/medium/low",
        "description": "syndrome description"
    }
}
```

## API Configuration

Supports both OpenAI and Anthropic LLMs:

- OpenAI: Set `OPENAI_API_KEY`, default model `gpt-4`
- Anthropic: Set `ANTHROPIC_API_KEY`, default model `claude-3-sonnet-20240229`
