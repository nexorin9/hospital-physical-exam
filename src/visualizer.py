"""
可视化模块
使用 matplotlib/plotly 生成医院体检报告的可视化图表（时序图、热力图、雷达图）
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from typing import List, Dict, Any, Optional
import base64
import io

# 设置非交互式后端
matplotlib.use('Agg')

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 指标中文名称映射
INDICATOR_NAMES_CN: Dict[str, str] = {
    "outpatient_volume": "门诊量",
    "bed_turnover": "床位周转率",
    "infection_rate": "感染率",
    "complaint_rate": "投诉率",
    "avg_length_of_stay": "平均住院天数",
    "emergency_visits": "急诊量",
    "surgery_count": "手术量",
    "revenue_10000": "收入（万元）",
}

# 配色方案（适合打印的配色）
COLORS = {
    "primary": "#2563eb",      # 蓝色
    "secondary": "#7c3aed",     # 紫色
    "success": "#059669",      # 绿色
    "warning": "#d97706",       # 橙色
    "danger": "#dc2626",       # 红色
    "neutral": "#6b7280",      # 灰色
    "background": "#f9fafb",   # 浅灰背景
    "grid": "#e5e7eb",         # 网格线
}

# 风险等级颜色
RISK_COLORS = {
    "健康": "#059669",
    "亚健康": "#d97706",
    "需关注": "#ea580c",
    "危险": "#dc2626",
}


def _get_indicator_cn(name: str) -> str:
    """获取指标中文名称"""
    return INDICATOR_NAMES_CN.get(name, name)


def _ensure_output_dir(output_path: str) -> Path:
    """确保输出目录存在"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_time_series(
    df: pd.DataFrame,
    indicators: List[str],
    output_path: str,
    scores: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    anomaly_indices: Optional[List[int]] = None
) -> str:
    """
    绘制各指标时间序列图，标注异常点。

    Args:
        df: 包含 date 和指标列的 DataFrame
        indicators: 要绘制的指标列表
        output_path: 输出图片路径
        scores: 异常分数数组（可选）
        threshold: 异常阈值（可选）
        anomaly_indices: 异常数据点的索引列表（可选）

    Returns:
        str: 输出图片路径
    """
    if "date" not in df.columns:
        raise ValueError("DataFrame 必须包含 'date' 列")

    n_indicators = len(indicators)
    if n_indicators == 0:
        raise ValueError("指标列表不能为空")

    # 计算合适的行数
    n_cols = 2
    n_rows = (n_indicators + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    fig.suptitle("医院运营指标时序图", fontsize=16, fontweight='bold', y=1.02)

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    dates = pd.to_datetime(df["date"])

    # 确定异常点的索引
    if anomaly_indices is None and scores is not None and threshold is not None:
        anomaly_indices = [i for i, s in enumerate(scores) if s >= threshold]

    for idx, indicator in enumerate(indicators):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        if indicator not in df.columns:
            ax.set_title(_get_indicator_cn(indicator))
            ax.text(0.5, 0.5, f"指标 '{indicator}' 不存在",
                    ha='center', va='center', transform=ax.transAxes)
            continue

        values = df[indicator].values
        line, = ax.plot(dates, values, color=COLORS["primary"], linewidth=1.5, label=indicator)

        # 标注异常点
        if anomaly_indices:
            for ai in anomaly_indices:
                if 0 <= ai < len(values):
                    ax.scatter(dates.iloc[ai], values[ai], color=COLORS["danger"], s=50, zorder=5)

        # 绘制均值线
        mean_val = values.mean()
        ax.axhline(y=mean_val, color=COLORS["neutral"], linestyle='--', linewidth=1, alpha=0.7, label=f"均值: {mean_val:.2f}")

        ax.set_title(_get_indicator_cn(indicator), fontsize=12, fontweight='bold')
        ax.set_xlabel("日期")
        ax.set_ylabel("数值")
        ax.grid(True, alpha=0.3, color=COLORS["grid"])
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 添加图例
        ax.legend(loc='upper right', fontsize=8)

    # 隐藏多余的子图
    for idx in range(n_indicators, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].set_visible(False)

    plt.tight_layout()
    _ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return output_path


def plot_heatmap(df: pd.DataFrame, output_path: str, method: str = "pearson") -> str:
    """
    绘制指标相关性热力图。

    Args:
        df: 包含指标的 DataFrame
        output_path: 输出图片路径
        method: 相关系数计算方法 ('pearson', 'spearman', 'kendall')

    Returns:
        str: 输出图片路径
    """
    # 提取数值列（排除 date）
    numeric_cols = [col for col in df.columns if col != "date" and pd.api.types.is_numeric_dtype(df[col])]

    if len(numeric_cols) < 2:
        raise ValueError("需要至少2个数值型指标来计算相关性")

    # 计算相关矩阵
    corr_matrix = df[numeric_cols].corr(method=method)

    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制热力图
    im = ax.imshow(corr_matrix.values, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)

    # 设置刻度标签
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels([_get_indicator_cn(col) for col in numeric_cols], rotation=45, ha='right')
    ax.set_yticklabels([_get_indicator_cn(col) for col in numeric_cols])

    # 在每个单元格中添加数值
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            val = corr_matrix.values[i, j]
            color = 'white' if abs(val) > 0.5 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=9)

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('相关系数', fontsize=10)

    ax.set_title(f'指标相关性热力图（{method}）', fontsize=14, fontweight='bold', pad=10)

    plt.tight_layout()
    _ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return output_path


def plot_radar(
    current: Dict[str, float],
    benchmark: Dict[str, float],
    indicators: List[str],
    output_path: str
) -> str:
    """
    绘制雷达图（当前值 vs 基准值）。

    Args:
        current: 当前指标值字典 {指标名: 值}
        benchmark: 基准指标值字典 {指标名: 值}
        indicators: 要展示的指标列表
        output_path: 输出图片路径

    Returns:
        str: 输出图片路径
    """
    # 过滤有效的指标
    valid_indicators = [ind for ind in indicators if ind in current and ind in benchmark]

    if len(valid_indicators) < 3:
        raise ValueError("雷达图需要至少3个有效指标")

    n_indicators = len(valid_indicators)

    # 计算角度
    angles = np.linspace(0, 2 * np.pi, n_indicators, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    # 归一化函数
    def normalize(values: np.ndarray) -> np.ndarray:
        """将值归一化到 0-1 范围"""
        min_val = values.min()
        max_val = values.max()
        if max_val == min_val:
            return np.ones_like(values) * 0.5
        return (values - min_val) / (max_val - min_val)

    # 获取当前值和基准值
    current_values = np.array([current[ind] for ind in valid_indicators])
    benchmark_values = np.array([benchmark[ind] for ind in valid_indicators])

    # 合并用于归一化
    all_values = np.concatenate([current_values, benchmark_values])
    normalized_current = normalize(all_values)[:n_indicators]
    normalized_benchmark = normalize(all_values)[n_indicators:]

    # 闭合图形
    normalized_current = np.append(normalized_current, normalized_current[0])
    normalized_benchmark = np.append(normalized_benchmark, normalized_benchmark[0])

    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    # 绘制基准值（背景）
    ax.fill(angles, normalized_benchmark, color=COLORS["neutral"], alpha=0.2)
    ax.plot(angles, normalized_benchmark, color=COLORS["neutral"], linewidth=1.5, linestyle='--', label='基准值')

    # 绘制当前值
    ax.fill(angles, normalized_current, color=COLORS["primary"], alpha=0.3)
    ax.plot(angles, normalized_current, color=COLORS["primary"], linewidth=2, label='当前值')

    # 设置角度标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([_get_indicator_cn(ind) for ind in valid_indicators], fontsize=10)

    # 设置标题
    ax.set_title('医院运营指标雷达图\n（当前值 vs 基准值）', fontsize=14, fontweight='bold', pad=20)

    # 添加图例
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    _ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return output_path


def plot_anomaly_timeline(
    scores: np.ndarray,
    dates: List[str],
    output_path: str,
    threshold: Optional[float] = None,
    risk_level: Optional[str] = None
) -> str:
    """
    绘制异常分数时间线。

    Args:
        scores: 异常分数数组
        dates: 日期列表
        output_path: 输出图片路径
        threshold: 异常阈值（可选）
        risk_level: 风险等级（可选）

    Returns:
        str: 输出图片路径
    """
    if len(scores) != len(dates):
        raise ValueError("scores 和 dates 长度必须一致")

    # 转换日期
    date_objects = pd.to_datetime(dates)

    # 确定阈值
    if threshold is None:
        threshold = np.percentile(scores, 90)

    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 6))

    # 根据风险等级选择颜色
    if risk_level and risk_level in RISK_COLORS:
        line_color = RISK_COLORS[risk_level]
    else:
        line_color = COLORS["primary"]

    # 绘制分数线
    ax.plot(date_objects, scores, color=line_color, linewidth=2, marker='o', markersize=4, label='异常分数')

    # 填充区域
    ax.fill_between(date_objects, scores, alpha=0.3, color=line_color)

    # 绘制阈值线
    ax.axhline(y=threshold, color=COLORS["danger"], linestyle='--', linewidth=2, label=f'异常阈值: {threshold:.2f}')

    # 标注异常点
    anomaly_mask = scores >= threshold
    anomaly_dates = date_objects[anomaly_mask]
    anomaly_scores = scores[anomaly_mask]
    ax.scatter(anomaly_dates, anomaly_scores, color=COLORS["danger"], s=80, zorder=5, label=f'异常点: {len(anomaly_scores)}个')

    # 设置标题和标签
    ax.set_title('异常分数时间线', fontsize=14, fontweight='bold')
    ax.set_xlabel('日期', fontsize=11)
    ax.set_ylabel('异常分数 (0-1)', fontsize=11)

    # 设置网格
    ax.grid(True, alpha=0.3, color=COLORS["grid"])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # 设置Y轴范围
    ax.set_ylim(0, 1.05)

    # 添加图例
    ax.legend(loc='upper right')

    # 添加风险等级标注
    if risk_level:
        ax.text(0.02, 0.98, f'风险等级: {risk_level}', transform=ax.transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor=RISK_COLORS.get(risk_level, COLORS["neutral"]), alpha=0.3))

    plt.tight_layout()
    _ensure_output_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return output_path


def _fig_to_base64(fig) -> str:
    """将 matplotlib 图形转换为 base64 编码"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.close(fig)
    return img_base64


def _read_image_as_base64(image_path: str) -> str:
    """读取图片并转换为 base64 编码"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def generate_html_report(
    charts: Dict[str, str],
    report_text: str,
    output_path: str,
    risk_level: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> str:
    """
    生成包含所有图表和文字报告的 HTML 文件。

    Args:
        charts: 图表路径字典 {chart_name: image_path}
        report_text: 报告文本
        output_path: 输出 HTML 文件路径
        risk_level: 风险等级信息（可选）
        metadata: 元数据信息（可选）

    Returns:
        str: 输出 HTML 文件路径
    """
    # 读取所有图表
    chart_images = {}
    for name, path in charts.items():
        if Path(path).exists():
            chart_images[name] = _read_image_as_base64(path)

    # 生成元数据HTML
    metadata_html = ""
    if metadata:
        metadata_items = []
        for key, value in metadata.items():
            key_cn = {
                "date_range": "报告周期",
                "total_records": "数据记录数",
                "anomaly_count": "异常点数",
                "syndrome_count": "症候群数",
            }.get(key, key)
            metadata_items.append(f"<span class='meta-item'><strong>{key_cn}:</strong> {value}</span>")
        metadata_html = "<div class='metadata'>" + "".join(metadata_items) + "</div>"

    # 生成风险等级HTML
    risk_html = ""
    if risk_level:
        level = risk_level.get("level", "未知")
        color = RISK_COLORS.get(level, COLORS["neutral"])
        risk_html = f"""
        <div class='risk-badge' style='background-color: {color};'>
            <span class='risk-label'>风险等级</span>
            <span class='risk-value'>{level}</span>
        </div>
        """

    # 生成图表HTML
    charts_html = []
    chart_configs = {
        "time_series": {"title": "指标时序图", "class": "chart-full"},
        "heatmap": {"title": "相关性热力图", "class": "chart-half"},
        "radar": {"title": "雷达图", "class": "chart-half"},
        "anomaly_timeline": {"title": "异常时间线", "class": "chart-full"},
    }

    for name, img_data in chart_images.items():
        config = chart_configs.get(name, {"title": name, "class": "chart-full"})
        charts_html.append(f"""
        <div class='chart-container {config["class"]}'>
            <h3>{config["title"]}</h3>
            <img src='data:image/png;base64,{img_data}' alt='{config["title"]}' />
        </div>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>医院体检报告</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Microsoft YaHei', 'SimHei', Arial, sans-serif;
            background-color: {COLORS["background"]};
            color: #1f2937;
            line-height: 1.6;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, {COLORS["primary"]}, {COLORS["secondary"]});
            color: white;
            padding: 30px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 28px;
            margin-bottom: 10px;
        }}
        .header .subtitle {{
            font-size: 14px;
            opacity: 0.9;
        }}
        .content {{
            padding: 30px;
        }}
        .metadata {{
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            padding: 15px 20px;
            background: {COLORS["background"]};
            border-radius: 8px;
            margin-bottom: 20px;
        }}
        .meta-item {{
            font-size: 14px;
            color: #4b5563;
        }}
        .risk-badge {{
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 10px 20px;
            border-radius: 25px;
            color: white;
            margin-bottom: 20px;
            font-size: 16px;
        }}
        .risk-label {{
            font-size: 12px;
            opacity: 0.9;
        }}
        .risk-value {{
            font-weight: bold;
            font-size: 18px;
        }}
        .report-section {{
            margin-bottom: 30px;
        }}
        .report-section h2 {{
            font-size: 18px;
            color: {COLORS["primary"]};
            border-left: 4px solid {COLORS["primary"]};
            padding-left: 12px;
            margin-bottom: 15px;
        }}
        .report-content {{
            background: {COLORS["background"]};
            padding: 20px;
            border-radius: 8px;
            font-size: 14px;
            line-height: 1.8;
            white-space: pre-wrap;
        }}
        .charts-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-top: 20px;
        }}
        .chart-container {{
            background: white;
            border-radius: 8px;
            padding: 15px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        }}
        .chart-container.chart-full {{
            grid-column: span 2;
        }}
        .chart-container h3 {{
            font-size: 14px;
            color: #374151;
            margin-bottom: 10px;
            text-align: center;
        }}
        .chart-container img {{
            width: 100%;
            height: auto;
            border-radius: 4px;
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #9ca3af;
            font-size: 12px;
            border-top: 1px solid {COLORS["grid"]};
        }}
        @media (max-width: 768px) {{
            .charts-grid {{
                grid-template-columns: 1fr;
            }}
            .chart-container.chart-full {{
                grid-column: span 1;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 医院体检报告</h1>
            <p class="subtitle">基于多变量异常检测与症候群识别分析</p>
        </div>
        <div class="content">
            {risk_html}
            {metadata_html}
            <div class="report-section">
                <h2>📋 报告详情</h2>
                <div class="report-content">{report_text}</div>
            </div>
            <div class="report-section">
                <h2>📊 可视化分析</h2>
                <div class="charts-grid">
                    {"".join(charts_html)}
                </div>
            </div>
        </div>
        <div class="footer">
            <p>本报告由 医院体检报告生成器 自动生成 | 报告时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>"""

    _ensure_output_dir(output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return output_path


def generate_all_charts(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    anomaly_indices: List[int],
    output_dir: str,
    risk_level: Optional[Dict[str, Any]] = None,
    benchmark: Optional[Dict[str, float]] = None
) -> Dict[str, str]:
    """
    生成所有图表。

    Args:
        df: DataFrame
        scores: 异常分数数组
        threshold: 异常阈值
        anomaly_indices: 异常数据点索引列表
        output_dir: 输出目录
        risk_level: 风险等级信息（可选）
        benchmark: 基准指标值字典（可选）

    Returns:
        Dict[str, str]: 图表路径字典
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    indicators = [col for col in df.columns if col != "date"]
    dates = df["date"].tolist()

    chart_paths = {}

    # 1. 时序图
    chart_paths["time_series"] = str(output_dir / "time_series.png")
    plot_time_series(df, indicators, chart_paths["time_series"], scores, threshold, anomaly_indices)

    # 2. 热力图
    chart_paths["heatmap"] = str(output_dir / "heatmap.png")
    plot_heatmap(df, chart_paths["heatmap"])

    # 3. 雷达图
    chart_paths["radar"] = str(output_dir / "radar.png")
    if benchmark:
        current = {ind: float(df[ind].iloc[-1]) for ind in indicators if ind in df.columns}
        plot_radar(current, benchmark, indicators, chart_paths["radar"])
    else:
        # 使用均值作为基准
        current = {ind: float(df[ind].iloc[-1]) for ind in indicators if ind in df.columns}
        bench = {ind: float(df[ind].mean()) for ind in indicators if ind in df.columns}
        plot_radar(current, bench, indicators, chart_paths["radar"])

    # 4. 异常时间线
    chart_paths["anomaly_timeline"] = str(output_dir / "anomaly_timeline.png")
    risk_level_str = risk_level.get("level") if risk_level else None
    plot_anomaly_timeline(scores, dates, chart_paths["anomaly_timeline"], threshold, risk_level_str)

    return chart_paths
