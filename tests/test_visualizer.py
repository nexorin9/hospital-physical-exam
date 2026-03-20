"""
可视化模块测试
"""

import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import tempfile
import os
from pathlib import Path

# 添加 src 目录到 path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualizer import (
    plot_time_series,
    plot_heatmap,
    plot_radar,
    plot_anomaly_timeline,
    generate_html_report,
    generate_all_charts,
    INDICATOR_NAMES_CN,
)


@pytest.fixture
def sample_df():
    """创建示例数据 DataFrame"""
    dates = pd.date_range("2026-02-01", periods=10, freq="D").strftime("%Y-%m-%d")
    data = {
        "date": dates,
        "outpatient_volume": [4820, 5100, 4950, 5050, 5200, 3800, 2900, 4780, 5020, 4900],
        "bed_turnover": [8.5, 8.7, 8.6, 8.8, 8.9, 7.5, 6.8, 8.4, 8.6, 8.5],
        "infection_rate": [0.12, 0.11, 0.13, 0.10, 0.09, 0.15, 0.18, 0.12, 0.11, 0.13],
        "complaint_rate": [0.8, 0.6, 0.7, 0.5, 0.4, 1.2, 1.5, 0.7, 0.6, 0.8],
        "avg_length_of_stay": [5.2, 5.1, 5.3, 5.0, 4.9, 5.8, 6.2, 5.1, 5.2, 5.3],
        "emergency_visits": [320, 335, 328, 340, 355, 280, 220, 318, 332, 325],
        "surgery_count": [45, 48, 46, 50, 52, 30, 20, 44, 47, 45],
        "revenue_10000": [1280, 1350, 1310, 1380, 1420, 1050, 820, 1260, 1330, 1290],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_scores():
    """创建示例异常分数"""
    return np.array([0.2, 0.3, 0.15, 0.25, 0.8, 0.85, 0.9, 0.35, 0.28, 0.22])


@pytest.fixture
def temp_dir():
    """创建临时目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


class TestPlotTimeSeries:
    """测试时序图生成"""

    def test_plot_time_series_basic(self, sample_df, temp_dir):
        """测试基本时序图生成"""
        indicators = ["outpatient_volume", "bed_turnover", "infection_rate"]
        output_path = os.path.join(temp_dir, "time_series.png")

        result = plot_time_series(sample_df, indicators, output_path)

        assert os.path.exists(result)
        assert result == output_path

    def test_plot_time_series_with_anomalies(self, sample_df, sample_scores, temp_dir):
        """测试带异常标注的时序图"""
        indicators = ["outpatient_volume", "bed_turnover"]
        output_path = os.path.join(temp_dir, "time_series_anomaly.png")
        threshold = 0.5
        anomaly_indices = [4, 5, 6]

        result = plot_time_series(
            sample_df, indicators, output_path,
            scores=sample_scores, threshold=threshold,
            anomaly_indices=anomaly_indices
        )

        assert os.path.exists(result)

    def test_plot_time_series_empty_indicators(self, sample_df, temp_dir):
        """测试空指标列表"""
        output_path = os.path.join(temp_dir, "time_series.png")

        with pytest.raises(ValueError, match="指标列表不能为空"):
            plot_time_series(sample_df, [], output_path)

    def test_plot_time_series_missing_date(self, temp_dir):
        """测试缺少日期列"""
        df = pd.DataFrame({"col1": [1, 2, 3]})
        output_path = os.path.join(temp_dir, "time_series.png")

        with pytest.raises(ValueError, match="必须包含 'date' 列"):
            plot_time_series(df, ["col1"], output_path)


class TestPlotHeatmap:
    """测试热力图生成"""

    def test_plot_heatmap_basic(self, sample_df, temp_dir):
        """测试基本热力图生成"""
        output_path = os.path.join(temp_dir, "heatmap.png")

        result = plot_heatmap(sample_df, output_path)

        assert os.path.exists(result)
        assert result == output_path

    def test_plot_heatmap_less_than_two_columns(self, temp_dir):
        """测试指标少于2个的情况"""
        df = pd.DataFrame({
            "date": ["2026-02-01", "2026-02-02"],
            "outpatient_volume": [100, 200]
        })
        output_path = os.path.join(temp_dir, "heatmap.png")

        with pytest.raises(ValueError, match="需要至少2个数值型指标"):
            plot_heatmap(df, output_path)


class TestPlotRadar:
    """测试雷达图生成"""

    def test_plot_radar_basic(self, temp_dir):
        """测试基本雷达图生成"""
        current = {
            "outpatient_volume": 5000,
            "bed_turnover": 8.5,
            "infection_rate": 0.12,
            "complaint_rate": 0.6,
        }
        benchmark = {
            "outpatient_volume": 4800,
            "bed_turnover": 8.0,
            "infection_rate": 0.10,
            "complaint_rate": 0.5,
        }
        indicators = list(current.keys())
        output_path = os.path.join(temp_dir, "radar.png")

        result = plot_radar(current, benchmark, indicators, output_path)

        assert os.path.exists(result)
        assert result == output_path

    def test_plot_radar_less_than_three_indicators(self, temp_dir):
        """测试指标少于3个的情况"""
        current = {"outpatient_volume": 5000, "bed_turnover": 8.5}
        benchmark = {"outpatient_volume": 4800, "bed_turnover": 8.0}
        indicators = list(current.keys())
        output_path = os.path.join(temp_dir, "radar.png")

        with pytest.raises(ValueError, match="雷达图需要至少3个有效指标"):
            plot_radar(current, benchmark, indicators, output_path)


class TestPlotAnomalyTimeline:
    """测试异常时间线生成"""

    def test_plot_anomaly_timeline_basic(self, sample_scores, temp_dir):
        """测试基本异常时间线"""
        dates = [f"2026-02-{i+1:02d}" for i in range(len(sample_scores))]
        output_path = os.path.join(temp_dir, "anomaly_timeline.png")

        result = plot_anomaly_timeline(sample_scores, dates, output_path)

        assert os.path.exists(result)
        assert result == output_path

    def test_plot_anomaly_timeline_with_threshold(self, sample_scores, temp_dir):
        """测试带阈值的异常时间线"""
        dates = [f"2026-02-{i+1:02d}" for i in range(len(sample_scores))]
        output_path = os.path.join(temp_dir, "anomaly_timeline.png")
        threshold = 0.5

        result = plot_anomaly_timeline(sample_scores, dates, output_path, threshold=threshold)

        assert os.path.exists(result)

    def test_plot_anomaly_timeline_with_risk_level(self, sample_scores, temp_dir):
        """测试带风险等级的异常时间线"""
        dates = [f"2026-02-{i+1:02d}" for i in range(len(sample_scores))]
        output_path = os.path.join(temp_dir, "anomaly_timeline.png")

        result = plot_anomaly_timeline(
            sample_scores, dates, output_path,
            threshold=0.5, risk_level="危险"
        )

        assert os.path.exists(result)

    def test_plot_anomaly_timeline_length_mismatch(self, temp_dir):
        """测试数据长度不匹配"""
        scores = np.array([0.2, 0.3, 0.4])
        dates = ["2026-02-01", "2026-02-02"]
        output_path = os.path.join(temp_dir, "anomaly_timeline.png")

        with pytest.raises(ValueError, match="长度必须一致"):
            plot_anomaly_timeline(scores, dates, output_path)


class TestGenerateHtmlReport:
    """测试 HTML 报告生成"""

    def test_generate_html_report_basic(self, temp_dir):
        """测试基本 HTML 报告生成"""
        charts = {
            "time_series": os.path.join(temp_dir, "time_series.png"),
            "heatmap": os.path.join(temp_dir, "heatmap.png"),
            "radar": os.path.join(temp_dir, "radar.png"),
            "anomaly_timeline": os.path.join(temp_dir, "anomaly_timeline.png"),
        }

        # 创建空图表文件
        for path in charts.values():
            Path(path).touch()

        report_text = "这是测试报告内容。"
        output_path = os.path.join(temp_dir, "report.html")

        result = generate_html_report(charts, report_text, output_path)

        assert os.path.exists(result)
        assert result == output_path

        # 验证 HTML 内容
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()
            assert "医院体检报告" in content
            assert report_text in content

    def test_generate_html_report_with_metadata(self, temp_dir):
        """测试带元数据的 HTML 报告"""
        charts = {}
        report_text = "测试报告"
        output_path = os.path.join(temp_dir, "report.html")

        metadata = {
            "date_range": "2026-02-01 至 2026-02-10",
            "total_records": 10,
            "anomaly_count": 3,
        }

        result = generate_html_report(
            charts, report_text, output_path,
            metadata=metadata
        )

        assert os.path.exists(result)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()
            assert "2026-02-01 至 2026-02-10" in content
            assert "10" in content

    def test_generate_html_report_with_risk_level(self, temp_dir):
        """测试带风险等级的 HTML 报告"""
        charts = {}
        report_text = "测试报告"
        output_path = os.path.join(temp_dir, "report.html")

        risk_level = {
            "level": "危险",
            "score": 0.85,
            "description": "检测到严重异常"
        }

        result = generate_html_report(
            charts, report_text, output_path,
            risk_level=risk_level
        )

        assert os.path.exists(result)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()
            assert "危险" in content


class TestGenerateAllCharts:
    """测试批量图表生成"""

    def test_generate_all_charts_basic(self, sample_df, sample_scores, temp_dir):
        """测试批量生成所有图表"""
        threshold = 0.5
        anomaly_indices = [4, 5, 6]
        output_dir = os.path.join(temp_dir, "charts")

        chart_paths = generate_all_charts(
            sample_df, sample_scores, threshold,
            anomaly_indices, output_dir
        )

        assert "time_series" in chart_paths
        assert "heatmap" in chart_paths
        assert "radar" in chart_paths
        assert "anomaly_timeline" in chart_paths

        for path in chart_paths.values():
            assert os.path.exists(path)

    def test_generate_all_charts_with_benchmark(self, sample_df, sample_scores, temp_dir):
        """测试带基准值的批量图表生成"""
        threshold = 0.5
        anomaly_indices = [4, 5, 6]
        output_dir = os.path.join(temp_dir, "charts")

        benchmark = {
            "outpatient_volume": 4800,
            "bed_turnover": 8.0,
            "infection_rate": 0.10,
            "complaint_rate": 0.5,
            "avg_length_of_stay": 5.0,
            "emergency_visits": 320,
            "surgery_count": 45,
            "revenue_10000": 1250,
        }

        chart_paths = generate_all_charts(
            sample_df, sample_scores, threshold,
            anomaly_indices, output_dir,
            benchmark=benchmark
        )

        for path in chart_paths.values():
            assert os.path.exists(path)


class TestIndicatorNames:
    """测试指标名称映射"""

    def test_indicator_names_exist(self):
        """测试指标名称映射存在"""
        assert "outpatient_volume" in INDICATOR_NAMES_CN
        assert "bed_turnover" in INDICATOR_NAMES_CN
        assert "infection_rate" in INDICATOR_NAMES_CN
        assert INDICATOR_NAMES_CN["outpatient_volume"] == "门诊量"
        assert INDICATOR_NAMES_CN["bed_turnover"] == "床位周转率"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
