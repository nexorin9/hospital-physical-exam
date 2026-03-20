"""
症候群识别引擎单元测试
"""

import pytest
import pandas as pd
import numpy as np
from src.syndrome import (
    syndrome_patterns,
    detect_syndrome,
    detect_all_syndromes,
    SyndromeMatch,
    SyndromeReport,
    get_syndrome_descriptions,
    _check_condition,
    _check_consecutive_condition
)


def create_test_data():
    """创建测试用 DataFrame"""
    dates = pd.date_range("2026-02-01", periods=14, freq="D").strftime("%Y-%m-%d").tolist()

    # 创建包含已知模式的数据：
    # - 2月6日-8日：周末（门诊低、急诊高）
    # - 2月7日：投诉激增
    # - 2月13日-15日：感染率连续上升（感染聚集期）
    # - 2月14日：周四拥堵

    data = []
    for i, date in enumerate(dates):
        day_of_week = pd.to_datetime(date).dayofweek

        if day_of_week >= 5:  # 周末
            outpatient = 3000
            emergency = 400
            complaint = 1.0
        else:
            outpatient = 5000
            emergency = 320
            complaint = 0.5

        # 2月7日投诉激增
        if date == "2026-02-07":
            complaint = 2.0

        # 2月13日-15日感染率连续上升
        if date == "2026-02-13":
            infection = 0.15
        elif date == "2026-02-14":
            infection = 0.18
        elif date == "2026-02-15":
            infection = 0.22
        else:
            infection = 0.10

        data.append({
            "date": date,
            "outpatient_volume": outpatient,
            "bed_turnover": 8.5,
            "infection_rate": infection,
            "complaint_rate": complaint,
            "avg_length_of_stay": 5.2,
            "emergency_visits": emergency,
            "surgery_count": 45,
            "revenue_10000": 1300
        })

    return pd.DataFrame(data)


class TestSyndromePatterns:
    """测试症候群模式定义"""

    def test_patterns_exist(self):
        """验证所有预期的症候群模式都存在"""
        expected_patterns = [
            "infection_cluster",
            "bed_turnover_decline",
            "complaint_surge",
            "weekend_syndrome",
            "thursday_congestion",
            "revenue_decline",
            "emergency_surge",
            "surgery_slump",
            "length_of_stay_extended",
            "multi_indicator_anomaly"
        ]

        for pattern_id in expected_patterns:
            assert pattern_id in syndrome_patterns, f"Missing pattern: {pattern_id}"

    def test_pattern_has_required_fields(self):
        """验证每个模式都包含必需字段"""
        required_fields = ["name", "description", "conditions", "severity", "min_consecutive_days"]

        for pattern_id, pattern in syndrome_patterns.items():
            for field in required_fields:
                assert field in pattern, f"Pattern {pattern_id} missing field: {field}"

    def test_severity_range(self):
        """验证严重程度在有效范围内"""
        for pattern_id, pattern in syndrome_patterns.items():
            assert 1 <= pattern["severity"] <= 3, f"Pattern {pattern_id} has invalid severity"


class TestCheckCondition:
    """测试条件检查函数"""

    def test_above_condition(self):
        """测试 above 条件"""
        df = pd.DataFrame({"value": [1, 2, 3, 4, 5], "date": ["2026-02-01"] * 5})

        assert _check_condition(df, "value", "above", 3, 3) == True
        assert _check_condition(df, "value", "above", 3, 2) == False

    def test_below_condition(self):
        """测试 below 条件"""
        df = pd.DataFrame({"value": [1, 2, 3, 4, 5], "date": ["2026-02-01"] * 5})

        assert _check_condition(df, "value", "below", 2, 0) == True
        assert _check_condition(df, "value", "below", 2, 3) == False

    def test_day_of_week_condition(self):
        """测试星期几条件"""
        df = pd.DataFrame({
            "date": ["2026-02-02", "2026-02-03", "2026-02-04", "2026-02-05", "2026-02-06"]  # 周一到周五
        })

        # 2026-02-02 是周一 (dayofweek=0)
        assert _check_condition(df, "date", "day_of_week", 0, 0) == True
        assert _check_condition(df, "date", "day_of_week", 1, 0) == False


class TestConsecutiveCondition:
    """测试连续条件检测"""

    def test_increasing_consecutive(self):
        """测试连续上升检测"""
        df = pd.DataFrame({
            "value": [1, 2, 3, 4, 5],
            "date": ["2026-02-01"] * 5
        })

        matched, indices = _check_consecutive_condition(df, "value", "increasing_consecutive", 3)
        assert matched == True
        assert 0 in indices  # 1->2->3

    def test_decreasing_consecutive(self):
        """测试连续下降检测"""
        df = pd.DataFrame({
            "value": [5, 4, 3, 2, 1],
            "date": ["2026-02-01"] * 5
        })

        matched, indices = _check_consecutive_condition(df, "value", "decreasing_consecutive", 3)
        assert matched == True
        assert 0 in indices  # 5->4->3

    def test_no_consecutive_match(self):
        """测试无连续匹配"""
        # [1, 2, 1, 0, 1] - 没有连续3个上升（1->2增加，但2->1下降）
        df = pd.DataFrame({
            "value": [1, 2, 1, 0, 1],
            "date": ["2026-02-01"] * 5
        })

        matched, indices = _check_consecutive_condition(df, "value", "increasing_consecutive", 3)
        assert matched == False
        assert len(indices) == 0


class TestDetectSyndrome:
    """测试特定症候群检测"""

    def test_complaint_surge(self):
        """测试投诉激增检测"""
        df = create_test_data()

        result = detect_syndrome(df, "complaint_surge")

        assert result is not None
        assert result.syndrome_id == "complaint_surge"
        assert "2026-02-07" in result.trigger_dates

    def test_infection_cluster(self):
        """测试感染聚集期检测"""
        df = create_test_data()

        result = detect_syndrome(df, "infection_cluster")

        assert result is not None
        assert result.syndrome_id == "infection_cluster"
        assert result.severity == 3

    def test_no_match_returns_none(self):
        """测试无匹配时返回None"""
        # 创建所有指标都正常的数据
        df = pd.DataFrame({
            "date": ["2026-02-01", "2026-02-02", "2026-02-03"],
            "outpatient_volume": [5000, 5100, 5200],
            "bed_turnover": [8.5, 8.6, 8.7],
            "infection_rate": [0.10, 0.11, 0.12],
            "complaint_rate": [0.5, 0.6, 0.7],
            "avg_length_of_stay": [5.2, 5.1, 5.0],
            "emergency_visits": [320, 330, 340],
            "surgery_count": [45, 46, 47],
            "revenue_10000": [1300, 1320, 1340]
        })

        result = detect_syndrome(df, "complaint_surge")
        assert result is None

    def test_invalid_syndrome_id_raises_error(self):
        """测试无效症候群ID抛出异常"""
        df = create_test_data()

        with pytest.raises(ValueError, match="未知的症候群ID"):
            detect_syndrome(df, "invalid_pattern_id")


class TestDetectAllSyndromes:
    """测试全症候群扫描"""

    def test_detect_all_returns_report(self):
        """测试返回 SyndromeReport"""
        df = create_test_data()

        report = detect_all_syndromes(df)

        assert isinstance(report, SyndromeReport)
        assert report.total_records == len(df)
        assert len(report.date_range) == 2

    def test_detected_syndromes_sorted_by_severity(self):
        """测试检测结果按严重程度排序"""
        df = create_test_data()

        report = detect_all_syndromes(df)

        if len(report.detected_syndromes) >= 2:
            # 验证按严重程度降序排列
            for i in range(len(report.detected_syndromes) - 1):
                assert report.detected_syndromes[i].severity >= \
                       report.detected_syndromes[i + 1].severity

    def test_summary_contains_status(self):
        """测试报告摘要包含状态"""
        df = create_test_data()

        report = detect_all_syndromes(df)
        summary = report.get_summary()

        assert "status" in summary
        assert summary["status"] in ["正常", "亚健康", "需关注", "危险"]


class TestSyndromeReport:
    """测试症候群报告类"""

    def test_add_syndrome(self):
        """测试添加症候群"""
        report = SyndromeReport()

        syndrome = SyndromeMatch(
            syndrome_id="test_syndrome",
            name="测试症候群",
            description="测试描述",
            severity=2
        )

        report.add_syndrome(syndrome)

        assert len(report.detected_syndromes) == 1
        assert report.detected_syndromes[0].syndrome_id == "test_syndrome"

    def test_summary_with_no_syndromes(self):
        """测试无症候群时的摘要"""
        report = SyndromeReport()
        summary = report.get_summary()

        assert summary["status"] == "正常"
        assert summary["total_syndromes"] == 0

    def test_to_dict(self):
        """测试转换为字典"""
        report = SyndromeReport(
            date_range=("2026-02-01", "2026-02-14"),
            total_records=14
        )

        syndrome = SyndromeMatch(
            syndrome_id="test",
            name="测试",
            description="描述",
            severity=2
        )
        report.add_syndrome(syndrome)

        result = report.to_dict()

        assert "date_range" in result
        assert "total_records" in result
        assert "syndromes" in result


class TestGetSyndromeDescriptions:
    """测试获取症候群描述"""

    def test_returns_dict(self):
        """测试返回字典"""
        descriptions = get_syndrome_descriptions()

        assert isinstance(descriptions, dict)
        assert len(descriptions) > 0

    def test_all_patterns_have_description(self):
        """测试所有模式都有描述"""
        descriptions = get_syndrome_descriptions()

        for pattern_id in syndrome_patterns.keys():
            assert pattern_id in descriptions
            assert len(descriptions[pattern_id]) > 0
