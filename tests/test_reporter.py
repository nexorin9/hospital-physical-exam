"""
单元测试：LLM 体检报告生成器
"""

import pytest
import sys
from pathlib import Path

# 添加 src 目录到 path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from reporter import (
    generate_risk_level,
    generate_summary,
    generate_recommendations,
    build_prompt,
    _generate_fallback_report,
    build_indicators_summary,
    RiskLevel,
    INDICATOR_NAMES_CN,
)


class TestRiskLevel:
    """测试风险等级生成"""

    def test_healthy(self):
        r = generate_risk_level(0.1)
        assert r.level == "健康"
        assert r.score == 0.1
        assert r.color == "#28a745"

    def test_subhealthy(self):
        r = generate_risk_level(0.4)
        assert r.level == "亚健康"
        assert r.score == 0.4
        assert r.color == "#ffc107"

    def test_concerning(self):
        r = generate_risk_level(0.6)
        assert r.level == "需关注"
        assert r.score == 0.6
        assert r.color == "#fd7e14"

    def test_dangerous(self):
        r = generate_risk_level(0.9)
        assert r.level == "危险"
        assert r.score == 0.9
        assert r.color == "#dc3545"

    def test_boundary_healthy_subhealthy(self):
        r = generate_risk_level(0.3)
        assert r.level == "亚健康"
        r2 = generate_risk_level(0.29)
        assert r2.level == "健康"


class TestGenerateSummary:
    """测试异常摘要生成"""

    def test_empty_anomalies(self):
        result = generate_summary([], [])
        assert "未检测到明显异常" in result

    def test_with_anomalies(self):
        anomalies = [
            (0, 0.85, {"date": "2026-02-07", "outpatient_volume": 2900, "bed_turnover": 6.8}),
            (1, 0.72, {"date": "2026-02-14", "outpatient_volume": 2700, "bed_turnover": 6.5}),
        ]
        indicators = ["outpatient_volume", "bed_turnover"]
        result = generate_summary(indicators, anomalies)
        assert "2026-02-07" in result
        assert "2026-02-14" in result
        assert "2 个重点关注时间点" in result


class TestGenerateRecommendations:
    """测试整改建议生成"""

    def test_infection_cluster(self):
        syndromes = [{
            "syndrome_id": "infection_cluster",
            "name": "感染聚集期",
            "description": "连续多天感染率持续上升",
            "severity": 3,
            "involved_indicators": ["infection_rate"],
            "trigger_dates": ["2026-02-13~2026-02-15"]
        }]
        recs = generate_recommendations(syndromes)
        assert len(recs) > 0
        assert "感染聚集期" in recs[0]
        assert "⚠️" in recs[0]  # 高危应有标记

    def test_complaint_surge(self):
        syndromes = [{
            "syndrome_id": "complaint_surge",
            "name": "投诉激增",
            "description": "投诉率突然升高",
            "severity": 2,
            "involved_indicators": ["complaint_rate"],
            "trigger_dates": ["2026-02-14"]
        }]
        recs = generate_recommendations(syndromes)
        assert len(recs) > 0
        assert "投诉激增" in recs[0]

    def test_empty_syndromes(self):
        recs = generate_recommendations([])
        assert len(recs) > 0
        assert "继续保持" in recs[0]


class TestBuildPrompt:
    """测试 prompt 构建"""

    def test_build_prompt_basic(self):
        anomalies = [
            (0, 0.85, {"date": "2026-02-07", "outpatient_volume": 2900})
        ]
        syndromes = [{
            "syndrome_id": "weekend_syndrome",
            "name": "周末综合症",
            "description": "周末运营数据异常",
            "severity": 1,
            "involved_indicators": ["outpatient_volume", "emergency_visits"],
            "trigger_dates": ["2026-02-07"]
        }]
        risk = generate_risk_level(0.85)
        prompt = build_prompt(
            anomalies,
            syndromes,
            ("2026-02-01", "2026-02-28"),
            risk,
            "- 门诊量：均值=4800，标准差=200"
        )
        assert "2026-02-01 至 2026-02-28" in prompt
        assert "危险" in prompt
        assert "周末综合症" in prompt
        assert "异常分数" in prompt


class TestFallbackReport:
    """测试降级报告生成"""

    def test_fallback_report_generation(self):
        anomalies = [
            (0, 0.85, {"date": "2026-02-07", "outpatient_volume": 2900, "bed_turnover": 6.8})
        ]
        syndromes = [{
            "syndrome_id": "weekend_syndrome",
            "name": "周末综合症",
            "description": "周末运营数据异常",
            "severity": 1,
            "involved_indicators": ["outpatient_volume"],
            "trigger_dates": ["2026-02-07"]
        }]
        risk = generate_risk_level(0.5)
        report = _generate_fallback_report(
            anomalies,
            syndromes,
            ("2026-02-01", "2026-02-28"),
            risk,
            "- 门诊量：均值=4800"
        )
        assert "医院体检报告" in report
        assert "2026-02-01 至 2026-02-28" in report
        assert "周末综合症" in report
        assert "整改建议" in report


class TestIndicatorNames:
    """测试指标名称映射"""

    def test_indicator_mapping(self):
        assert INDICATOR_NAMES_CN["outpatient_volume"] == "门诊量"
        assert INDICATOR_NAMES_CN["bed_turnover"] == "床位周转率"
        assert INDICATOR_NAMES_CN["infection_rate"] == "感染率"
        assert INDICATOR_NAMES_CN["complaint_rate"] == "投诉率"
        assert INDICATOR_NAMES_CN["avg_length_of_stay"] == "平均住院天数"
        assert INDICATOR_NAMES_CN["emergency_visits"] == "急诊量"
        assert INDICATOR_NAMES_CN["surgery_count"] == "手术量"
        assert INDICATOR_NAMES_CN["revenue_10000"] == "收入（万元）"


class TestBuildIndicatorsSummary:
    """测试指标摘要构建"""

    def test_summary_creation(self):
        import pandas as pd
        df = pd.DataFrame({
            "date": ["2026-02-01", "2026-02-02"],
            "outpatient_volume": [4800, 5100],
            "bed_turnover": [8.5, 8.7]
        })
        summary = build_indicators_summary(df)
        assert "门诊量" in summary
        assert "床位周转率" in summary
        assert "均值" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
