"""
detector.py 单元测试
"""

import pytest
import numpy as np
import pandas as pd
from src.detector import (
    IsolationForestDetector,
    OneClassSVMDetector,
    compute_anomaly_score,
    get_anomaly_threshold,
    get_top_anomalies,
    normalize_scores,
    detect_anomalies
)


@pytest.fixture
def sample_df():
    """创建模拟医院运营数据 DataFrame"""
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=30).strftime("%Y-%m-%d").tolist()

    # 正常数据
    normal_data = {
        "date": dates,
        "outpatient_volume": np.random.normal(5000, 200, 30),
        "bed_turnover": np.random.normal(8.5, 0.3, 30),
        "infection_rate": np.random.normal(0.1, 0.02, 30),
        "complaint_rate": np.random.normal(0.6, 0.1, 30),
        "avg_length_of_stay": np.random.normal(5.1, 0.2, 30),
        "emergency_visits": np.random.normal(330, 20, 30),
        "surgery_count": np.random.normal(45, 5, 30),
        "revenue_10000": np.random.normal(1300, 100, 30),
    }

    df = pd.DataFrame(normal_data)
    return df


@pytest.fixture
def df_with_anomalies():
    """创建包含明显异常的数据 DataFrame"""
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=30).strftime("%Y-%m-%d").tolist()

    data = {
        "date": dates,
        "outpatient_volume": [5000] * 30,
        "bed_turnover": [8.5] * 30,
        "infection_rate": [0.1] * 30,
        "complaint_rate": [0.6] * 30,
        "avg_length_of_stay": [5.1] * 30,
        "emergency_visits": [330] * 30,
        "surgery_count": [45] * 30,
        "revenue_10000": [1300] * 30,
    }

    df = pd.DataFrame(data)

    # 注入异常值（第 10-12 天）
    anomaly_indices = [9, 10, 11]
    for idx in anomaly_indices:
        df.at[idx, "outpatient_volume"] = 2000  # 急剧下降
        df.at[idx, "bed_turnover"] = 5.0  # 急剧下降
        df.at[idx, "infection_rate"] = 0.5  # 急剧上升
        df.at[idx, "complaint_rate"] = 3.0  # 急剧上升
        df.at[idx, "avg_length_of_stay"] = 10.0  # 急剧上升

    return df


class TestIsolationForestDetector:
    """测试 IsolationForestDetector 类"""

    def test_fit_predict(self, sample_df):
        """测试训练和预测"""
        detector = IsolationForestDetector(contamination=0.1)
        detector.fit(sample_df)

        predictions = detector.predict(sample_df)

        assert len(predictions) == len(sample_df)
        assert set(predictions).issubset({-1, 1})

    def test_decision_function(self, sample_df):
        """测试决策函数返回异常分数"""
        detector = IsolationForestDetector(contamination=0.1)
        detector.fit(sample_df)

        scores = detector.decision_function(sample_df)

        assert len(scores) == len(sample_df)
        assert isinstance(scores, np.ndarray)

    def test_not_fitted_error(self, sample_df):
        """测试未训练时调用 predict 抛出异常"""
        detector = IsolationForestDetector()

        with pytest.raises(ValueError, match="模型未训练"):
            detector.predict(sample_df)


class TestOneClassSVMDetector:
    """测试 OneClassSVMDetector 类"""

    def test_fit_predict(self, sample_df):
        """测试训练和预测"""
        detector = OneClassSVMDetector(nu=0.1)
        detector.fit(sample_df)

        predictions = detector.predict(sample_df)

        assert len(predictions) == len(sample_df)
        assert set(predictions).issubset({-1, 1})

    def test_decision_function(self, sample_df):
        """测试决策函数返回异常分数"""
        detector = OneClassSVMDetector(nu=0.1)
        detector.fit(sample_df)

        scores = detector.decision_function(sample_df)

        assert len(scores) == len(sample_df)
        assert isinstance(scores, np.ndarray)

    def test_not_fitted_error(self, sample_df):
        """测试未训练时调用 predict 抛出异常"""
        detector = OneClassSVMDetector()

        with pytest.raises(ValueError, match="模型未训练"):
            detector.predict(sample_df)


class TestNormalizeScores:
    """测试 normalize_scores 函数"""

    def test_normalize_scores_basic(self):
        """测试基本的归一化功能"""
        raw_scores = np.array([-1.0, 0.0, 1.0, 2.0])
        normalized = normalize_scores(raw_scores)

        assert normalized.min() == 0.0
        assert normalized.max() == 1.0
        assert len(normalized) == len(raw_scores)

    def test_normalize_scores_constant(self):
        """测试全为常数的情况"""
        raw_scores = np.array([1.0, 1.0, 1.0])
        normalized = normalize_scores(raw_scores)

        assert np.all(normalized == 0.0)

    def test_normalize_scores_order(self):
        """测试归一化后越大的值表示越异常"""
        raw_scores = np.array([-5.0, -1.0, 0.0, 1.0])  # 越小越异常
        normalized = normalize_scores(raw_scores)

        # 原始最小的（-5.0）应该变成最大值（1.0）
        # inverted = [5.0, 1.0, 0.0, -1.0], normalized = [1.0, 0.167, 0.0, 0.0]
        assert normalized[0] > normalized[1]
        assert normalized[1] > normalized[2]


class TestGetAnomalyThreshold:
    """测试 get_anomaly_threshold 函数"""

    def test_threshold_percentile_90(self):
        """测试 90% 分位数阈值"""
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        threshold = get_anomaly_threshold(scores, percentile=90)

        assert 0.89 < threshold < 0.92  # 约等于 0.9

    def test_threshold_percentile_95(self):
        """测试 95% 分位数阈值"""
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        threshold = get_anomaly_threshold(scores, percentile=95)

        assert 0.94 < threshold < 0.96  # 约等于 0.95


class TestGetTopAnomalies:
    """测试 get_top_anomalies 函数"""

    def test_get_top_anomalies(self, sample_df):
        """测试获取 top 异常"""
        # 使用确定性的分数：大部分为0，只有特定位置为非零
        scores = np.zeros(len(sample_df))
        scores[5] = 0.5
        scores[10] = 0.9  # 最高分
        scores[15] = 0.7

        top_anomalies = get_top_anomalies(sample_df, scores, n=3)

        assert len(top_anomalies) == 3
        # 验证按分数降序排列
        assert top_anomalies[0][0] == 10  # 最高分 (0.9)
        assert top_anomalies[1][0] == 15  # 次高分 (0.7)
        assert top_anomalies[2][0] == 5  # 第三高分 (0.5)

    def test_get_top_anomalies_more_than_available(self, sample_df):
        """测试请求数量超过可用数量的情况"""
        scores = np.random.rand(len(sample_df))
        top_anomalies = get_top_anomalies(sample_df, scores, n=50)

        assert len(top_anomalies) == len(sample_df)


class TestComputeAnomalyScore:
    """测试 compute_anomaly_score 函数"""

    def test_isolation_forest_method(self, sample_df):
        """测试使用 Isolation Forest 方法"""
        scores = compute_anomaly_score(sample_df, method="isolation_forest")

        assert len(scores) == len(sample_df)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    def test_one_class_svm_method(self, sample_df):
        """测试使用 One-Class SVM 方法"""
        scores = compute_anomaly_score(sample_df, method="one_class_svm")

        assert len(scores) == len(sample_df)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    def test_invalid_method(self, sample_df):
        """测试无效的检测方法"""
        with pytest.raises(ValueError, match="不支持的检测方法"):
            compute_anomaly_score(sample_df, method="invalid_method")


class TestDetectAnomalies:
    """测试 detect_anomalies 完整流程"""

    def test_detect_anomalies_returns_tuple(self, df_with_anomalies):
        """测试完整检测流程返回正确格式"""
        scores, threshold, top_anomalies = detect_anomalies(
            df_with_anomalies,
            method="isolation_forest",
            threshold_percentile=90
        )

        assert len(scores) == len(df_with_anomalies)
        assert isinstance(threshold, float)
        assert isinstance(top_anomalies, list)
        assert len(top_anomalies) > 0

    def test_anomalies_detected_at_injected_points(self, df_with_anomalies):
        """测试能够检测到注入的异常点"""
        scores, threshold, top_anomalies = detect_anomalies(
            df_with_anomalies,
            method="isolation_forest",
            threshold_percentile=90
        )

        # 获取检测到的异常索引
        detected_indices = [idx for idx, score, _ in top_anomalies]

        # 检查是否检测到了注入的异常点（9, 10, 11）
        assert any(idx in detected_indices for idx in [9, 10, 11])


class TestIntegration:
    """集成测试"""

    def test_full_pipeline_with_sample_data(self, df_with_anomalies):
        """测试完整的数据处理和异常检测流程"""
        # 1. 计算异常分数
        scores_if = compute_anomaly_score(df_with_anomalies, method="isolation_forest")
        scores_svm = compute_anomaly_score(df_with_anomalies, method="one_class_svm")

        # 2. 计算阈值
        threshold_if = get_anomaly_threshold(scores_if, percentile=90)
        threshold_svm = get_anomaly_threshold(scores_svm, percentile=90)

        # 3. 获取 top 异常
        top_if = get_top_anomalies(df_with_anomalies, scores_if, n=5)
        top_svm = get_top_anomalies(df_with_anomalies, scores_svm, n=5)

        # 验证结果
        assert len(scores_if) == len(df_with_anomalies)
        assert len(scores_svm) == len(df_with_anomalies)
        assert 0 <= threshold_if <= 1
        assert 0 <= threshold_svm <= 1
        assert len(top_if) == 5
        assert len(top_svm) == 5

        # 验证分数范围
        assert scores_if.min() >= 0 and scores_if.max() <= 1
        assert scores_svm.min() >= 0 and scores_svm.max() <= 1
