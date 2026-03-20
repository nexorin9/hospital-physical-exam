"""
多变量异常检测引擎
使用 Isolation Forest 和 One-Class SVM 识别多指标联动异常
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Optional


class IsolationForestDetector:
    """使用 sklearn IsolationForest 进行异常检测"""

    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        """
        初始化 Isolation Forest 检测器。

        Args:
            contamination: 异常比例估计，默认为 0.1（10%）
            random_state: 随机种子，用于复现结果
        """
        self.contamination = contamination
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()

    def fit(self, df: pd.DataFrame) -> "IsolationForestDetector":
        """
        训练模型。

        Args:
            df: 包含指标的 DataFrame（不含 date 列）
        """
        # 提取数值特征
        feature_cols = [col for col in df.columns if col != "date"]
        X = df[feature_cols].values

        # 标准化
        X_scaled = self.scaler.fit_transform(X)

        # 训练 Isolation Forest
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100
        )
        self.model.fit(X_scaled)

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        预测异常标签。

        Args:
            df: 包含指标的 DataFrame（不含 date 列）

        Returns:
            np.ndarray: 异常标签，-1 表示异常，1 表示正常
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用 fit() 方法")

        feature_cols = [col for col in df.columns if col != "date"]
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)

        return self.model.predict(X_scaled)

    def decision_function(self, df: pd.DataFrame) -> np.ndarray:
        """
        返回异常分数（原始分数，越小越异常）。

        Args:
            df: 包含指标的 DataFrame（不含 date 列）

        Returns:
            np.ndarray: 异常分数数组
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用 fit() 方法")

        feature_cols = [col for col in df.columns if col != "date"]
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)

        return self.model.decision_function(X_scaled)


class OneClassSVMDetector:
    """使用 sklearn OneClassSVM 进行异常检测"""

    def __init__(self, nu: float = 0.1, kernel: str = "rbf", gamma: str = "scale"):
        """
        初始化 One-Class SVM 检测器。

        Args:
            nu: 上界异常比例，默认为 0.1（10%）
            kernel: 核函数类型，默认为 'rbf'
            gamma: 核系数，默认为 'scale'
        """
        self.nu = nu
        self.kernel = kernel
        self.gamma = gamma
        self.model = None
        self.scaler = StandardScaler()

    def fit(self, df: pd.DataFrame) -> "OneClassSVMDetector":
        """
        训练模型。

        Args:
            df: 包含指标的 DataFrame（不含 date 列）
        """
        # 提取数值特征
        feature_cols = [col for col in df.columns if col != "date"]
        X = df[feature_cols].values

        # 标准化
        X_scaled = self.scaler.fit_transform(X)

        # 训练 One-Class SVM
        self.model = OneClassSVM(
            nu=self.nu,
            kernel=self.kernel,
            gamma=self.gamma
        )
        self.model.fit(X_scaled)

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        预测异常标签。

        Args:
            df: 包含指标的 DataFrame（不含 date 列）

        Returns:
            np.ndarray: 异常标签，-1 表示异常，1 表示正常
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用 fit() 方法")

        feature_cols = [col for col in df.columns if col != "date"]
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)

        return self.model.predict(X_scaled)

    def decision_function(self, df: pd.DataFrame) -> np.ndarray:
        """
        返回异常分数（原始分数，越小越异常）。

        Args:
            df: 包含指标的 DataFrame（不含 date 列）

        Returns:
            np.ndarray: 异常分数数组
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用 fit() 方法")

        feature_cols = [col for col in df.columns if col != "date"]
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)

        return self.model.decision_function(X_scaled)


def compute_anomaly_score(
    df: pd.DataFrame,
    method: str = "isolation_forest",
    **kwargs
) -> np.ndarray:
    """
    计算每条记录的异常分数（0-1，越大越异常）。

    Args:
        df: 包含指标的 DataFrame
        method: 检测方法，可选 'isolation_forest' 或 'one_class_svm'
        **kwargs: 传递给检测器的额外参数

    Returns:
        np.ndarray: 归一化后的异常分数数组（0-1）
    """
    # 提取特征
    feature_cols = [col for col in df.columns if col != "date"]
    X = df[feature_cols].values

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if method == "isolation_forest":
        detector = IsolationForestDetector(**kwargs)
        detector.fit(df)
        raw_scores = detector.decision_function(df)
    elif method == "one_class_svm":
        detector = OneClassSVMDetector(**kwargs)
        detector.fit(df)
        raw_scores = detector.decision_function(df)
    else:
        raise ValueError(f"不支持的检测方法: {method}，请使用 'isolation_forest' 或 'one_class_svm'")

    # 将原始分数转换为 0-1 分数（越大越异常）
    scores = normalize_scores(raw_scores)

    return scores


def normalize_scores(raw_scores: np.ndarray) -> np.ndarray:
    """
    将异常分数归一化到 0-1（越大越异常）。

    使用 min-max 归一化，并将负值转换为正值。

    Args:
        raw_scores: 原始异常分数（可能是负数，越小越异常）

    Returns:
        np.ndarray: 归一化后的异常分数（0-1，越大越异常）
    """
    # 处理全为常数的情况
    min_val = raw_scores.min()
    max_val = raw_scores.max()

    if max_val == min_val:
        # 所有值相同，返回全 0（正常）
        return np.zeros_like(raw_scores)

    # 原始分数越小越异常，取反后归一化
    # decision_function 返回的是负值表示异常，正值表示正常
    inverted = -raw_scores

    normalized = (inverted - inverted.min()) / (inverted.max() - inverted.min())

    return normalized


def get_anomaly_threshold(
    scores: np.ndarray,
    percentile: float = 90
) -> float:
    """
    根据百分位数确定异常阈值。

    Args:
        scores: 异常分数数组
        percentile: 百分位数，默认为 90（90% 分位数以上视为异常）

    Returns:
        float: 异常阈值
    """
    return np.percentile(scores, percentile)


def get_top_anomalies(
    df: pd.DataFrame,
    scores: np.ndarray,
    n: int = 5
) -> List[Tuple[int, float, dict]]:
    """
    返回最异常的 N 条记录。

    Args:
        df: 原始 DataFrame
        scores: 异常分数数组
        n: 返回的记录数量，默认为 5

    Returns:
        List[Tuple]: [(index, score, row_data), ...]，按分数降序排列
    """
    # 创建带分数的副本
    result_df = df.copy()
    result_df["_anomaly_score"] = scores

    # 按分数降序排列，取前 n 条
    sorted_df = result_df.nlargest(n, "_anomaly_score")

    anomalies = []
    for idx, row in sorted_df.iterrows():
        row_data = {col: row[col] for col in df.columns if col != "_anomaly_score"}
        anomalies.append((idx, row["_anomaly_score"], row_data))

    return anomalies


def detect_anomalies(
    df: pd.DataFrame,
    method: str = "isolation_forest",
    threshold_percentile: float = 90,
    **kwargs
) -> Tuple[np.ndarray, float, List[Tuple[int, float, dict]]]:
    """
    完整的异常检测流程。

    Args:
        df: 包含指标的 DataFrame
        method: 检测方法
        threshold_percentile: 异常阈值百分位数
        **kwargs: 传递给检测器的额外参数

    Returns:
        Tuple: (scores, threshold, top_anomalies)
    """
    # 计算异常分数
    scores = compute_anomaly_score(df, method, **kwargs)

    # 计算阈值
    threshold = get_anomaly_threshold(scores, threshold_percentile)

    # 获取 top 异常
    top_anomalies = get_top_anomalies(df, scores, n=min(10, len(df)))

    return scores, threshold, top_anomalies
