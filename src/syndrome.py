"""
症候群识别引擎
定义和识别医院运营中的常见「症候群」模式
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field


# 症候群模式字典
# 每个症候群包含：
#   - name: 名称
#   - description: 描述
#   - conditions: 触发条件列表，每个条件是 (指标名, 方向, 阈值或变化量)
#   - severity: 严重程度 (1-3, 1=轻微, 3=严重)
#   - min_consecutive_days: 连续触发天数要求（用于时间相关性检测）

syndrome_patterns: Dict[str, Dict[str, Any]] = {
    # 感染聚集期：连续3天感染率上升
    "infection_cluster": {
        "name": "感染聚集期",
        "description": "连续多天感染率持续上升，可能提示院内感染聚集",
        "conditions": [
            ("infection_rate", "increasing_consecutive", 3)  # 连续3天上升
        ],
        "severity": 3,
        "min_consecutive_days": 3
    },

    # 床位周转下降期：连续3天床位周转率下降
    "bed_turnover_decline": {
        "name": "床位周转下降期",
        "description": "床位周转率持续下降，可能提示住院流程不畅或病床闲置",
        "conditions": [
            ("bed_turnover", "decreasing_consecutive", 3)  # 连续3天下降
        ],
        "severity": 2,
        "min_consecutive_days": 3
    },

    # 投诉激增期：单日投诉率异常升高
    "complaint_surge": {
        "name": "投诉激增期",
        "description": "投诉率突然升高，可能提示服务质量下滑或突发事件",
        "conditions": [
            ("complaint_rate", "above", 1.5)  # 投诉率超过1.5
        ],
        "severity": 2,
        "min_consecutive_days": 1
    },

    # 周末综合症：周末门诊量、急诊量异常
    "weekend_syndrome": {
        "name": "周末综合症",
        "description": "周末运营数据异常（门诊量下降、急诊量相对上升）",
        "conditions": [
            ("outpatient_volume", "below_pct", 0.7),  # 门诊量低于平时70%
            ("emergency_visits", "above_pct", 1.2)     # 急诊量高于平时120%
        ],
        "severity": 1,
        "min_consecutive_days": 1
    },

    # 周四拥堵综合征：周四门诊量异常增高
    "thursday_congestion": {
        "name": "周四拥堵综合征",
        "description": "周四门诊量异常增高，可能提示周末积压或周期性高峰",
        "conditions": [
            ("outpatient_volume", "day_of_week", 3),  # 周四 (0=周一)
            ("outpatient_volume", "above_pct", 1.15)  # 高于平时15%
        ],
        "severity": 1,
        "min_consecutive_days": 1
    },

    # 收入下滑期：连续3天收入下降
    "revenue_decline": {
        "name": "收入下滑期",
        "description": "连续多天收入下降，可能提示运营效率问题",
        "conditions": [
            ("revenue_10000", "decreasing_consecutive", 3)
        ],
        "severity": 2,
        "min_consecutive_days": 3
    },

    # 急诊高峰：急诊量异常增高
    "emergency_surge": {
        "name": "急诊高峰",
        "description": "急诊量异常增高，可能提示突发事件或季节性疾病流行",
        "conditions": [
            ("emergency_visits", "above_pct", 1.3)  # 急诊量高于平时130%
        ],
        "severity": 2,
        "min_consecutive_days": 1
    },

    # 手术低谷：手术数量异常减少
    "surgery_slump": {
        "name": "手术低谷",
        "description": "手术数量异常减少，可能提示手术室资源不足或效率下降",
        "conditions": [
            ("surgery_count", "below_pct", 0.6)  # 手术量低于平时60%
        ],
        "severity": 2,
        "min_consecutive_days": 1
    },

    # 住院天数延长：平均住院天数上升
    "length_of_stay_extended": {
        "name": "住院天数延长",
        "description": "平均住院天数持续上升，可能提示诊疗效率下降或DRG分组问题",
        "conditions": [
            ("avg_length_of_stay", "increasing_consecutive", 3)
        ],
        "severity": 2,
        "min_consecutive_days": 3
    },

    # 多指标联动异常：多个指标同时异常
    "multi_indicator_anomaly": {
        "name": "多指标联动异常",
        "description": "多个关键指标同时出现异常，提示系统性运营问题",
        "conditions": [
            ("outpatient_volume", "decreasing_consecutive", 2),
            ("bed_turnover", "decreasing_consecutive", 2),
            ("revenue_10000", "decreasing_consecutive", 2)
        ],
        "severity": 3,
        "min_consecutive_days": 2
    }
}


@dataclass
class SyndromeMatch:
    """单个症候群匹配结果"""
    syndrome_id: str
    name: str
    description: str
    severity: int
    trigger_dates: List[str] = field(default_factory=list)
    involved_indicators: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "syndrome_id": self.syndrome_id,
            "name": self.name,
            "description": self.description,
            "severity": self.severity,
            "trigger_dates": self.trigger_dates,
            "involved_indicators": self.involved_indicators,
            "details": self.details
        }


@dataclass
class SyndromeReport:
    """症候群分析报告"""
    detected_syndromes: List[SyndromeMatch] = field(default_factory=list)
    date_range: Tuple[str, str] = ("", "")
    total_records: int = 0

    def add_syndrome(self, syndrome: SyndromeMatch):
        self.detected_syndromes.append(syndrome)

    def get_summary(self) -> Dict[str, Any]:
        """生成症候群摘要"""
        if not self.detected_syndromes:
            return {
                "status": "正常",
                "total_syndromes": 0,
                "high_severity_count": 0,
                "message": "未检测到明显症候群"
            }

        high_severity = [s for s in self.detected_syndromes if s.severity >= 3]
        medium_severity = [s for s in self.detected_syndromes if s.severity == 2]

        status = "危险" if high_severity else "需关注" if medium_severity else "亚健康"

        return {
            "status": status,
            "total_syndromes": len(self.detected_syndromes),
            "high_severity_count": len(high_severity),
            "medium_severity_count": len(medium_severity),
            "syndrome_names": [s.name for s in self.detected_syndromes],
            "message": f"检测到 {len(self.detected_syndromes)} 个症候群，"
                      f"其中 {len(high_severity)} 个高危、{len(medium_severity)} 个中危"
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date_range": self.date_range,
            "total_records": self.total_records,
            "summary": self.get_summary(),
            "syndromes": [s.to_dict() for s in self.detected_syndromes]
        }


def _get_day_of_week(date_str: str) -> int:
    """获取星期几 (0=周一, 6=周日)"""
    return pd.to_datetime(date_str).dayofweek


def _check_condition(
    df: pd.DataFrame,
    indicator: str,
    condition_type: str,
    threshold: Any,
    index: int
) -> bool:
    """
    检查单条记录是否满足特定条件。

    Args:
        df: DataFrame
        indicator: 指标名称
        condition_type: 条件类型
        threshold: 阈值
        index: 当前行索引

    Returns:
        bool: 是否满足条件
    """
    if indicator not in df.columns:
        return False

    current_value = df.iloc[index][indicator]

    if condition_type == "above":
        return current_value > threshold
    elif condition_type == "below":
        return current_value < threshold
    elif condition_type == "above_pct":
        # 相对于均值的百分比
        mean_val = df[indicator].mean()
        return current_value > mean_val * threshold
    elif condition_type == "below_pct":
        mean_val = df[indicator].mean()
        return current_value < mean_val * threshold
    elif condition_type == "day_of_week":
        # 指定星期几
        date_str = df.iloc[index]["date"]
        return _get_day_of_week(date_str) == threshold
    elif condition_type == "increasing":
        # 比前一天高
        if index == 0:
            return False
        prev_value = df.iloc[index - 1][indicator]
        return current_value > prev_value
    elif condition_type == "decreasing":
        # 比前一天低
        if index == 0:
            return False
        prev_value = df.iloc[index - 1][indicator]
        return current_value < prev_value

    return False


def _check_consecutive_condition(
    df: pd.DataFrame,
    indicator: str,
    direction: str,
    days: int
) -> Tuple[bool, List[int]]:
    """
    检查连续N天条件。

    Args:
        df: DataFrame
        indicator: 指标名称
        direction: 方向 ('increasing' 或 'decreasing')
        days: 连续天数

    Returns:
        Tuple[bool, List[int]]: (是否满足, 满足条件的起始索引列表)
    """
    if indicator not in df.columns or len(df) < days:
        return False, []

    matches = []
    for i in range(len(df) - days + 1):
        consecutive = True
        for j in range(days - 1):
            curr_val = df.iloc[i + j][indicator]
            next_val = df.iloc[i + j + 1][indicator]

            if direction == "increasing_consecutive":
                if not (next_val > curr_val):
                    consecutive = False
                    break
            elif direction == "decreasing_consecutive":
                if not (next_val < curr_val):
                    consecutive = False
                    break

        if consecutive:
            matches.append(i)

    return len(matches) > 0, matches


def detect_syndrome(
    df: pd.DataFrame,
    syndrome_id: str
) -> Optional[SyndromeMatch]:
    """
    检测数据中符合特定症候群模式的时间点。

    Args:
        df: DataFrame
        syndrome_id: 症候群ID

    Returns:
        Optional[SyndromeMatch]: 匹配结果，无匹配时返回None
    """
    if syndrome_id not in syndrome_patterns:
        raise ValueError(f"未知的症候群ID: {syndrome_id}")

    pattern = syndrome_patterns[syndrome_id]
    conditions = pattern["conditions"]

    all_trigger_dates = []
    all_involved_indicators = set()
    condition_details = {}

    for condition in conditions:
        indicator = condition[0]
        condition_type = condition[1]
        threshold = condition[2]

        if condition_type in ("increasing_consecutive", "decreasing_consecutive"):
            # 时间相关性检测
            is_matched, indices = _check_consecutive_condition(
                df, indicator, condition_type, threshold
            )
            if is_matched:
                for idx in indices:
                    start_date = df.iloc[idx]["date"]
                    end_date = df.iloc[idx + threshold - 1]["date"]
                    all_trigger_dates.append(f"{start_date}~{end_date}")
                all_involved_indicators.add(indicator)
                condition_details[indicator] = {
                    "condition": f"连续{threshold}天{'上升' if 'increasing' in condition_type else '下降'}",
                    "matched": True,
                    "indices": indices
                }
        elif condition_type == "day_of_week":
            # 指定星期几 + 额外条件
            day_matches = []
            for i in range(len(df)):
                if _check_condition(df, indicator, condition_type, threshold, i):
                    # 检查是否有额外的百分比条件
                    second_condition = None
                    for c in conditions:
                        if c[0] == indicator and c[1] in ("above_pct", "below_pct"):
                            second_condition = c
                            break
                    if second_condition:
                        if _check_condition(df, indicator, second_condition[1], second_condition[2], i):
                            day_matches.append(i)
                            all_trigger_dates.append(df.iloc[i]["date"])
                    else:
                        day_matches.append(i)
                        all_trigger_dates.append(df.iloc[i]["date"])
            if day_matches:
                all_involved_indicators.add(indicator)
                condition_details[indicator] = {
                    "condition": f"周{['一','二','三','四','五','六','日'][threshold]}异常",
                    "matched": True,
                    "indices": day_matches
                }
        else:
            # 单日条件检测
            for i in range(len(df)):
                if _check_condition(df, indicator, condition_type, threshold, i):
                    all_trigger_dates.append(df.iloc[i]["date"])
                    all_involved_indicators.add(indicator)

            if any(_check_condition(df, indicator, condition_type, threshold, i) for i in range(len(df))):
                condition_details[indicator] = {
                    "condition": f"{condition_type}: {threshold}",
                    "matched": True
                }

    # 去重
    all_trigger_dates = list(dict.fromkeys(all_trigger_dates))

    if all_trigger_dates:
        return SyndromeMatch(
            syndrome_id=syndrome_id,
            name=pattern["name"],
            description=pattern["description"],
            severity=pattern["severity"],
            trigger_dates=all_trigger_dates,
            involved_indicators=list(all_involved_indicators),
            details=condition_details
        )

    return None


def detect_all_syndromes(df: pd.DataFrame) -> SyndromeReport:
    """
    扫描所有症候群模式，返回匹配结果。

    Args:
        df: DataFrame

    Returns:
        SyndromeReport: 症候群分析报告
    """
    if "date" not in df.columns:
        raise ValueError("DataFrame 必须包含 'date' 列")

    report = SyndromeReport(
        date_range=(df["date"].min(), df["date"].max()),
        total_records=len(df)
    )

    for syndrome_id in syndrome_patterns.keys():
        result = detect_syndrome(df, syndrome_id)
        if result:
            report.add_syndrome(result)

    # 按严重程度排序
    report.detected_syndromes.sort(key=lambda s: -s.severity)

    return report


def get_syndrome_descriptions() -> Dict[str, str]:
    """返回所有症候群的描述信息"""
    return {
        syndrome_id: pattern["description"]
        for syndrome_id, pattern in syndrome_patterns.items()
    }
