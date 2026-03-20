"""
数据接入层：支持从 JSON/CSV 读取医院运营指标数据，并进行初步标准化
"""

import json
import csv
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Union


def load_json(path: Union[str, Path]) -> pd.DataFrame:
    """
    读取 JSON 格式的指标数据。

    Args:
        path: JSON 文件路径，支持字符串或 Path 对象

    Returns:
        pd.DataFrame: 包含所有记录的 DataFrame
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, dict):
        # 支持 {"records": [...]} 或类似嵌套结构
        for key in ["records", "data", "indicators"]:
            if key in data and isinstance(data[key], list):
                df = pd.DataFrame(data[key])
                break
        else:
            df = pd.DataFrame([data])
    else:
        raise ValueError("不支持的 JSON 格式")

    return df


def load_csv(path: Union[str, Path]) -> pd.DataFrame:
    """
    读取 CSV 格式的指标数据。

    Args:
        path: CSV 文件路径，支持字符串或 Path 对象

    Returns:
        pd.DataFrame: 包含所有记录的 DataFrame
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    df = pd.read_csv(path, encoding="utf-8")
    return df


def _standardize_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一日期列名称和格式。

    尝试识别日期列（date、timestamp、date_time 等），
    并转换为标准的 YYYY-MM-DD 格式。
    """
    df = df.copy()

    # 识别日期列
    date_candidates = ["date", "timestamp", "date_time", "datetime", "时间", "日期"]
    date_col = None
    for col in df.columns:
        if col.lower() in [c.lower() for c in date_candidates]:
            date_col = col
            break

    if date_col is None:
        # 尝试通过数据类型推断
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_col = col
                break

    if date_col is not None:
        # 重命名为标准名称
        if date_col != "date":
            df.rename(columns={date_col: "date"}, inplace=True)

        # 转换为标准格式
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    return df


def _fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    填充缺失值。

    - 数值列：用中位数填充
    - 分类列：用众数填充
    - 日期列：不填充
    """
    df = df.copy()

    for col in df.columns:
        if col == "date":
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            # 数值列用中位数填充
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
        else:
            # 非数值列用众数填充
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])

    return df


def _handle_outliers(df: pd.DataFrame, z_score_threshold: float = 3.0) -> pd.DataFrame:
    """
    处理异常值（基于 Z-score 方法）。

    超过 z_score_threshold 个标准差的数值被裁剪到阈值边界。

    Args:
        df: 输入 DataFrame
        z_score_threshold: Z-score 阈值，默认为 3.0
    """
    df = df.copy()

    for col in df.columns:
        if col == "date":
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            mean = df[col].mean()
            std = df[col].std()
            if std > 0:
                lower = mean - z_score_threshold * std
                upper = mean + z_score_threshold * std
                df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一时间戳格式，填充缺失值，处理异常值。

    完整标准化流程：
    1. 统一日期列名称和格式
    2. 按日期排序
    3. 填充缺失值
    4. 处理异常值

    Args:
        df: 原始 DataFrame

    Returns:
        pd.DataFrame: 标准化后的 DataFrame
    """
    df = _standardize_date_column(df)
    df = _fill_missing_values(df)
    df = _handle_outliers(df)

    # 按日期排序
    if "date" in df.columns:
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

    return df


def get_indicator_names(df: pd.DataFrame) -> List[str]:
    """
    返回所有指标名称列表（排除日期列）。

    Args:
        df: DataFrame

    Returns:
        List[str]: 指标名称列表
    """
    return [col for col in df.columns if col != "date"]


def align_by_date(dfs: List[pd.DataFrame], date_col: str = "date") -> pd.DataFrame:
    """
    将多个 DataFrame 按日期列对齐，合并为单个 DataFrame。

    如果某个日期在某 DataFrame 中缺失，用 NaN 填充。

    Args:
        dfs: DataFrame 列表
        date_col: 日期列名称

    Returns:
        pd.DataFrame: 对齐并合并后的 DataFrame
    """
    if not dfs:
        return pd.DataFrame()

    # 收集所有日期
    all_dates = set()
    for df in dfs:
        if date_col in df.columns:
            all_dates.update(df[date_col].tolist())

    all_dates = sorted(all_dates)

    # 创建基准 DataFrame
    result = pd.DataFrame({date_col: all_dates})

    # 合并每个 DataFrame
    for i, df in enumerate(dfs):
        df_copy = df.copy()
        if date_col not in df_copy.columns:
            continue

        # 为避免列名冲突，给非日期列添加前缀
        cols_to_merge = {date_col: date_col}
        for col in df_copy.columns:
            if col != date_col:
                cols_to_merge[col] = f"{col}"

        df_copy = df_copy.rename(columns=cols_to_merge)
        result = result.merge(df_copy, on=date_col, how="left")

    return result


def load_and_normalize(path: Union[str, Path]) -> pd.DataFrame:
    """
    便捷函数：根据文件扩展名自动选择加载方式并标准化。

    Args:
        path: 文件路径

    Returns:
        pd.DataFrame: 加载并标准化后的 DataFrame
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".json":
        df = load_json(path)
    elif suffix == ".csv":
        df = load_csv(path)
    else:
        raise ValueError(f"不支持的文件格式: {suffix}，仅支持 .json 和 .csv")

    return normalize(df)
