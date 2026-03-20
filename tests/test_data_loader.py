"""
data_loader 单元测试
"""

import json
import csv
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader import (
    load_json,
    load_csv,
    normalize,
    get_indicator_names,
    align_by_date,
    load_and_normalize,
)


class TestLoadJson:
    """测试 load_json 函数"""

    def test_load_json_list(self, tmp_path):
        """测试加载 JSON 列表格式"""
        data = [
            {"date": "2026-01-01", "outpatient_volume": 4800, "bed_turnover": 8.5},
            {"date": "2026-01-02", "outpatient_volume": 4900, "bed_turnover": 8.6},
        ]
        file_path = tmp_path / "test.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        df = load_json(file_path)
        assert len(df) == 2
        assert "date" in df.columns
        assert "outpatient_volume" in df.columns
        assert df["outpatient_volume"].iloc[0] == 4800

    def test_load_json_nested(self, tmp_path):
        """测试加载嵌套 JSON 格式"""
        data = {"records": [
            {"date": "2026-01-01", "outpatient_volume": 4800},
            {"date": "2026-01-02", "outpatient_volume": 4900},
        ]}
        file_path = tmp_path / "test_nested.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        df = load_json(file_path)
        assert len(df) == 2

    def test_load_json_file_not_found(self):
        """测试文件不存在时抛出异常"""
        try:
            load_json("nonexistent.json")
            assert False, "应该抛出 FileNotFoundError"
        except FileNotFoundError:
            pass


class TestLoadCsv:
    """测试 load_csv 函数"""

    def test_load_csv(self, tmp_path):
        """测试加载 CSV 格式"""
        file_path = tmp_path / "test.csv"
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "outpatient_volume", "bed_turnover"])
            writer.writerow(["2026-01-01", 4800, 8.5])
            writer.writerow(["2026-01-02", 4900, 8.6])

        df = load_csv(file_path)
        assert len(df) == 2
        assert "date" in df.columns
        assert df["outpatient_volume"].iloc[0] == 4800


class TestNormalize:
    """测试 normalize 函数"""

    def test_normalize_date_format(self):
        """测试日期格式统一"""
        df = pd.DataFrame({
            "timestamp": ["2026-01-01", "2026-01-02"],
            "outpatient_volume": [4800, 4900],
        })
        result = normalize(df)
        assert result["date"].iloc[0] == "2026-01-01"

    def test_normalize_missing_values(self):
        """测试缺失值填充"""
        df = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "outpatient_volume": [4800, None, 5000],
        })
        result = normalize(df)
        assert result["outpatient_volume"].isna().sum() == 0

    def test_normalize_outliers(self):
        """测试异常值处理"""
        # 20 个正常值（4850-5150）+ 1 个异常值 8000
        # 正常值 mean≈5000, std≈87, upper=5261, 8000 会被裁剪
        values = [8000.0] + [4850.0 + i * 30.0 for i in range(20)]
        dates = [f"2026-01-{i+1:02d}" for i in range(21)]
        df = pd.DataFrame({"date": dates, "outpatient_volume": values})
        result = normalize(df)
        # 异常值 8000 应该被裁剪到约 3 倍标准差范围内（upper ≈ 7217）
        assert result["outpatient_volume"].max() < 8000
        assert result["outpatient_volume"].max() > 7000  # 被裁剪但未到正常范围

    def test_normalize_sort_by_date(self):
        """测试按日期排序"""
        df = pd.DataFrame({
            "date": ["2026-01-03", "2026-01-01", "2026-01-02"],
            "outpatient_volume": [5000, 4800, 4900],
        })
        result = normalize(df)
        assert result["date"].iloc[0] == "2026-01-01"


class TestGetIndicatorNames:
    """测试 get_indicator_names 函数"""

    def test_get_indicator_names(self):
        """测试获取指标名称列表"""
        df = pd.DataFrame({
            "date": ["2026-01-01"],
            "outpatient_volume": [4800],
            "bed_turnover": [8.5],
            "infection_rate": [0.12],
        })
        names = get_indicator_names(df)
        assert "date" not in names
        assert "outpatient_volume" in names
        assert "bed_turnover" in names
        assert "infection_rate" in names
        assert len(names) == 3


class TestAlignByDate:
    """测试 align_by_date 函数"""

    def test_align_by_date(self):
        """测试多 DataFrame 日期对齐"""
        df1 = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02"],
            "value1": [10, 20],
        })
        df2 = pd.DataFrame({
            "date": ["2026-01-02", "2026-01-03"],
            "value2": [200, 300],
        })
        result = align_by_date([df1, df2])
        assert "date" in result.columns
        assert len(result) == 3  # 包含所有日期
        assert result["value1"].isna().sum() == 1  # 2026-01-03 缺失
        assert result["value2"].isna().sum() == 1  # 2026-01-01 缺失


class TestLoadAndNormalize:
    """测试 load_and_normalize 便捷函数"""

    def test_load_and_normalize_json(self, tmp_path):
        """测试自动识别并加载 JSON"""
        data = [
            {"date": "2026-01-03", "outpatient_volume": 5000},
            {"date": "2026-01-01", "outpatient_volume": 4800},
            {"date": "2026-01-02", "outpatient_volume": 4900},
        ]
        file_path = tmp_path / "test.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        result = load_and_normalize(file_path)
        # 应该按日期排序
        assert result["date"].iloc[0] == "2026-01-01"
        assert result["date"].iloc[-1] == "2026-01-03"

    def test_load_and_normalize_csv(self, tmp_path):
        """测试自动识别并加载 CSV"""
        file_path = tmp_path / "test.csv"
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "outpatient_volume"])
            writer.writerow(["2026-01-03", 5000])
            writer.writerow(["2026-01-01", 4800])

        result = load_and_normalize(file_path)
        assert result["date"].iloc[0] == "2026-01-01"

    def test_unsupported_format(self, tmp_path):
        """测试不支持的文件格式"""
        file_path = tmp_path / "test.txt"
        file_path.write_text("some data")
        try:
            load_and_normalize(file_path)
            assert False, "应该抛出 ValueError"
        except ValueError as e:
            assert "不支持" in str(e)
