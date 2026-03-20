"""
医院体检报告生成器 - CLI 入口
命令行工具：一键生成医院体检报告

用法：
    python main.py --input data/sample_indicators.json --output output/report.html
    python main.py --input data/sample_indicators.json --output output/report.html --api-key sk-xxx
    python main.py --input data/sample_indicators.json --output output/report.html --dry-run
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

# 导入项目模块
from src.data_loader import load_and_normalize, get_indicator_names
from src.detector import detect_anomalies, get_anomaly_threshold
from src.syndrome import detect_all_syndromes
from src.reporter import generate_full_report, build_indicators_summary
from src.visualizer import generate_all_charts, generate_html_report


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="医院体检报告生成器 - 基于多变量异常检测与症候群识别",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python main.py --input data/sample_indicators.json --output output/report.html
  python main.py --input data/sample_indicators.json --output output/report.html --api-key sk-xxx
  python main.py --input data/sample_indicators.json --output output/report.html --dry-run
  python main.py --input data/sample_indicators.json --method one_class_svm --threshold 85
        """
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="输入数据文件路径（支持 JSON/CSV 格式）"
    )

    parser.add_argument(
        "--output", "-o",
        required=True,
        help="输出 HTML 报告路径"
    )

    parser.add_argument(
        "--method", "-m",
        choices=["isolation_forest", "one_class_svm"],
        default="isolation_forest",
        help="异常检测方法（默认：isolation_forest）"
    )

    parser.add_argument(
        "--api-key", "-k",
        default=None,
        help="LLM API 密钥（支持 OpenAI sk-* 和 Anthropic sk-ant-*）；不指定则使用模板生成"
    )

    parser.add_argument(
        "--model", "-M",
        default="gpt-4o-mini",
        help="LLM 模型名称（默认：gpt-4o-mini）"
    )

    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=90,
        help="异常阈值百分位数（默认：90，即 90%% 分位数以上视为异常）"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="干运行模式：不调用 LLM，使用模板生成报告（用于测试）"
    )

    parser.add_argument(
        "--charts-dir", "-c",
        default=None,
        help="图表输出目录（默认：output 目录下 charts 子目录）"
    )

    parser.add_argument(
        "--benchmark", "-b",
        default=None,
        help="基准数据 CSV 文件路径（可选，用于雷达图对比）"
    )

    return parser.parse_args()


class ProgressTracker:
    """进度跟踪器"""

    def __init__(self, total_steps: int):
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = datetime.now()

    def step(self, message: str, status: str = "running"):
        """显示进度步骤"""
        self.current_step += 1
        elapsed = (datetime.now() - self.start_time).total_seconds()
        symbols = {"running": "⏳", "success": "✅", "error": "❌", "skip": "⏭️"}
        symbol = symbols.get(status, "  ")
        print(f"  {symbol} [{self.current_step}/{self.total_steps}] {message} ({elapsed:.1f}s)")

    def finish(self, message: str, status: str = "success"):
        """完成所有步骤"""
        elapsed = (datetime.now() - self.start_time).total_seconds()
        symbols = {"success": "✅", "error": "❌"}
        symbol = symbols.get(status, "  ")
        print(f"\n{symbol} {message} (总耗时: {elapsed:.1f}s)")


def print_banner():
    """打印横幅"""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║           🏥 医院体检报告生成器 v1.0 🏥                        ║
║   基于多变量异常检测与症候群识别的医院运营分析系统              ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_step(step_num: int, total: int, message: str, status: str = "running"):
    """打印步骤状态"""
    symbols = {"running": "⏳", "success": "✅", "error": "❌", "skip": "⏭️"}
    symbol = symbols.get(status, "  ")
    print(f"  {symbol} [{step_num}/{total}] {message}")


def main():
    """主函数"""
    args = parse_args()

    print_banner()

    # 检查输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"\n❌ 错误：输入文件不存在: {args.input}")
        sys.exit(1)

    # 确定图表输出目录
    if args.charts_dir:
        charts_dir = Path(args.charts_dir)
    else:
        output_path = Path(args.output)
        charts_dir = output_path.parent / "charts"

    # 确保输出目录存在
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 确定 API 密钥
    api_key = args.api_key
    if not api_key:
        # 尝试从环境变量读取
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")

    # 干运行模式
    dry_run = args.dry_run
    if dry_run:
        print("  ℹ️ 干运行模式：使用模板生成报告，不调用 LLM")

    total_steps = 7
    step = 0

    # ========== 步骤 1：数据加载 ==========
    step += 1
    print_step(step, total_steps, "加载数据文件", "running")
    try:
        df = load_and_normalize(str(input_path))
        indicators = get_indicator_names(df)
        print_step(step, total_steps, f"加载数据文件（{len(df)} 条记录，{len(indicators)} 个指标）", "success")
    except Exception as e:
        print_step(step, total_steps, f"加载数据文件失败: {e}", "error")
        sys.exit(1)

    # ========== 步骤 2：异常检测 ==========
    step += 1
    print_step(step, total_steps, f"执行异常检测（方法：{args.method}）", "running")
    try:
        scores, threshold, top_anomalies = detect_anomalies(
            df,
            method=args.method,
            threshold_percentile=args.threshold
        )
        anomaly_indices = [i for i, s in enumerate(scores) if s >= threshold]
        print_step(
            step, total_steps,
            f"异常检测完成（检测到 {len(anomaly_indices)} 个异常点，阈值：{threshold:.3f}）",
            "success"
        )
    except Exception as e:
        print_step(step, total_steps, f"异常检测失败: {e}", "error")
        sys.exit(1)

    # ========== 步骤 3：症候群识别 ==========
    step += 1
    print_step(step, total_steps, "识别症候群模式", "running")
    try:
        syndrome_report = detect_all_syndromes(df)
        syndrome_summary = syndrome_report.get_summary()
        print_step(
            step, total_steps,
            f"症候群识别完成（检测到 {syndrome_summary['total_syndromes']} 个症候群）",
            "success"
        )
    except Exception as e:
        print_step(step, total_steps, f"症候群识别失败: {e}", "error")
        sys.exit(1)

    # ========== 步骤 4：生成图表 ==========
    step += 1
    print_step(step, total_steps, "生成可视化图表", "running")
    try:
        # 获取风险等级
        risk_level_dict = None
        if top_anomalies:
            max_score = max([a[1] for a in top_anomalies])
        else:
            max_score = 0.0

        if max_score < 0.3:
            risk_level_str = "健康"
        elif max_score < 0.5:
            risk_level_str = "亚健康"
        elif max_score < 0.7:
            risk_level_str = "需关注"
        else:
            risk_level_str = "危险"

        risk_level_dict = {"level": risk_level_str}

        # 生成所有图表
        charts = generate_all_charts(
            df=df,
            scores=scores,
            threshold=threshold,
            anomaly_indices=anomaly_indices,
            output_dir=str(charts_dir),
            risk_level=risk_level_dict
        )
        print_step(
            step, total_steps,
            f"图表生成完成（{len(charts)} 个图表）",
            "success"
        )
    except Exception as e:
        print_step(step, total_steps, f"图表生成失败: {e}", "error")
        # 不退出，继续生成报告
        charts = {}

    # ========== 步骤 5：生成报告 ==========
    step += 1
    print_step(step, total_steps, "生成体检报告", "running")
    try:
        # 确定 API 密钥（干运行时禁用）
        actual_api_key = None if dry_run else api_key

        # 生成完整报告
        report_result = generate_full_report(
            df=df,
            anomalies=top_anomalies,
            syndromes=syndrome_report.detected_syndromes,
            api_key=actual_api_key,
            model=args.model,
            use_fallback=True
        )

        if report_result.llm_used:
            print_step(step, total_steps, "体检报告生成完成（使用 LLM）", "success")
        else:
            print_step(step, total_steps, "体检报告生成完成（使用模板）", "success")

    except Exception as e:
        print_step(step, total_steps, f"报告生成失败: {e}", "error")
        sys.exit(1)

    # ========== 步骤 6：生成 HTML ==========
    step += 1
    print_step(step, total_steps, "生成 HTML 报告", "running")
    try:
        # 准备元数据
        date_range = report_result.date_range
        metadata = {
            "date_range": f"{date_range[0]} 至 {date_range[1]}",
            "total_records": len(df),
            "anomaly_count": len(anomaly_indices),
            "syndrome_count": syndrome_summary["total_syndromes"],
        }

        # 生成 HTML 报告
        html_path = generate_html_report(
            charts=charts,
            report_text=report_result.report_text,
            output_path=str(output_path),
            risk_level=risk_level_dict,
            metadata=metadata
        )
        print_step(step, total_steps, f"HTML 报告已保存: {output_path}", "success")

    except Exception as e:
        print_step(step, total_steps, f"HTML 报告生成失败: {e}", "error")
        sys.exit(1)

    # ========== 步骤 7：完成 ==========
    step += 1
    elapsed_total = 0  # 简化，不再计算总耗时

    print(f"\n{'='*60}")
    print(f"  🏥 医院体检报告生成完成")
    print(f"{'='*60}")
    print(f"  📊 数据记录：{len(df)} 条")
    print(f"  ⚠️  异常点数：{len(anomaly_indices)} 个")
    print(f"  🔍 症候群数：{syndrome_summary['total_syndromes']} 个")
    print(f"  📋 风险等级：{risk_level_str}")
    print(f"  📄 报告文件：{output_path}")
    print(f"  📈 图表目录：{charts_dir}")
    if report_result.llm_used:
        print(f"  🤖 报告模式：LLM 生成")
    else:
        print(f"  📝 报告模式：模板生成（dry-run）")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
