"""
LLM 体检报告生成器
使用 LLM 将异常检测结果和症候群分析转换为拟人化的医院体检报告文字
"""

from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass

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


@dataclass
class RiskLevel:
    """风险等级"""
    level: str  # 健康、亚健康、需关注、危险
    score: float  # 0-1
    description: str
    color: str  # 用于 HTML 报告的颜色

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level,
            "score": self.score,
            "description": self.description,
            "color": self.color
        }


def generate_risk_level(anomaly_score: float) -> RiskLevel:
    """
    根据异常分数生成风险等级。

    Args:
        anomaly_score: 异常分数（0-1，越大越异常）

    Returns:
        RiskLevel: 风险等级对象
    """
    if anomaly_score < 0.3:
        return RiskLevel(
            level="健康",
            score=anomaly_score,
            description="各项指标运行正常，未检测到明显异常",
            color="#28a745"  # 绿色
        )
    elif anomaly_score < 0.5:
        return RiskLevel(
            level="亚健康",
            score=anomaly_score,
            description="检测到轻度异常，建议关注近期指标变化趋势",
            color="#ffc107"  # 黄色
        )
    elif anomaly_score < 0.7:
        return RiskLevel(
            level="需关注",
            score=anomaly_score,
            description="检测到中度异常，部分指标偏离正常范围，建议深入分析原因",
            color="#fd7e14"  # 橙色
        )
    else:
        return RiskLevel(
            level="危险",
            score=anomaly_score,
            description="检测到严重异常，多项指标严重偏离正常值，需立即处理",
            color="#dc3545"  # 红色
        )


def generate_summary(indicators: List[str], top_anomalies: List[tuple]) -> str:
    """
    生成异常摘要段落。

    Args:
        indicators: 指标名称列表
        top_anomalies: 最异常的记录列表 [(index, score, row_data), ...]

    Returns:
        str: 异常摘要文本
    """
    if not top_anomalies:
        return "本期未检测到明显异常指标，各项运营数据在正常范围内波动。"

    lines = []
    lines.append(f"本期共检测到 {len(top_anomalies)} 个重点关注时间点：\n")

    for i, (idx, score, row_data) in enumerate(top_anomalies, 1):
        date = row_data.get("date", "未知")
        abnormal_indicators = []

        for indicator, value in row_data.items():
            if indicator == "date":
                continue
            indicator_cn = INDICATOR_NAMES_CN.get(indicator, indicator)
            abnormal_indicators.append(f"{indicator_cn}={value}")

        lines.append(
            f"  {i}. {date}（异常分数：{score:.2f}）："
            f"{'；'.join(abnormal_indicators)}"
        )

    return "\n".join(lines)


def generate_recommendations(syndromes: List[Dict[str, Any]]) -> List[str]:
    """
    根据症候群生成整改建议。

    Args:
        syndromes: 症候群列表，每个元素是 SyndromeMatch.to_dict() 的结果

    Returns:
        List[str]: 整改建议列表
    """
    recommendations = []

    # 建议模板
    template_map = {
        "infection_cluster": "【感染聚集期】建议立即开展院感排查，加强消毒隔离措施，对疑似聚集性感染进行流行病学调查，并评估是否需要暂停相关科室部分业务。",
        "bed_turnover_decline": "【床位周转下降】建议梳理住院流程，分析床位闲置原因，加强出院管理，优化术前检查流程，提升床位使用效率。",
        "complaint_surge": "【投诉激增】建议召开服务质量专题会，梳理近期投诉热点问题，对涉事科室进行约谈，制定针对性整改措施。",
        "weekend_syndrome": "【周末综合症】建议评估周末门诊排班，优化急诊分流机制，考虑增设周末专家门诊以平衡工作日压力。",
        "thursday_congestion": "【周四拥堵】建议分析周四门诊高峰成因，考虑调整出诊医生配置或推行预约制分流。",
        "revenue_decline": "【收入下滑】建议全面分析收入下降原因，评估DRG分组影响，关注均次费用变化，制定增收节支方案。",
        "emergency_surge": "【急诊高峰】建议启动急诊分流预案，联系医联体单位协助转诊，加强预检分诊能力，排查季节性疾病聚集因素。",
        "surgery_slump": "【手术低谷】建议评估手术室资源利用情况，检查手术排程效率，关注外科医生工作负荷和手术设备可用性。",
        "length_of_stay_extended": "【住院天数延长】建议开展平均住院日专项分析，优化临床路径，推行日间手术模式，加强DRG成本管控。",
        "multi_indicator_anomaly": "【多指标联动异常】建议召开运营分析会，全面排查系统性风险，多部门联合制定综合整改方案。",
    }

    for syndrome in syndromes:
        syndrome_id = syndrome.get("syndrome_id", "")
        name = syndrome.get("name", "未知症候群")
        severity = syndrome.get("severity", 1)

        if syndrome_id in template_map:
            rec = template_map[syndrome_id]
            if severity >= 3:
                rec = "⚠️ " + rec  # 高危标记
            recommendations.append(rec)
        else:
            recommendations.append(f"【{name}】建议相关科室密切关注指标变化，及时分析原因并采取相应措施。")

    if not recommendations:
        recommendations.append("继续保持当前运营态势，定期监测各项指标变化。")

    return recommendations


def build_prompt(
    anomalies: List[tuple],
    syndromes: List[Dict[str, Any]],
    date_range: tuple,
    risk_level: RiskLevel,
    indicators_summary: str
) -> str:
    """
    根据检测结果构建 LLM prompt。

    Args:
        anomalies: 异常记录列表 [(index, score, row_data), ...]
        syndromes: 症候群列表
        date_range: 日期范围 (开始日期, 结束日期)
        risk_level: 风险等级
        indicators_summary: 指标统计摘要

    Returns:
        str: 构建好的 prompt
    """
    start_date, end_date = date_range

    # 构建异常描述
    anomaly_lines = []
    for idx, score, row_data in anomalies[:10]:  # 最多10条
        date = row_data.get("date", "未知")
        abnormal_parts = []
        for indicator, value in row_data.items():
            if indicator == "date":
                continue
            indicator_cn = INDICATOR_NAMES_CN.get(indicator, indicator)
            abnormal_parts.append(f"{indicator_cn}={value}")
        anomaly_lines.append(f"日期:{date}, 异常分数:{score:.3f}, 指标值:{', '.join(abnormal_parts)}")

    anomaly_text = "\n".join(anomaly_lines) if anomaly_lines else "无明显异常"

    # 构建症候群描述
    syndrome_lines = []
    for s in syndromes:
        syndrome_lines.append(
            f"- {s['name']}（严重程度:{s['severity']}/3）: {s['description']}，"
            f"涉及指标:{', '.join(s.get('involved_indicators', []))}，"
            f"触发时间:{', '.join(s.get('trigger_dates', [])[:3])}"
        )
    syndrome_text = "\n".join(syndrome_lines) if syndrome_lines else "未检测到症候群"

    prompt = f"""你是医院运营管理专家，负责生成一份拟人化的「医院体检报告」。

## 报告基本信息
- 报告周期：{start_date} 至 {end_date}
- 总体风险等级：{risk_level.level}（{risk_level.description}）
- 异常记录数：{len(anomalies)} 条
- 症候群数：{len(syndromes)} 个

## 指标统计摘要
{indicators_summary}

## 重点异常记录
{anomaly_text}

## 症候群检测结果
{syndrome_text}

## 输出要求
请生成一份完整的医院体检报告，包含以下部分：

1. **报告摘要**（100字以内）：用一句话总结医院整体运营状态
2. **异常指标分析**（200-300字）：详细描述检测到的异常指标，分析可能原因
3. **症候群解读**（200-300字）：解释各症候群的含义和对医院运营的影响
4. **整改建议**（200-300字）：针对发现的问题提出具体可执行的整改建议
5. **恢复预期**（100字以内）：预估各项指标恢复正常的时间周期

请用专业但易懂的语言撰写报告，避免过于技术化的表述，使报告易于医院管理层阅读和理解。

报告应体现「医疗从业者」的专业性和「健康管理师」的关怀感，语言风格庄重、专业、有温度。"""
    return prompt


def _call_openai(
    api_key: str,
    prompt: str,
    model: str = "gpt-4o-mini"
) -> str:
    """
    调用 OpenAI API 生成报告。

    Args:
        api_key: OpenAI API 密钥
        prompt: 构建好的 prompt
        model: 模型名称

    Returns:
        str: 生成的报告文本
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("请安装 openai 包: pip install openai")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一位专业的医院运营管理顾问。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=2000
    )
    return response.choices[0].message.content


def _call_anthropic(
    api_key: str,
    prompt: str,
    model: str = "claude-3-haiku-20240307"
) -> str:
    """
    调用 Anthropic API 生成报告。

    Args:
        api_key: Anthropic API 密钥
        prompt: 构建好的 prompt
        model: 模型名称

    Returns:
        str: 生成的报告文本
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("请安装 anthropic 包: pip install anthropic")

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response.content[0].text


def _generate_fallback_report(
    anomalies: List[tuple],
    syndromes: List[Dict[str, Any]],
    date_range: tuple,
    risk_level: RiskLevel,
    indicators_summary: str
) -> str:
    """
    生成模板报告（当 LLM 不可用时的降级方案）。

    Args:
        anomalies: 异常记录列表
        syndromes: 症候群列表
        date_range: 日期范围
        risk_level: 风险等级
        indicators_summary: 指标统计摘要

    Returns:
        str: 模板报告文本
    """
    start_date, end_date = date_range

    # 生成异常摘要
    anomaly_summary = generate_summary(
        [a[2].get("date", "") for a in anomalies],
        anomalies
    )

    # 生成建议
    recommendations = generate_recommendations(syndromes)

    # 预计算会变化的部分（避免 f-string 表达式中的反斜杠）
    if anomalies or syndromes:
        summary_note = f"共检测到 {len(anomalies)} 个异常时间点和 {len(syndromes)} 个症候群，需要重点关注。"
    else:
        summary_note = "各项指标运行基本正常。"

    if anomalies:
        anomaly_cause = "- 指标波动超出正常范围，需关注季节性因素和随机变异"
    else:
        anomaly_cause = "未检测到显著异常。"

    syndrome_items = []
    for s in syndromes[:5]:
        severity_str = "高" if s["severity"] >= 3 else "中" if s["severity"] >= 2 else "低"
        syndrome_items.append(f"- **{s['name']}**：{s['description']}（严重程度：{severity_str}）")
    syndrome_text = "\n".join(syndrome_items) if syndrome_items else "未检测到明显症候群。"

    rec_items = []
    for i, rec in enumerate(recommendations, 1):
        rec_items.append(f"{i}. {rec}")
    rec_text = "\n".join(rec_items)

    report = f"""
# 医院体检报告（模板）

> 本报告由系统自动生成（LLM 服务未启用，使用模板生成）

**报告周期**：{start_date} 至 {end_date}
**风险等级**：{risk_level.level}
**生成时间**：自动生成

---

## 一、报告摘要

{start_date} 至 {end_date} 期间，贵院整体运营{risk_level.description}。
{summary_note}

---

## 二、异常指标分析

### 重点异常记录

{anomaly_summary}

### 异常原因分析

基于检测到的异常模式，初步分析可能存在以下问题：
{anomaly_cause}

---

## 三、症候群解读

### 检测到的症候群

{syndrome_text}

---

## 四、整改建议

{rec_text}

---

## 五、恢复预期

预计在采取相应整改措施后，各项异常指标将在 **1-2 周内**逐步回归正常范围。
请持续监测相关指标，如异常持续超过 2 周，建议组织专题分析会。

---

*本报告由 医院体检报告生成器 自动生成*
"""
    return report.strip()


def generate_report(
    api_key: Optional[str],
    prompt: str,
    model: str = "gpt-4o-mini"
) -> str:
    """
    调用 LLM API 生成报告。

    Args:
        api_key: API 密钥，如果为 None 则使用降级方案
        prompt: 构建好的 prompt
        model: 模型名称

    Returns:
        str: 生成的报告文本
    """
    if not api_key or api_key.strip() == "":
        # 使用降级方案
        return None  # 调用方需要使用 build_prompt + _generate_fallback_report

    # 检测 API 类型
    api_key_lower = api_key.lower()
    if api_key_lower.startswith("sk-"):
        return _call_openai(api_key, prompt, model)
    elif api_key_lower.startswith("sk-ant-"):
        return _call_anthropic(api_key, prompt, model)
    else:
        # 默认为 OpenAI
        return _call_openai(api_key, prompt, model)


def generate_streaming_report(
    api_key: str,
    prompt: str,
    model: str = "gpt-4o-mini"
) -> Generator[str, None, None]:
    """
    流式调用 LLM API 生成报告。

    Args:
        api_key: API 密钥
        prompt: 构建好的 prompt
        model: 模型名称

    Yields:
        str: 报告文本片段
    """
    if not api_key or api_key.strip() == "":
        return

    try:
        from openai import OpenAI
    except ImportError:
        return

    client = OpenAI(api_key=api_key)
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一位专业的医院运营管理顾问。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=2000,
        stream=True
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


@dataclass
class ReportResult:
    """完整报告结果"""
    report_text: str
    risk_level: RiskLevel
    summary: str
    recommendations: List[str]
    anomalies: List[tuple]
    syndromes: List[Dict[str, Any]]
    date_range: tuple
    llm_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_text": self.report_text,
            "risk_level": self.risk_level.to_dict(),
            "summary": self.summary,
            "recommendations": self.recommendations,
            "anomalies_count": len(self.anomalies),
            "syndromes_count": len(self.syndromes),
            "date_range": self.date_range,
            "llm_used": self.llm_used
        }


def build_indicators_summary(df) -> str:
    """
    构建指标的统计摘要。

    Args:
        df: 包含指标的 DataFrame

    Returns:
        str: 指标统计摘要文本
    """
    lines = []
    for col in df.columns:
        if col == "date":
            continue
        mean_val = df[col].mean()
        std_val = df[col].std()
        min_val = df[col].min()
        max_val = df[col].max()
        indicator_cn = INDICATOR_NAMES_CN.get(col, col)
        lines.append(
            f"- {indicator_cn}：均值={mean_val:.2f}，标准差={std_val:.2f}，"
            f"范围=[{min_val:.2f}, {max_val:.2f}]"
        )
    return "\n".join(lines) if lines else "数据不足"


def generate_full_report(
    df,
    anomalies: List[tuple],
    syndromes: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    use_fallback: bool = True
) -> ReportResult:
    """
    生成完整报告（异常检测结果的最终输出）。

    Args:
        df: DataFrame
        anomalies: 异常记录列表
        syndromes: 症候群列表
        api_key: API 密钥
        model: 模型名称
        use_fallback: 当 LLM 不可用时是否使用模板生成

    Returns:
        ReportResult: 完整报告结果
    """
    date_range = (df["date"].min(), df["date"].max()) if "date" in df.columns else ("", "")

    # 计算风险等级
    max_anomaly_score = max([a[1] for a in anomalies], default=0.0)
    risk_level = generate_risk_level(max_anomaly_score)

    # 构建指标摘要
    indicators_summary = build_indicators_summary(df)

    # 生成摘要和建议（独立于 LLM）
    summary = generate_summary([c for c in df.columns if c != "date"], anomalies)
    syndrome_dicts = [s.to_dict() if hasattr(s, 'to_dict') else s for s in syndromes]
    recommendations = generate_recommendations(syndrome_dicts)

    # 尝试使用 LLM 生成报告
    report_text = ""
    llm_used = False

    if api_key and api_key.strip():
        prompt = build_prompt(
            anomalies,
            syndrome_dicts,
            date_range,
            risk_level,
            indicators_summary
        )
        try:
            report_text = generate_report(api_key, prompt, model)
            llm_used = True
        except Exception as e:
            report_text = f"[LLM调用失败: {e}]"
            if use_fallback:
                pass  # 继续使用模板
            else:
                raise

    if not report_text and use_fallback:
        # 使用模板生成
        report_text = _generate_fallback_report(
            anomalies,
            syndrome_dicts,
            date_range,
            risk_level,
            indicators_summary
        )

    return ReportResult(
        report_text=report_text,
        risk_level=risk_level,
        summary=summary,
        recommendations=recommendations,
        anomalies=anomalies,
        syndromes=syndrome_dicts,
        date_range=date_range,
        llm_used=llm_used
    )
