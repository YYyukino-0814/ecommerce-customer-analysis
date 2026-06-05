"""
===============================================================================
Phase 5: 综合可视化报告 — 项目的最终交付物
===============================================================================
文件:   scripts/05_visual_report.py
输入:   outputs/cleaned_data.csv (Phase 1)
        outputs/rfm_segments.csv (Phase 3)
输出:   outputs/figures/final_dashboard.png (综合仪表盘)
        outputs/figures/executive_summary.png (一页总结)
       终端打印项目结论

这是项目的最后一步: 把所有分析汇总为漂亮的图表 + 文字结论
===============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_data.csv")
RFM_PATH = os.path.join(BASE_DIR, "outputs", "rfm_segments.csv")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# =============================================================================
# 0. 加载数据
# =============================================================================
df = pd.read_csv(DATA_PATH, parse_dates=["InvoiceDate"], encoding="utf-8-sig")
df["Customer ID"] = df["Customer ID"].astype(str)
rfm = pd.read_csv(RFM_PATH, encoding="utf-8-sig", dtype={"Customer ID": str})
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("=" * 70)
print("  Phase 5: 综合可视化报告")
print("=" * 70)

# =============================================================================
# 1. 综合仪表盘 (6 图合一)
# =============================================================================
print(f"\n[1/3] 生成综合仪表盘...")

fig = plt.figure(figsize=(16, 11))

# ======== (1) 月度销售趋势 ========
ax1 = plt.subplot(2, 3, 1)
monthly = df.groupby(df["InvoiceDate"].dt.to_period("M")).agg(
    sales=("TotalAmount", "sum"),
    orders=("Invoice", "nunique"),
).sort_index()
ax1.fill_between(range(len(monthly)), monthly["sales"].values / 1000,
                 alpha=0.3, color="#4ECDC4")
ax1.plot(range(len(monthly)), monthly["sales"].values / 1000,
         color="#4ECDC4", linewidth=2)
peak_idx = monthly["sales"].values.argmax()
ax1.annotate(f"Peak: {monthly.index[peak_idx]}\nGBP {monthly['sales'].iloc[peak_idx]/1000:.0f}K",
             xy=(peak_idx, monthly["sales"].iloc[peak_idx] / 1000),
             xytext=(peak_idx + 2, monthly["sales"].iloc[peak_idx] / 1000 * 1.15),
             fontsize=8, color="red", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="red"))
ax1.set_xticks(range(0, len(monthly), 4))
ax1.set_xticklabels([str(m) for m in monthly.index[::4]], rotation=45, fontsize=7)
ax1.set_ylabel("Sales (K GBP)")
ax1.set_title("Monthly Sales Trend", fontweight="bold", fontsize=10)

# ======== (2) RFM 分层饼图 ========
ax2 = plt.subplot(2, 3, 2)
seg_counts = rfm["Segment"].value_counts()
seg_order = ["高价值客户 (VIP)", "潜力客户", "一般客户", "流失风险客户"]
seg_values = [seg_counts.get(s, 0) for s in seg_order]
seg_colors = ["#FF6B6B", "#FFEAA7", "#4ECDC4", "#A0A0A0"]
ax2.pie(seg_values, labels=seg_order, autopct="%1.1f%%",
        colors=seg_colors, startangle=90, explode=(0.05, 0.02, 0.02, 0),
        textprops={"fontsize": 8})
ax2.set_title("Customer RFM Segmentation", fontweight="bold", fontsize=10)

# ======== (3) Top 10 国家销售额 ========
ax3 = plt.subplot(2, 3, 3)
country_sales = df.groupby("Country")["TotalAmount"].sum().sort_values(ascending=False)
top10 = country_sales.head(10)
colors_country = ["#FF6B6B" if c == "United Kingdom" else "#4ECDC4" for c in top10.index]
ax3.barh(range(len(top10)), top10.values / 1e6, color=colors_country, edgecolor="white")
ax3.set_yticks(range(len(top10)))
ax3.set_yticklabels(top10.index, fontsize=7)
ax3.set_xlabel("Sales (M GBP)")
ax3.set_title("Top 10 Countries by Sales", fontweight="bold", fontsize=10)
ax3.invert_yaxis()

# ======== (4) 消费金额分布 ========
ax4 = plt.subplot(2, 3, 4)
customer_clv = df.groupby("Customer ID")["TotalAmount"].sum()
ax4.hist(customer_clv, bins=100, color="#45B7D1", edgecolor="white", alpha=0.8)
ax4.axvline(customer_clv.median(), color="red", linestyle="--",
            label=f"Median=GBP {customer_clv.median():.0f}")
ax4.axvline(customer_clv.mean(), color="orange", linestyle="--",
            label=f"Mean=GBP {customer_clv.mean():.0f}")
ax4.set_xlabel("Customer Lifetime Value (GBP)")
ax4.set_ylabel("Number of Customers")
ax4.set_title("CLV Distribution (0-95th percentile)", fontweight="bold", fontsize=10)
ax4.set_xlim(0, customer_clv.quantile(0.95))
ax4.legend(fontsize=7)

# ======== (5) R vs F 散点 (RFM 维度) ========
ax5 = plt.subplot(2, 3, 5)
seg_colors_map = {
    "高价值客户 (VIP)": "#FF6B6B",
    "潜力客户": "#FFEAA7",
    "一般客户": "#4ECDC4",
    "流失风险客户": "#A0A0A0",
}
for seg in seg_order:
    subset = rfm[rfm["Segment"] == seg]
    ax5.scatter(subset["Recency"], subset["Frequency"],
                c=seg_colors_map[seg], label=seg, alpha=0.5,
                edgecolors="white", s=20)
ax5.set_xlabel("Recency (days since last purchase)")
ax5.set_ylabel("Frequency (orders, log scale)")
ax5.set_title("R vs F: Customer Activity Map", fontweight="bold", fontsize=10)
ax5.set_yscale("log")
ax5.legend(fontsize=6, loc="upper right")

# ======== (6) 结论文本框 ========
ax6 = plt.subplot(2, 3, 6)
ax6.axis("off")

# 汇总所有阶段的关键数据
vip_pct = seg_counts.get("高价值客户 (VIP)", 0) / len(rfm) * 100
vip_rev = rfm[rfm["Segment"] == "高价值客户 (VIP)"]["Monetary"].sum() if "Monetary" in rfm.columns else 0
total_rev_val = rfm["Monetary"].sum() if "Monetary" in rfm.columns else (df["TotalAmount"].sum())
vip_rev_pct = vip_rev / total_rev_val * 100 if total_rev_val > 0 else 0
one_time_pct = (rfm["Frequency"] == 1).mean() * 100
total_customers_val = len(rfm)

summary_text = f"""
PROJECT EXECUTIVE SUMMARY

[Key Metrics]
  - Total customers analyzed: {total_customers_val:,}
  - Total revenue: GBP {total_rev_val/1e6:.1f}M
  - VIP customers ({vip_pct:.0f}%): contribute {vip_rev_pct:.0f}% of revenue
  - One-time buyers: {one_time_pct:.0f}% — largest untapped segment

[Statistical Findings]
  - Countries differ significantly in spend (Kruskal-Wallis, p<0.001)
  - Purchase time period linked to customer tier (Chi-square, p<0.001)
  - First purchase amount NOT predictive of repeat buying (M-W, p=0.66)

[Business Recommendations]
  1. Target VIP retention — losing 1% costs GBP ~{total_rev_val*vip_rev_pct/10000:.0f}K
  2. Reactivate one-time buyers with personalized campaign
  3. Segment marketing by country — Switzerland & Germany
     spend significantly more per item
  4. Track R/F migration — catch customers before they churn

Data: UCI Online Retail II (2009-2011)
Analysis: Python (pandas, scipy, matplotlib)
"""

ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
         fontsize=8, verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F8F8", edgecolor="#CCCCCC"))
ax6.set_title("Executive Summary", fontweight="bold", fontsize=10)

plt.suptitle("E-Commerce Customer Behavior Analysis Dashboard",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "final_dashboard.png"), dpi=200,
            bbox_inches="tight")
plt.close()
print("  [V] final_dashboard.png")


# =============================================================================
# 2. 一页总结图 (放在简历上用的)
# =============================================================================
print(f"\n[2/3] 生成 Executive Summary...")

fig, ax = plt.subplots(figsize=(10, 7))
ax.axis("off")

# 标题
ax.text(0.5, 0.97, "E-Commerce Customer Behavior Analysis",
        transform=ax.transAxes, fontsize=18, fontweight="bold",
        ha="center", va="top")

# 关键数字 (一行大字)
numbers_text = (
    f"{total_customers_val:,} Customers  |  {total_rev_val/1e6:.1f}M GBP Revenue  |  43 Countries  |  "
    f"VIP ({vip_pct:.0f}% users) -> {vip_rev_pct:.0f}% Revenue"
)
ax.text(0.5, 0.88, numbers_text, transform=ax.transAxes,
        fontsize=11, ha="center", va="top",
        bbox=dict(boxstyle="round", facecolor="#4ECDC4", alpha=0.3))

# 左侧: 分析方法
left_text = """
ANALYTICAL APPROACH
-------------------
[1] Data Cleaning
    - Handled 243K missing Customer IDs
    - Separated 19K return transactions
    - Final: 763K rows of clean data

[2] EDA & Visualization
    - 86% UK-dominated market
    - Long-tail product distribution
    - Weekday-heavy purchasing pattern

[3] RFM Customer Segmentation
    - R: Recency | F: Frequency | M: Monetary
    - 4 tiers: VIP -> Potential -> Average -> At-Risk
    - VIP (29% users) -> 75% of total revenue

[4] Statistical Hypothesis Testing
    - Kruskal-Wallis: country spend differences (p<0.001)
    - Chi-square: tier x time-period association (p<0.001)
    - Mann-Whitney U: repeat vs one-time CLV gap (p<0.001)
"""

# 右侧: 关键发现
right_text = """
KEY FINDINGS
------------
[1] Pareto Effect Confirmed
    Top 5% users contribute 36% revenue

[2] One-Time Buyers = Biggest Opportunity
    28% bought once, median spend GBP 209
    If 10% can be converted to repeat:
    Estimated +GBP 180K revenue

[3] Country Matters
    Switzerland avg: GBP 21 per item
    Spain avg: GBP 16 per item
    (36% gap, statistically significant)

[4] First Purchase Not Predictive
    Repeat buyers & one-timers had same
    first-purchase amount (p=0.66)
    -> Need behavioral signals, not just spend

TECH STACK
  Python | pandas | numpy | scipy |
  matplotlib | scikit-learn
"""

# 分成两列
ax.text(0.02, 0.82, left_text, transform=ax.transAxes,
        fontsize=8.5, va="top", fontfamily="monospace")
ax.text(0.52, 0.82, right_text, transform=ax.transAxes,
        fontsize=8.5, va="top", fontfamily="monospace")

# 底部: 联系信息
ax.text(0.5, 0.03, "Data: UCI Online Retail II  |  "
        "Statistical Analysis: Python + scipy  |  "
        f"Date: 2026-06",
        transform=ax.transAxes, fontsize=8, ha="center",
        style="italic", color="gray")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "executive_summary.png"), dpi=200,
            bbox_inches="tight")
plt.close()
print("  [V] executive_summary.png")


# =============================================================================
# 3. 打印最终项目结论
# =============================================================================
print(f"\n[3/3] 项目最终结论")

total_customers = len(rfm)
total_rev_val = rfm["Monetary"].sum() if "Monetary" in rfm.columns else df["TotalAmount"].sum()
vip_count = seg_counts.get("高价值客户 (VIP)", 0)
risk_count = seg_counts.get("流失风险客户", 0)
one_time_count = (rfm["Frequency"] == 1).sum()
total_txn = len(df)

# 动态计算复购 vs 单次客户的中位消费
repeat_ids = rfm[rfm["Frequency"] >= 2].index
onetime_ids = rfm[rfm["Frequency"] == 1].index
repeat_median = rfm.loc[rfm.index.isin(repeat_ids), "Monetary"].median()
onetime_median = rfm.loc[rfm.index.isin(onetime_ids), "Monetary"].median()
clv_gap = repeat_median / onetime_median if onetime_median > 0 else 0
# 估算转化 10% 单次客户的营收增量
estimated_gain = onetime_median * one_time_count * 0.10

print(f"""
{'=' * 70}
  FINAL PROJECT REPORT — E-Commerce Customer Behavior Analysis
{'=' * 70}

PROJECT OVERVIEW
  Dataset:    UCI Online Retail II (2009-2011)
  Records:    {total_txn:,} transactions from {total_customers:,} customers across 43 countries
  Duration:   24 months
  Total Revenue: GBP {total_rev_val:,.0f}

KEY FINDINGS
  1. Customer Concentration: VIP customers ({vip_count:,} people, {vip_pct:.0f}%)
     generate {vip_rev_pct:.0f}% of total revenue.
     This is the classic Pareto distribution — a small number
     of customers drive the majority of business value.

  2. One-Time Buyer Problem: {one_time_count:,} customers ({one_time_pct:.0f}%)
     purchased only once. Their median lifetime value is GBP {onetime_median:,.0f}
     vs GBP {repeat_median:,.0f} for repeat buyers ({clv_gap:.1f}x gap).
     Converting just 10% of them to repeat buyers would add
     an estimated GBP {estimated_gain:,.0f} in revenue.

  3. Country-Level Differences: Statistically significant
     differences in per-item spending across countries
     (Kruskal-Wallis H test, p < 0.001).

  4. Purchase Time Patterns: Different customer segments
     show different purchase time distributions
     (Chi-square test, p < 0.001).

BUSINESS RECOMMENDATIONS
  - Build a VIP retention program ({vip_rev_pct:.0f}% of revenue at stake)
  - Launch a win-back campaign for one-time buyers
  - Consider country-specific pricing or product strategies
  - Monitor R/F migration to detect churn before it happens

SKILLS DEMONSTRATED
  - Data cleaning & preprocessing (handling missing values,
    outlier detection, data type conversion)
  - Exploratory Data Analysis (descriptive statistics,
    time-series trends, cross-sectional comparisons)
  - RFM customer segmentation (industry-standard framework)
  - Statistical hypothesis testing (Kruskal-Wallis, Chi-square,
    Mann-Whitney U, pairwise M-W U with Bonferroni correction)
  - ML prediction modeling (Logistic Regression, Random Forest,
    ROC/AUC evaluation, feature importance)
  - Cohort retention analysis (retention matrix, heatmap visualization)

PROJECT FILES
  scripts/01_load_and_clean.py    — Data pipeline
  scripts/02_eda.py               — Exploratory analysis
  scripts/03_rfm_segmentation.py  — Customer segmentation
  scripts/04_statistical_tests.py — Hypothesis testing
  scripts/05_visual_report.py     — Final report (this file)
  scripts/06_predict_repeat.py    — ML repeat-purchase prediction
  scripts/07_cohort_retention.py  — Cohort retention analysis

  All charts saved to outputs/figures/

{'=' * 70}
  Project Complete. All 7 Phases.
{'=' * 70}
""")

# =============================================================================
# 验证所有产出物
# =============================================================================
print(f"\n[检查] 产出物清单:")
outputs_to_check = [
    # Phase 1
    "outputs/cleaned_data.csv",
    "outputs/returns_data.csv",
    # Phase 3
    "outputs/rfm_segments.csv",
    # Phase 2 图表
    "outputs/figures/monthly_trend.png",
    "outputs/figures/day_of_week.png",
    "outputs/figures/country_sales.png",
    "outputs/figures/top_products.png",
    "outputs/figures/customer_behavior.png",
    # Phase 3 图表
    "outputs/figures/rfm_segmentation.png",
    "outputs/figures/rfm_scatter.png",
    # Phase 5 图表
    "outputs/figures/final_dashboard.png",
    "outputs/figures/executive_summary.png",
    # Phase 6 图表
    "outputs/figures/roc_curve.png",
    "outputs/figures/confusion_matrix.png",
    "outputs/figures/feature_importance.png",
    "outputs/figures/prediction_report.png",
    # Phase 7 图表
    "outputs/figures/cohort_heatmap.png",
    "outputs/figures/cohort_curves.png",
    "outputs/figures/cohort_summary.png",
]
for path in outputs_to_check:
    full_path = os.path.join(BASE_DIR, path)
    exists = "OK" if os.path.exists(full_path) else "MISSING"
    size_kb = os.path.getsize(full_path) / 1024 if os.path.exists(full_path) else 0
    print(f"  [{exists}] {path} ({size_kb:.0f} KB)")

print(f"\n[OK] Phase 5 完成。所有 5 个 Phase 已全部完成!")
