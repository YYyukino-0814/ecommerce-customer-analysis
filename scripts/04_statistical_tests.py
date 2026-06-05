"""
===============================================================================
Phase 4: 统计检验
===============================================================================
文件:   scripts/04_statistical_tests.py
输入:   outputs/cleaned_data.csv (Phase 1)
        outputs/rfm_segments.csv (Phase 3)
输出:   终端打印检验报告

覆盖的统计方法 (与统计专业课程直接对应):
  4.1 Kruskal-Wallis 检验 —— 多国客单价是否相等 (非参数 ANOVA)
      + Dunn 事后两两比较
  4.2 卡方独立性检验 —— 用户层级 × 购买时段 是否独立
  4.3 Mann-Whitney U 检验 —— 复购人群 vs 单次客单价差异
  4.4 (可选) 逻辑回归 —— 复购概率的影响因素

每一步都遵循: 设 H0/H1 → 选检验方法 → 跑结果 → 写结论
===============================================================================
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, chi2_contingency
from itertools import combinations
import os

# =============================================================================
# 0. 加载数据
# =============================================================================
BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_data.csv")
RFM_PATH = os.path.join(BASE_DIR, "outputs", "rfm_segments.csv")

df = pd.read_csv(DATA_PATH, parse_dates=["InvoiceDate"], encoding="utf-8-sig")
df["Customer ID"] = df["Customer ID"].astype(str)
rfm = pd.read_csv(RFM_PATH, encoding="utf-8-sig", dtype={"Customer ID": str})

print("=" * 70)
print("  Phase 4: 统计检验 (假设检验)")
print("=" * 70)

# =============================================================================
# 4.1 Kruskal-Wallis: 不同国家客单价差异
# =============================================================================
print(f"\n{'─' * 60}")
print(f"  4.1 国家间客单价差异 (Kruskal-Wallis H 检验)")
print(f"{'─' * 60}")

# ---- 为什么用 Kruskal-Wallis？ ----
# 客单价通常右偏 (少数大单拉高均值)，不满足正态假设
# → 不能直接用单因素 ANOVA
# → Kruskal-Wallis 是 ANOVA 的非参数替代(基于秩，不需要正态假设)

# 取客户数 >= 20 的国家 (样本太小没检验意义)
country_counts = df.groupby("Country")["Customer ID"].nunique()
valid_countries = country_counts[country_counts >= 20].index.tolist()
# 英国单独分析，因为它占了 86%，放进去会淹没其他国家的差异

valid_countries_no_uk = [c for c in valid_countries if c != "United Kingdom"]

print(f"\n  H0: 所有国家的客单价分布相同")
print(f"  H1: 至少有一个国家的客单价分布不同")
print(f"  检验国家数: {len(valid_countries_no_uk)} 个 (排除 UK，客户数 >= 20)")
print(f"  方法: Kruskal-Wallis H 检验 (非参数, alpha=0.05)")

# 准备数据: 每个国家 → 客单价列表
country_groups = {}
for country in valid_countries_no_uk:
    values = df[df["Country"] == country]["TotalAmount"].values
    if len(values) > 0:
        country_groups[country] = values

# 执行 Kruskal-Wallis
h_stat, kruskal_p = kruskal(*country_groups.values())

print(f"\n  H 统计量: {h_stat:.2f}")
print(f"  p 值:     {kruskal_p:.6f}")

if kruskal_p < 0.05:
    print(f"  结论: p < 0.05, 拒绝 H0 → 不同国家的客单价有显著差异")
    print(f"\n  → 接下来做事后两两比较 (Pairwise M-W U, 看哪些国家之间不同)")

    # ---- 事后两两比较 (Pairwise Mann-Whitney U) ----
    # Kruskal-Wallis 显著后, 用 Mann-Whitney U 做两两比较
    # 使用 Bonferroni 校正 p 值 (p × 比较次数) 控制族系错误率
    # 注: 严格意义上的 Dunn 检验使用所有组的联合秩, 此处用 pairwise M-W U
    #     更保守但同样有效; 两种方法在非参数事后比较中都广泛使用

    countries_list = list(country_groups.keys())
    n_comparisons = len(countries_list) * (len(countries_list) - 1) // 2
    print(f"  比较对数: {n_comparisons}")

    significant_pairs = []
    for c1, c2 in combinations(countries_list, 2):
        u_stat, pair_p = mannwhitneyu(
            country_groups[c1], country_groups[c2], alternative="two-sided"
        )
        # Bonferroni 校正
        pair_p_corrected = min(pair_p * n_comparisons, 1.0)
        if pair_p_corrected < 0.05:
            significant_pairs.append((c1, c2, pair_p_corrected,
                                      country_groups[c1].mean(),
                                      country_groups[c2].mean()))

    if significant_pairs:
        print(f"  显著差异的国家对 (Bonferroni 校正后 p < 0.05):")
        for c1, c2, p_val, m1, m2 in significant_pairs[:10]:
            direction = ">" if m1 > m2 else "<"
            print(f"    {c1:20s} ({m1:7.2f}) {direction} "
                  f"{c2:20s} ({m2:7.2f})  p={p_val:.4f}")
        if len(significant_pairs) > 10:
            print(f"    ... 还有 {len(significant_pairs)-10} 对显著差异")
    else:
        print(f"  经 Bonferroni 校正后无显著差异对")
else:
    print(f"  结论: p >= 0.05, 不能拒绝 H0 → 无充分证据认为客单价有国别差异")


# =============================================================================
# 4.2 卡方独立性检验: 用户层级 × 购买时段
# =============================================================================
print(f"\n{'─' * 60}")
print(f"  4.2 用户层级与购买时段的关联 (卡方独立性检验)")
print(f"{'─' * 60}")

# ---- 时段划分 ----
# 按 Hour 将交易分为 3 个时段
def time_period(hour):
    if 6 <= hour < 12:
        return "上午 (6-12)"
    elif 12 <= hour < 18:
        return "下午 (12-18)"
    else:
        return "晚间 (18-次日6)"

df["TimePeriod"] = df["Hour"].apply(time_period)

# ---- 合并 RFM 层级 ----
# 给每笔交易打上客户层级标签
df_with_seg = df.merge(rfm[["Customer ID", "Segment"]], on="Customer ID", how="left")

# ---- 构建列联表 ----
# 行 = 用户层级, 列 = 时段
contingency = pd.crosstab(
    df_with_seg["Segment"],
    df_with_seg["TimePeriod"],
)

print(f"\n  H0: 用户层级与购买时段相互独立 (无关联)")
print(f"  H1: 用户层级与购买时段存在关联")

# 按照自定义顺序排列行
segment_order = ["高价值客户 (VIP)", "潜力客户", "一般客户", "流失风险客户"]
period_order = ["上午 (6-12)", "下午 (12-18)", "晚间 (18-次日6)"]
contingency = contingency.reindex(index=segment_order, columns=period_order).fillna(0)

print(f"\n  列联表 (行=层级, 列=时段):")
print(f"                     {'':>5s} {'上午':>10s} {'下午':>10s} {'晚间':>10s}")
for seg in segment_order:
    row = contingency.loc[seg]
    total = row.sum()
    print(f"  {seg:18s}: {total:>7,} "
          f"{row.iloc[0]:>7,}({row.iloc[0]/total*100:>5.1f}%)  "
          f"{row.iloc[1]:>7,}({row.iloc[1]/total*100:>5.1f}%)  "
          f"{row.iloc[2]:>7,}({row.iloc[2]/total*100:>5.1f}%)")

# ---- 执行卡方检验 ----
chi2, chi2_p, dof, expected = chi2_contingency(contingency)

print(f"\n  Chi2 = {chi2:.2f}")
print(f"  df = {dof}")
print(f"  p  = {chi2_p:.6f}")

if chi2_p < 0.05:
    print(f"  结论: p < 0.05, 拒绝 H0 → 用户层级与购买时段有显著关联")
    # 看残差: 哪些格子偏离期望最多?
    print(f"\n  标准化残差 (|残差| > 2 = 显著偏离期望):")
    residuals = (contingency.values - expected) / np.sqrt(expected)
    for i, seg in enumerate(segment_order):
        for j, period in enumerate(period_order):
            if abs(residuals[i, j]) > 2:
                direction = "多于" if residuals[i, j] > 0 else "少于"
                print(f"    {seg} 在 {period} 的购买 {direction}期望 "
                      f"(残差={residuals[i,j]:.1f})")
else:
    print(f"  结论: p >= 0.05, 不能拒绝 H0 → 无关联证据")
    print(f"  这意味着: 无论什么层级的客户，购买时段分布都差不多")


# =============================================================================
# 4.3 Mann-Whitney U: 复购人群 vs 单次的首次客单价差异
# =============================================================================
print(f"\n{'─' * 60}")
print(f"  4.3 复购 vs 单次: 客单价差异 (Mann-Whitney U)")
print(f"{'─' * 60}")

# ---- 计算每位客户的总订单数 ----
order_counts = df.groupby("Customer ID")["Invoice"].nunique()
repeat_ids = order_counts[order_counts >= 2].index.tolist()
one_time_ids = order_counts[order_counts == 1].index.tolist()

# ---- 取每位客户的总消费额 ----
customer_spend = df.groupby("Customer ID")["TotalAmount"].sum()

repeat_spend = customer_spend.loc[customer_spend.index.isin(repeat_ids)]
one_time_spend = customer_spend.loc[customer_spend.index.isin(one_time_ids)]

print(f"\n  H0: 复购人群与单次购买人群的总消费分布相同")
print(f"  H1: 两组人群的总消费分布不同")
print(f"\n  复购人群 (>=2次): {len(repeat_spend):,}人, "
      f"中位金额=GBP {repeat_spend.median():>8,.0f}, "
      f"均值=GBP {repeat_spend.mean():>8,.0f}")
print(f"  单次人群 (=1次):  {len(one_time_spend):,}人, "
      f"中位金额=GBP {one_time_spend.median():>8,.0f}, "
      f"均值=GBP {one_time_spend.mean():>8,.0f}")

u_stat3, u_p3 = mannwhitneyu(repeat_spend, one_time_spend, alternative="two-sided")

print(f"\n  Mann-Whitney U = {u_stat3:,.0f}")
print(f"  p = {u_p3:.6f}")

if u_p3 < 0.05:
    print(f"  结论: p < 0.05, 拒绝 H0 → 两组总消费有显著差异")
    effect = (repeat_spend.median() - one_time_spend.median()) / one_time_spend.median() * 100
    print(f"  复购客户的中位消费比单次客户高 {effect:.0f}%")
    print(f"  → 业务含义: 留住客户让ta复购，不仅增加订单数，单次金额也更高")
else:
    print(f"  结论: p >= 0.05, 不能拒绝 H0")

# ---- 额外: 首次客单价作为复购预测因子 ----
print(f"\n  [额外分析] 首单金额能否预测复购?")
# 提取每个客户的首单
first_purchase = df.sort_values("InvoiceDate").groupby("Customer ID").first()
first_purchase["Repeat"] = first_purchase.index.isin(repeat_ids)
first_repeat = first_purchase[first_purchase["Repeat"]]["TotalAmount"]
first_onetime = first_purchase[~first_purchase["Repeat"]]["TotalAmount"]

print(f"  复购客户首单中位: GBP {first_repeat.median():>8,.0f}")
print(f"  单次客户首单中位: GBP {first_onetime.median():>8,.0f}")

u_stat4, u_p4 = mannwhitneyu(first_repeat, first_onetime, alternative="two-sided")
print(f"  Mann-Whitney p = {u_p4:.6f}")
if u_p4 < 0.05:
    print(f"  结论: 首单金额已能显著区分复购 vs 单次客户 → 早期信号!")
else:
    print(f"  结论: 首单金额本身不足区分 → 需要结合其他特征")


# =============================================================================
# 完成
# =============================================================================
print(f"\n{'=' * 70}")
print(f"  Phase 4 统计检验完成")
print(f"  已使用的检验方法: Kruskal-Wallis / Pairwise M-W U (Bonferroni) / 卡方 / Mann-Whitney U")
print(f"  下一步: python scripts/05_visual_report.py")
print(f"{'=' * 70}")
