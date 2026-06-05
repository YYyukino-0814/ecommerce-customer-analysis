"""
===============================================================================
Phase 3: RFM 用户分层
===============================================================================
文件:   scripts/03_rfm_segmentation.py
输入:   outputs/cleaned_data.csv (Phase 1 输出)
输出:   outputs/rfm_segments.csv (每位客户的 RFM 分数与分层)
        outputs/figures/rfm_*.png (RFM 相关图表)

RFM 模型是最经典的客户价值评估框架：
  R (Recency)  = 最后一次购买距今天多久 (越小 = 越活跃)
  F (Frequency)= 在分析期间买了几次      (越多 = 越忠诚)
  M (Monetary) = 总共花了多少钱          (越多 = 越有价值)

每个维度打 1-5 分 → 总分 3-15 → 分为 4 个层级
===============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

# =============================================================================
# 0. 配置
# =============================================================================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_data.csv")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# =============================================================================
# 1. 加载数据 & 按客户聚合 RFM
# =============================================================================
print("=" * 70)
print("  Phase 3: RFM 用户分层")
print("=" * 70)

df = pd.read_csv(DATA_PATH, parse_dates=["InvoiceDate"], encoding="utf-8-sig")
# 确保 Customer ID 是字符串 (避免被当成数字)
df["Customer ID"] = df["Customer ID"].astype(str)

print(f"\n[1/5] 按 Customer ID 聚合 RFM 指标...")

# ---- 确定参考日期: 数据集中最后一天 + 1 天 ----
# 这样 R = 0 (当天买的客户) 到 R = 最大值 (很久没来的客户)
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
print(f"  参考日期 (分析截止日): {reference_date.strftime('%Y-%m-%d')}")

# ---- 按客户聚合 ----
rfm = df.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    # 每个客户的最后一次购买距离参考日期的天数

    Frequency=("Invoice", "nunique"),
    # 每个客户有多少张不同的订单 (去重 Invoice)

    Monetary=("TotalAmount", "sum"),
    # 每个客户总共花了多少钱
)

print(f"  可分层客户数: {len(rfm):,}")
print(f"  粗略统计:")
print(f"    R (天): 均值={rfm['Recency'].mean():.0f}, 中位={rfm['Recency'].median():.0f}, 范围=[{rfm['Recency'].min()},{rfm['Recency'].max()}]")
print(f"    F (次): 均值={rfm['Frequency'].mean():.1f}, 中位={rfm['Frequency'].median():.0f}, 范围=[{rfm['Frequency'].min()},{rfm['Frequency'].max()}]")
print(f"    M (GBP): 均值={rfm['Monetary'].mean():.0f}, 中位={rfm['Monetary'].median():.0f}, 范围=[{rfm['Monetary'].min():.0f},{rfm['Monetary'].max():.0f}]")


# =============================================================================
# 2. 给 R、F、M 分别打分 (1-5)
# =============================================================================
print(f"\n[2/5] 为每个维度打 1-5 分...")

# 打分策略: 用 pd.qcut 按 20%/40%/60%/80% 分位数切成 5 段
#   - R: 天数越少 = 分数越高 (labels=[5,4,3,2,1])
#   - F: 次数越多 = 分数越高 (labels=[1,2,3,4,5])
#   - M: 金额越多 = 分数越高 (labels=[1,2,3,4,5])

# duplicates="drop" 是必须的！因为 R 或者 F 可能有大量并列值 (如很多人只买1次)
# 导致分位边界相同 → qcut 报错。这里用 rank(method="first") 预处理，打破平局

def safe_qcut(series, ascending_labels):
    """
    用 rank 打破平局后做 5 段分位打分。
    ascending_labels: True → 值越大分越高 (用于 F 和 M)
                     False → 值越小分越高 (用于 R)
    """
    # rank(method="first"): 确保每个值都有唯一排名，打破分位重叠
    ranked = series.rank(method="first")
    try:
        if ascending_labels:
            labels = [1, 2, 3, 4, 5]
            result = pd.qcut(ranked, q=5, labels=labels)
        else:
            labels = [5, 4, 3, 2, 1]
            result = pd.qcut(ranked, q=5, labels=labels)
        return result.astype(int)
    except ValueError:
        # 如果某些值占比超过 20%，qcut 仍然会失败
        # 此时改用 cut (等距分段)，牺牲均匀性保证不出错
        if ascending_labels:
            result = pd.cut(ranked, bins=5, labels=[1, 2, 3, 4, 5])
        else:
            result = pd.cut(ranked, bins=5, labels=[5, 4, 3, 2, 1])
        return result.astype(int)


rfm["R_Score"] = safe_qcut(rfm["Recency"], ascending_labels=False)
rfm["F_Score"] = safe_qcut(rfm["Frequency"], ascending_labels=True)
rfm["M_Score"] = safe_qcut(rfm["Monetary"], ascending_labels=True)

# ---- 计算 RFM 总分 ----
rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

print(f"  RFM 总分分布:")
for score in range(3, 16):
    count = (rfm["RFM_Score"] == score).sum()
    if count > 0:
        bar = "#" * (count // 20)
        print(f"    {score:2d} 分: {count:>5,} 人 {bar}")


# =============================================================================
# 3. 用户分层命名
# =============================================================================
print(f"\n[3/5] 为客户打标签分层...")

# 分层阈值: 根据 RFM_Score 划分 4 个层级
# 这个阈值可以调整，此处用常见的四分法
def segment_label(score):
    if score >= 12:
        return "高价值客户 (VIP)"
    elif score >= 9:
        return "潜力客户"
    elif score >= 6:
        return "一般客户"
    else:
        return "流失风险客户"

rfm["Segment"] = rfm["RFM_Score"].apply(segment_label)

# ---- 层级排序 (从高到低) ----
segment_order = ["高价值客户 (VIP)", "潜力客户", "一般客户", "流失风险客户"]
seg_counts = rfm["Segment"].value_counts()
seg_pcts = (seg_counts / len(rfm) * 100).round(1)

print(f"\n  各层级客户分布:")
for seg in segment_order:
    cnt = seg_counts.get(seg, 0)
    pct = seg_pcts.get(seg, 0)
    print(f"    {seg:18s}: {cnt:>6,} 人 ({pct:>5.1f}%)")

# ---- 每层的平均 R, F, M ----
print(f"\n  各层级 RFM 均值:")
seg_stats = rfm.groupby("Segment").agg(
    avg_R=("Recency", "mean"),
    avg_F=("Frequency", "mean"),
    avg_M=("Monetary", "mean"),
    total_M=("Monetary", "sum"),
).reindex(segment_order)

for seg in segment_order:
    row = seg_stats.loc[seg]
    print(f"    {seg:18s}: R avg={row['avg_R']:>6.0f}天 | "
          f"F avg={row['avg_F']:>6.1f}次 | "
          f"M avg=GBP {row['avg_M']:>8,.0f} | "
          f"total_M=GBP {row['total_M']:>10,.0f}")


# =============================================================================
# 4. 可视化
# =============================================================================
print(f"\n[4/5] 生成 RFM 可视化...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# ---- (a) 各层级客户数饼图 ----
pie_counts = [seg_counts.get(s, 0) for s in segment_order]
pie_colors = ["#FF6B6B", "#FFEAA7", "#4ECDC4", "#A0A0A0"]
axes[0,0].pie(pie_counts, labels=segment_order, autopct="%1.1f%%",
              colors=pie_colors, startangle=90,
              explode=(0.05, 0.02, 0.02, 0))
axes[0,0].set_title("客户分层占比", fontweight="bold")

# ---- (b) 各层级销售额贡献占比 ----
rev_shares = [seg_stats.loc[s, "total_M"] for s in segment_order]
axes[0,1].pie(rev_shares, labels=segment_order, autopct="%1.1f%%",
              colors=pie_colors, startangle=90,
              explode=(0.05, 0.02, 0.02, 0))
axes[0,1].set_title("各层级销售额贡献占比", fontweight="bold")

# ---- (c) 各层平均 R/F/M 分组柱状图 ----
x = np.arange(len(segment_order))
width = 0.25

# 对 R 做归一化处理 (除以最大值), 便于在同一张图上对比
r_norm = [seg_stats.loc[s, "avg_R"] / seg_stats["avg_R"].max() * 5 for s in segment_order]
f_norm = [seg_stats.loc[s, "avg_F"] / seg_stats["avg_F"].max() * 5 for s in segment_order]
m_norm = [seg_stats.loc[s, "avg_M"] / seg_stats["avg_M"].max() * 5 for s in segment_order]

axes[1,0].bar(x - width, r_norm, width, label="R (活跃度)", color="#FF6B6B")
axes[1,0].bar(x, f_norm, width, label="F (忠诚度)", color="#4ECDC4")
axes[1,0].bar(x + width, m_norm, width, label="M (价值度)", color="#45B7D1")
axes[1,0].set_xticks(x)
axes[1,0].set_xticklabels(segment_order, fontsize=9)
axes[1,0].set_title("各层级 R/F/M 对比 (归一化后)", fontweight="bold")
axes[1,0].legend(fontsize=8)

# ---- (d) RFM_Score 分布直方图 ----
axes[1,1].hist(rfm["RFM_Score"], bins=range(3, 17), color="#96CEB4",
               edgecolor="white", align="left", alpha=0.8)
axes[1,1].axvline(rfm["RFM_Score"].median(), color="red", linestyle="--",
                  label=f"中位={rfm['RFM_Score'].median():.0f}")
axes[1,1].set_xlabel("RFM 总分")
axes[1,1].set_ylabel("客户数")
axes[1,1].set_title("RFM 总分分布", fontweight="bold")
axes[1,1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "rfm_segmentation.png"), dpi=150)
plt.close()
print("  [V] rfm_segmentation.png")

# ---- 额外: R vs F 散点图 (看活跃度与忠诚度的关系) ----
fig, ax = plt.subplots(figsize=(8, 6))
seg_colors_map = {
    "高价值客户 (VIP)": "#FF6B6B",
    "潜力客户": "#FFEAA7",
    "一般客户": "#4ECDC4",
    "流失风险客户": "#A0A0A0",
}
for seg in segment_order:
    subset = rfm[rfm["Segment"] == seg]
    ax.scatter(subset["Recency"], subset["Frequency"],
               c=seg_colors_map[seg], label=seg, alpha=0.5, edgecolors="white", s=30)

ax.set_xlabel("R: 距上次购买天数")
ax.set_ylabel("F: 购买次数")
ax.set_title("R vs F 散点图 (颜色=分层)", fontweight="bold")
ax.legend(fontsize=8)
# 用 log 刻度处理 F 的极端值
ax.set_yscale("log")
ax.set_ylabel("F: 购买次数 (log scale)")

# 画两条参考线
ax.axhline(2, color="gray", linestyle=":", alpha=0.5, label="F=2 (复购线)")
r_median = rfm["Recency"].median()
ax.axvline(r_median, color="gray", linestyle=":", alpha=0.5,
           label=f"R 中位={r_median:.0f}天")
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "rfm_scatter.png"), dpi=150)
plt.close()
print("  [V] rfm_scatter.png")


# =============================================================================
# 5. 保存结果 & 产出业务洞察
# =============================================================================
print(f"\n[5/5] 保存分层结果...")

output_path = os.path.join(BASE_DIR, "outputs", "rfm_segments.csv")
rfm.to_csv(output_path, encoding="utf-8-sig")
print(f"  [V] RFM 分层结果已保存 -> outputs/rfm_segments.csv")

# ---- 业务洞察 ----
vip_pct = seg_pcts.get("高价值客户 (VIP)", 0)
at_risk_pct = seg_pcts.get("流失风险客户", 0)
vip_rev_share = (rev_shares[0] / sum(rev_shares) * 100) if rev_shares else 0
one_time_pct = (rfm["Frequency"] == 1).mean() * 100  # 动态计算单次购买客户占比

print(f"\n{'=' * 70}")
print(f"  Phase 3 关键业务发现")
print(f"{'=' * 70}")
print(f"""
  1. 高价值客户 (VIP) 占 {vip_pct:.1f}% 的人数，但贡献了 {vip_rev_share:.1f}% 的营收
     → 如果能提升 VIP 留存率 5%，对营收的影响巨大

  2. 流失风险客户占 {at_risk_pct:.1f}% — 他们是"即将流失"的人群
     → 可以针对性地发优惠券/促销邮件做召回

  3. 从 R vs F 图可以看出:
     - 左下角 (R大 / F小) = 流失区
     - 右上角 (R小 / F大) = 核心用户
     → 重点监控"从核心区滑向流失区"的客户

  4. {one_time_pct:.1f}% 的客户只买了 1 次
     → RFM 角度: 这些人的 F_Score=1, 自动掉入"流失风险"
     → 建议拉出"首次购买金额高但只买1次"的客户，针对性做复购引导
""")

print(f"  下一步: python scripts/04_statistical_tests.py")
print(f"{'=' * 70}")
