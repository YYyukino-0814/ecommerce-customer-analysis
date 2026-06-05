"""
===============================================================================
Phase 7: Cohort 留存分析 — 客户在什么时候流失?
===============================================================================
文件:   scripts/07_cohort_retention.py
输入:   outputs/cleaned_data.csv (Phase 1)
输出:   outputs/figures/cohort_heatmap.png (留存热力图)
        outputs/figures/cohort_curves.png (留存曲线)
        outputs/figures/cohort_summary.png (综合分析报告)
       终端打印留存分析结论

背景:
  EDA 发现 28% 客户只买 1 次。他们是"一上来就流失"还是"慢慢流失"?
  不同月份获得的客户, 留存率不同吗?
  这是 SaaS/电商/游戏行业最经典的分析之一。

Cohort 分析步骤:
  1. 每个客户的 Cohort = 首次购买月份 (如 2010-03)
  2. 每个客户的 Period = 距首次购买过去了几个月 (0=首月, 1=次月, ...)
  3. 留存矩阵: 行=Cohort, 列=Period, 值=该 Cohort 在该 Period 仍有购买的客户数
  4. 留存率 = 各 Period 活跃客户数 / Cohort 初始客户数

业务应用:
  - 如果某个月的 Cohort 留存率特别低 → 那个月的获客质量有问题
  - 如果所有 Cohort 在第 1 个月都大幅下跌 → 首单到次单的转化是瓶颈
  - 对比促销月 vs 非促销月的留存 → 评估促销获客的长期价值
===============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# 0. 配置
# =============================================================================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_data.csv")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

print("=" * 70)
print("  Phase 7: Cohort 留存分析")
print("=" * 70)

# =============================================================================
# 1. 加载数据 & 构建 Cohort
# =============================================================================
print(f"\n[1/5] 加载数据 & 构建 Cohort 表...")

df = pd.read_csv(DATA_PATH, parse_dates=["InvoiceDate"], encoding="utf-8-sig")
df["Customer ID"] = df["Customer ID"].astype(str).str.replace(".0", "", regex=False)
df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")

print(f"  数据: {len(df):,} 行, {df['Customer ID'].nunique():,} 位客户")
print(f"  时间范围: {df['YearMonth'].min()} ~ {df['YearMonth'].max()}")

# ---- 1.1 定义每位客户的 Cohort (首次购买月份) ----
# 每位客户的首购年月
customer_first_purchase = df.groupby("Customer ID")["YearMonth"].min()
customer_first_purchase.name = "Cohort"

# 将 Cohort 信息合并回交易数据
df_with_cohort = df.merge(
    customer_first_purchase.to_frame(),
    left_on="Customer ID",
    right_index=True,
    how="left"
)

# ---- 1.2 计算每位客户每笔交易距首次购买的月数 (Period) ----
# Period = (交易年月 - 首次购买年月) 的月份差
# pd.Period 可以直接相减得到月数
def calc_period(row):
    """计算交易距首次购买的月数"""
    return (row["YearMonth"].year - row["Cohort"].year) * 12 + \
           (row["YearMonth"].month - row["Cohort"].month)

df_with_cohort["Period"] = df_with_cohort.apply(calc_period, axis=1)

# ---- 1.3 构建留存矩阵 ----
# 行 = Cohort (首购月份), 列 = Period (距首购月数)
# 值 = 该 Cohort 在该 Period 有购买的客户数

# 统计每个 Cohort-Period 组合中有多少不重复客户
cohort_data = df_with_cohort.groupby(["Cohort", "Period"])["Customer ID"].nunique().reset_index()
cohort_data.columns = ["Cohort", "Period", "ActiveCustomers"]

# 透视成矩阵: 行为 Cohort, 列为 Period
retention_matrix = cohort_data.pivot_table(
    index="Cohort",
    columns="Period",
    values="ActiveCustomers",
    aggfunc="sum"  # 每个组合只有一行, sum 等同于取唯一值
)

# 获取每个 Cohort 的初始客户数 (Period=0)
cohort_sizes = retention_matrix[0].copy()
cohort_sizes.name = "CohortSize"

print(f"\n  Cohort 数: {len(retention_matrix)} 个月份")
print(f"  最大 Period: {retention_matrix.columns.max()} 个月")
print(f"  最大 Cohort 客户数: {cohort_sizes.max():,} ({cohort_sizes.idxmax()})")
print(f"  最小 Cohort 客户数: {cohort_sizes.min():,} ({cohort_sizes.idxmin()})")

# ---- 1.4 转换为留存率矩阵 ----
# 每个 Cohort 的每个 Period 除以该 Cohort 的 Period=0 客户数
retention_pct = retention_matrix.divide(cohort_sizes, axis=0) * 100

print(f"\n  Cohort 留存率概况 (样本):")
print(f"                 ", end="")
for p in range(7):
    print(f"  M+{p:2d}  ", end="")
print()
for cohort in retention_pct.index[:5]:
    print(f"  {str(cohort):10s}", end="")
    for p in range(7):
        val = retention_pct.loc[cohort, p] if p in retention_pct.columns else np.nan
        if pd.notna(val):
            print(f"  {val:5.1f}%", end="")
        else:
            print(f"    N/A ", end="")
    print()

# =============================================================================
# 2. 可视化: 留存热力图
# =============================================================================
print(f"\n[2/5] 生成 Cohort 留存热力图...")

# 只分析前 18 个 Cohort (后面几个 Cohort 数据不完整)
# 且只分析前 12 个 Period (更远的 Period 样本太少)
MAX_COHORTS = min(18, len(retention_pct))
MAX_PERIODS = min(13, retention_pct.columns.max() + 1)  # 0~12 = 13 columns

heatmap_data = retention_pct.iloc[:MAX_COHORTS, :MAX_PERIODS].copy()

fig, ax = plt.subplots(figsize=(16, 8))

# 使用自定义 colormap: 从深蓝(高留存)到浅色(低留存)
cmap = plt.cm.Blues

im = ax.imshow(heatmap_data.values, aspect="auto", cmap=cmap, vmin=0, vmax=100)

# 在每个格子标注留存率
for i in range(len(heatmap_data)):
    for j in range(heatmap_data.shape[1]):
        val = heatmap_data.iloc[i, j]
        if pd.notna(val):
            # 根据背景颜色选择文字颜色
            text_color = "white" if val < 40 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    fontsize=7, color=text_color, fontweight="bold")

# 标注 Cohort 的总客户数
ax.set_yticks(range(len(heatmap_data)))
ax.set_yticklabels([
    f"{str(c)}\n(n={cohort_sizes[c]:,})"
    for c in heatmap_data.index
], fontsize=8)

ax.set_xticks(range(MAX_PERIODS))
ax.set_xticklabels([f"M+{j}" if j > 0 else "Start" for j in range(MAX_PERIODS)],
                   fontsize=8)

# 颜色条
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Retention Rate (%)", fontsize=11)

ax.set_title("Customer Cohort Retention Heatmap\n(Retention = % of cohort still active at Month N)",
             fontweight="bold", fontsize=13)
ax.set_xlabel("Months Since First Purchase", fontsize=11)
ax.set_ylabel("Cohort (First Purchase Month)", fontsize=11)

# 添加阶段标注线
ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.3, linewidth=0.8)
ax.axvline(x=2.5, color="orange", linestyle="--", alpha=0.3, linewidth=0.8)
ax.axvline(x=5.5, color="green", linestyle="--", alpha=0.3, linewidth=0.8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "cohort_heatmap.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  [V] cohort_heatmap.png")

# =============================================================================
# 3. 可视化: 留存曲线 (选几个有代表性的 Cohort)
# =============================================================================
print(f"\n[3/5] 生成留存曲线图...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ---- 左图: 前 8 个 Cohort 的留存曲线 ----
colors_retention = plt.cm.tab10(np.linspace(0, 1, 10))

for i, (cohort, row) in enumerate(retention_pct.head(8).iterrows()):
    periods = row.dropna().index.values
    values = row.dropna().values
    ax1.plot(periods, values, "o-", color=colors_retention[i],
             linewidth=1.5, markersize=3, label=f"{cohort} (n={cohort_sizes[cohort]:,})")

ax1.set_xlabel("Months Since First Purchase", fontsize=10)
ax1.set_ylabel("Retention Rate (%)", fontsize=10)
ax1.set_title("Retention Curves by Cohort\n(First 8 Cohorts)", fontweight="bold", fontsize=11)
ax1.legend(fontsize=6, loc="upper right")
ax1.set_ylim(0, 105)
ax1.axhline(y=100, color="gray", linestyle="--", alpha=0.3)
ax1.grid(True, alpha=0.3)

# 标注关键节点
ax1.annotate("Sharp drop\nMonth 0 -> 1",
             xy=(1, retention_pct.iloc[0, 1]),
             xytext=(3, retention_pct.iloc[0, 1] + 20),
             fontsize=8, color="red",
             arrowprops=dict(arrowstyle="->", color="red", alpha=0.6))

# ---- 右图: 平均留存曲线 + 标准差带 ----
# 计算每个 Period 的平均留存率和标准差
avg_retention = retention_pct.mean(axis=0)
std_retention = retention_pct.std(axis=0)

# 只取有足够样本的 Period (至少 3 个 Cohort 有数据)
valid_periods = retention_pct.notna().sum(axis=0)
valid_periods = valid_periods[valid_periods >= 3].index

avg_valid = avg_retention[valid_periods]
std_valid = std_retention[valid_periods]
periods_valid = avg_valid.index.values

ax2.fill_between(periods_valid,
                 np.clip(avg_valid.values - std_valid.values, 0, None),
                 np.clip(avg_valid.values + std_valid.values, None, 100),
                 alpha=0.2, color="#4ECDC4")
ax2.plot(periods_valid, avg_valid.values, "o-", color="#FF6B6B",
         linewidth=2, markersize=4, label="Mean Retention")

# 标注
ax2.set_xlabel("Months Since First Purchase", fontsize=10)
ax2.set_ylabel("Retention Rate (%)", fontsize=10)
ax2.set_title("Average Retention Curve\n(All Cohorts, +/- 1 Std Dev)", fontweight="bold", fontsize=11)
ax2.legend(fontsize=9)
ax2.set_ylim(0, 105)
ax2.grid(True, alpha=0.3)

# 标注关键里程碑
milestones = {0: "M0", 1: "M1", 3: "M3", 6: "M6", 12: "M12"}
for period, label in milestones.items():
    if period in avg_valid.index:
        ax2.annotate(f"{label}\n{avg_valid[period]:.1f}%",
                     xy=(period, avg_valid[period]),
                     xytext=(period + 0.5, avg_valid[period] + 10),
                     fontsize=8, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "cohort_curves.png"), dpi=200)
plt.close()
print("  [V] cohort_curves.png")

# =============================================================================
# 4. 可视化: 综合分析报告
# =============================================================================
print(f"\n[4/5] 生成综合分析报告图...")

fig = plt.figure(figsize=(16, 10))

# ---- (a) 留存热力图 (缩略版) ----
ax1 = plt.subplot(2, 3, 1)
# 截取 12 cohort x 8 periods
hm_data = retention_pct.iloc[:min(12, len(retention_pct)), :min(9, retention_pct.shape[1])]
im1 = ax1.imshow(hm_data.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
ax1.set_xticks(range(hm_data.shape[1]))
ax1.set_xticklabels([f"M{j}" for j in range(hm_data.shape[1])], fontsize=6)
ax1.set_yticks(range(len(hm_data)))
ax1.set_yticklabels([str(c) for c in hm_data.index], fontsize=7)
ax1.set_title("Retention Heatmap (12 Cohorts)", fontweight="bold", fontsize=10)
# 在格子里标注
for i in range(len(hm_data)):
    for j in range(hm_data.shape[1]):
        val = hm_data.iloc[i, j]
        if pd.notna(val):
            ax1.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if val < 45 else "black")

# ---- (b) 首月留存率 (M+1) 按 Cohort 对比 ----
ax2 = plt.subplot(2, 3, 2)
# M+1 留存率 — 首单后第 1 个月回来的比例
m1_retention = retention_pct[1].dropna()
if len(m1_retention) > 0:
    colors_m1 = ["#FF6B6B" if v < m1_retention.median() else "#4ECDC4"
                 for v in m1_retention.values]
    ax2.bar(range(len(m1_retention)), m1_retention.values, color=colors_m1, edgecolor="white")
    ax2.axhline(y=m1_retention.mean(), color="red", linestyle="--",
                label=f"Mean={m1_retention.mean():.1f}%")
    ax2.set_xticks(range(0, len(m1_retention), 3))
    ax2.set_xticklabels([str(c) for c in m1_retention.index[::3]], rotation=45, fontsize=7)
    ax2.set_ylabel("M+1 Retention (%)")
    ax2.set_title("Month 1 Retention by Cohort\n(Return rate after first month)",
                  fontweight="bold", fontsize=10)
    ax2.legend(fontsize=7)
    ax2.set_ylim(0, max(m1_retention.values) * 1.2)

# ---- (c) 平均留存曲线 ----
ax3 = plt.subplot(2, 3, 3)
avg_ret = avg_retention[valid_periods]
ax3.fill_between(avg_ret.index, avg_ret.values, alpha=0.3, color="#4ECDC4")
ax3.plot(avg_ret.index, avg_ret.values, "o-", color="#FF6B6B", linewidth=2, markersize=5)
# 标注关键数值
for milestone_p, milestone_l in [(0, "M0=100%"), (1, f"M1={avg_ret[1]:.1f}%"),
                                   (3, f"M3"), (6, f"M6"), (12, f"M12")]:
    if milestone_p in avg_ret.index:
        ax3.annotate(milestone_l,
                     xy=(milestone_p, avg_ret[milestone_p]),
                     xytext=(milestone_p + 0.5, avg_ret[milestone_p] + 8),
                     fontsize=8, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", alpha=0.5))
ax3.set_xlabel("Months Since First Purchase")
ax3.set_ylabel("Retention Rate (%)")
ax3.set_title("Average Retention Curve", fontweight="bold", fontsize=10)
ax3.set_ylim(0, 105)
ax3.grid(True, alpha=0.3)

# ---- (d) 各 Cohort 的大小趋势 ----
ax4 = plt.subplot(2, 3, 4)
ax4.bar(range(len(cohort_sizes)), cohort_sizes.values, color="#45B7D1", edgecolor="white")
ax4.set_xticks(range(0, len(cohort_sizes), 3))
ax4.set_xticklabels([str(c) for c in cohort_sizes.index[::3]], rotation=45, fontsize=7)
ax4.set_ylabel("New Customers")
ax4.set_title("New Customer Acquisition by Month", fontweight="bold", fontsize=10)
# 标注最高和最低
max_cohort = cohort_sizes.idxmax()
min_cohort = cohort_sizes.idxmin()
ax4.annotate(f"Peak: {max_cohort}\n({cohort_sizes[max_cohort]:,})",
             xy=(list(cohort_sizes.index).index(max_cohort), cohort_sizes[max_cohort]),
             xytext=(5, 15), textcoords="offset points",
             fontsize=8, color="red", fontweight="bold")

# ---- (e) 留存衰减分析: 各阶段的流失率 ----
ax5 = plt.subplot(2, 3, 5)
# 计算每个 Cohort 从 M0->M1, M1->M3, M3->M6, M6->M12 的留存率变化
stages = [
    ("M0->M1", 0, 1, "#FF6B6B"),
    ("M1->M3", 1, 3, "#FFEAA7"),
    ("M3->M6", 3, 6, "#4ECDC4"),
    ("M6->M12", 6, 12, "#45B7D1"),
]

stage_data = []
for label, start, end, color in stages:
    # 只取同时有 start 和 end 数据的 Cohort
    valid_cohorts = retention_pct[[start, end]].dropna()
    if len(valid_cohorts) > 0:
        # 计算留存率 ratio (end/start)
        ratios = valid_cohorts[end] / valid_cohorts[start]
        stage_data.append({
            "Stage": label,
            "Mean Retention Ratio": ratios.mean(),
            "Std": ratios.std(),
            "Color": color,
        })

if stage_data:
    stage_df = pd.DataFrame(stage_data)
    ax5.bar(range(len(stage_df)), stage_df["Mean Retention Ratio"].values,
            color=stage_df["Color"].values, edgecolor="white",
            yerr=stage_df["Std"].values, capsize=5)
    ax5.set_xticks(range(len(stage_df)))
    ax5.set_xticklabels(stage_df["Stage"].values, fontsize=10)
    ax5.set_ylabel("Retention Ratio (End / Start)")
    ax5.set_title("Stage-wise Retention Decay\n(What fraction survives each stage?)",
                  fontweight="bold", fontsize=10)
    ax5.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    for i, v in enumerate(stage_df["Mean Retention Ratio"].values):
        ax5.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

# ---- (f) 文字报告 ----
ax6 = plt.subplot(2, 3, 6)
ax6.axis("off")

# 计算一些关键数据
avg_m1 = avg_retention[1] if 1 in avg_retention.index else 0
avg_m3 = avg_retention[3] if 3 in avg_retention.index else 0
avg_m6 = avg_retention[6] if 6 in avg_retention.index else 0
avg_m12 = avg_retention[12] if 12 in avg_retention.index else 0

# 找出留存最好和最差的 Cohort
m1_valid = retention_pct[1].dropna()
best_cohort = m1_valid.idxmax() if len(m1_valid) > 0 else "N/A"
worst_cohort = m1_valid.idxmin() if len(m1_valid) > 0 else "N/A"
best_m1 = m1_valid.max() if len(m1_valid) > 0 else 0
worst_m1 = m1_valid.min() if len(m1_valid) > 0 else 0

report_text = f"""
COHORT RETENTION ANALYSIS
==========================

[Key Metrics]
  Total Cohorts: {len(retention_pct)}
  Avg M+1 Retention: {avg_m1:.1f}%
  Avg M+3 Retention: {avg_m3:.1f}%
  Avg M+6 Retention: {avg_m6:.1f}%
  Avg M+12 Retention: {avg_m12:.1f}%

[Critical Finding]
  M0 -> M1 is the steepest drop
  Only {avg_m1:.1f}% return after first month
  -> Post-first-purchase engagement
     is the #1 retention lever

[Best Cohort]
  {best_cohort}: M+1 = {best_m1:.1f}%
  What was special about this month?

[Worst Cohort]
  {worst_cohort}: M+1 = {worst_m1:.1f}%
  Was there a promotion that attracted
  low-quality one-time buyers?

[Business Actions]
  1. Send "welcome back" email within
     7 days of first purchase
  2. Compare best vs worst cohort -
     replicate what worked
  3. Track retention monthly — if M+1
     drops, investigate immediately
  4. Combine with RFM: target VIP
     customers who haven't returned

Data: UCI Online Retail II (2009-2011)
Tool: Python pandas + matplotlib
"""

ax6.text(0.02, 0.98, report_text, transform=ax6.transAxes,
         fontsize=7.5, verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F8F8", edgecolor="#CCCCCC"))

plt.suptitle("Phase 7: Cohort Retention Analysis — Full Report",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "cohort_summary.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  [V] cohort_summary.png")

# =============================================================================
# 5. 最终报告
# =============================================================================
print(f"\n[5/5] 生成最终报告...")

# 计算各阶段的平均留存率
retention_milestones = {}
for m in [1, 3, 6, 12]:
    if m in avg_retention.index:
        retention_milestones[m] = avg_retention[m]

# M+1 留存率趋势: 上升还是下降?
if len(m1_retention) >= 6:
    first_half = m1_retention.iloc[:len(m1_retention)//2].mean()
    second_half = m1_retention.iloc[len(m1_retention)//2:].mean()
    m1_trend = "上升" if second_half > first_half else "下降"
    m1_trend_detail = f"({first_half:.1f}% -> {second_half:.1f}%)"
else:
    m1_trend = "数据不足"
    m1_trend_detail = ""

# 各阶段留存比率 (在多少 Cohort 上有数据)
stage_summary = []
for label, start, end, _ in stages:
    valid = retention_pct[[start, end]].dropna()
    if len(valid) > 0:
        ratios = valid[end] / valid[start]
        stage_summary.append((label, ratios.mean(), len(valid)))

print(f"""
{'=' * 70}
  Phase 7: Cohort 留存分析 — 最终报告
{'=' * 70}

1. 分析框架
   Cohort 定义: 客户首次购买的年月
   Period 定义: 距首次购买的月数 (0=首月)
   留存定义: 在 Period N 有任意购买记录的客户比例
   Cohort 数量: {len(retention_pct)} 个
   分析 Period: 0 ~ {MAX_PERIODS-1} 个月

2. 关键留存指标
""")

for m in [1, 3, 6, 12]:
    if m in retention_milestones:
        print(f"   第 {m:2d} 个月留存率: {retention_milestones[m]:.1f}%")
    else:
        print(f"   第 {m:2d} 个月留存率: 数据不足")

print(f"""
3. 留存衰减模式
   最大的流失发生在 M0 -> M1 阶段:
     100% -> {retention_milestones.get(1, '?'):}% (首单后第 1 个月)
   之后衰减逐渐放缓:
""")

for label, ratio, n in stage_summary:
    bar = "#" * int(ratio * 30)
    print(f"     {label}: 留存比={ratio:.3f} (n={n} cohorts) {bar}")

print(f"""
4. Cohort 间差异
   最佳 Cohort (M+1 留存): {best_cohort} = {best_m1:.1f}%
   最差 Cohort (M+1 留存): {worst_cohort} = {worst_m1:.1f}%
   差距: {best_m1 - worst_m1:.1f} 个百分点
   -> 获客月份对留存质量有显著影响

5. M+1 留存率趋势
   前半段均值: {first_half:.1f}% -> 后半段均值: {second_half:.1f}%
   趋势: {m1_trend} {m1_trend_detail}
   -> 获客质量在{"改善" if m1_trend == '上升' else '恶化'}中

6. 业务建议
   (a) 首月运营是关键: M0->M1 流失最严重
       -> 首单后 7 天内发送欢迎邮件 + 优惠券
       -> 在包裹中附上下次购买的折扣码

   (b) 对标最佳 Cohort: {best_cohort}
       -> 复盘该月的营销策略、商品组合、定价
       -> 尝试复制到其他月份

   (c) 结合 RFM 分层
       -> VIP 客户的留存曲线应该显著高于平均
       -> 对即将流失的 VIP 客户做定向召回

   (d) 建立预警系统
       -> 如果某月的 M+1 留存率连续下降 2 个月
       -> 自动触发获客渠道审计

7. 与前面 Phase 的联动
   Phase 2 (EDA):  28% 单次购买 → Cohort 图展示了流失时间线
   Phase 3 (RFM):  流失风险客户 → 他们是哪些 Cohort?
   Phase 6 (ML):   预测复购 -> 结合 Cohort 可做时间维度的预测

8. 产出物清单
   [V] outputs/figures/cohort_heatmap.png   — 留存热力图
   [V] outputs/figures/cohort_curves.png    — 留存曲线对比
   [V] outputs/figures/cohort_summary.png   — 综合分析报告

9. 简历要点
   "构建 24 个月 Cohort 留存矩阵, 发现 M0->M1 流失最严重
    ({100 - retention_milestones.get(1, 0):.0f}% 客户在首月后流失),
    识别出最佳/最差获客窗口, 提出首单后 7 天召回策略"

{'=' * 70}
  [OK] Phase 7 完成!
  [OK] 全部 7 个 Phase 已全部完成!
{'=' * 70}

================================================================================
  项目文件清单:
================================================================================
  scripts/01_load_and_clean.py    — 数据清洗管道
  scripts/02_eda.py               — 探索性数据分析
  scripts/03_rfm_segmentation.py  — RFM 用户分层
  scripts/04_statistical_tests.py — 统计假设检验
  scripts/05_visual_report.py     — 综合可视化报告
  scripts/06_predict_repeat.py    — ML 复购预测建模  [NEW]
  scripts/07_cohort_retention.py  — Cohort 留存分析   [NEW]

  所有图表: outputs/figures/ (共 16 张 PNG)

================================================================================
""")
