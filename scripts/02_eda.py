"""
===============================================================================
Phase 2: 探索性数据分析 (EDA — Exploratory Data Analysis)
===============================================================================
文件:   scripts/02_eda.py
输入:   outputs/cleaned_data.csv (Phase 1 的输出)
输出:   outputs/figures/ (所有图表)
       终端打印核心发现

流程概述:
  2.1 整体概览 —— 关键指标汇总
  2.2 时间维度 —— 月度趋势、周内分布、日内分布
  2.3 国家维度 —— Top 国家排名、各国客单价对比
  2.4 商品维度 —— 畅销商品、品类效率
  2.5 用户维度 —— 消费频次分布、客单价分布

设计原则:
  - 每张图都标注"业务含义"，不只是画图
  - 每段分析后配一句"一句话发现"(key takeaway)
===============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接保存 PNG
import matplotlib.pyplot as plt
import os

# =============================================================================
# 0. 配置
# =============================================================================
# 中文字体: Windows 用 SimHei，没有就回退到系统默认
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True          # 显示网格
plt.rcParams["grid.alpha"] = 0.3         # 网格透明度
plt.rcParams["axes.facecolor"] = "#F8F8F8"  # 浅灰背景

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_data.csv")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# =============================================================================
# 1. 加载数据 & 整体概览
# =============================================================================
print("=" * 70)
print("  Phase 2: 探索性数据分析 (EDA)")
print("=" * 70)

df = pd.read_csv(DATA_PATH, parse_dates=["InvoiceDate"], encoding="utf-8-sig")
# YearMonth 是 Phase 1 保存的字符串，读回来要做成 period
df["YearMonth"] = pd.PeriodIndex(df["InvoiceDate"].dt.to_period("M"))

print(f"\n[加载] 清洗后数据: {len(df):,} 行, {df['Customer ID'].nunique():,} 位客户")

# ---- 2.1 整体概览 ----
print(f"\n{'─' * 50}")
print(f"  2.1 整体概览 —— 关键指标")
print(f"{'─' * 50}")

total_orders = df["Invoice"].nunique()         # 去重的订单号数
total_customers = df["Customer ID"].nunique()  # 去重的客户数
total_revenue = df["TotalAmount"].sum()         # 总销售额
avg_order_value = total_revenue / total_orders  # 平均每单金额
median_order_value = df.groupby("Invoice")["TotalAmount"].sum().median()  # 中位每单金额

# 每个客户买的商品品类数
products_per_customer = df.groupby("Customer ID")["StockCode"].nunique()
avg_products = products_per_customer.mean()

print(f"""
  总订单数:         {total_orders:>10,} 单
  总客户数:         {total_customers:>10,} 人
  总销售额:         {total_revenue:>10,.0f} 英镑
  平均客单价(每单):  {avg_order_value:>10,.2f} 英镑
  中位客单价(每单):  {median_order_value:>10,.2f} 英镑
  人均购买品类数:    {avg_products:>10,.1f} 种

  [一句话发现] 中位客单价远低于均值 → 少数大单拉高了均值，客户消费呈右偏分布
""")

# =============================================================================
# 2.2 时间维度分析
# =============================================================================
print(f"{'─' * 50}")
print(f"  2.2 时间维度 —— 趋势与规律")
print(f"{'─' * 50}")

# ---- 月度销售额趋势 ----
monthly = df.groupby("YearMonth").agg(
    销售额=("TotalAmount", "sum"),
    订单数=("Invoice", "nunique"),
    客户数=("Customer ID", "nunique"),
).sort_index()

# 找到峰值月份
peak_month = monthly["销售额"].idxmax()
peak_value = monthly.loc[peak_month, "销售额"]

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# 上图: 月度销售额
color_months = ["#FF6B6B" if m == peak_month else "#4ECDC4"
                for m in monthly.index]
axes[0].bar(range(len(monthly)), monthly["销售额"].values / 1000,
            color=color_months, edgecolor="white")
axes[0].set_xticks(range(0, len(monthly), 3))  # 每3个月标一个
axes[0].set_xticklabels([str(m) for m in monthly.index[::3]], rotation=45)
axes[0].set_ylabel("销售额 (千英镑)")
axes[0].set_title("月度销售额趋势")
axes[0].annotate(f"峰值: {peak_month}\nGBP{peak_value/1000:.0f}K",
                 xy=(list(monthly.index).index(peak_month), peak_value / 1000),
                 xytext=(5, 15), textcoords="offset points",
                 fontsize=9, color="#FF6B6B", fontweight="bold")

# 下图: 月客户数
axes[1].plot(range(len(monthly)), monthly["客户数"].values, "o-",
             color="#45B7D1", linewidth=2, markersize=4)
axes[1].set_xticks(range(0, len(monthly), 3))
axes[1].set_xticklabels([str(m) for m in monthly.index[::3]], rotation=45)
axes[1].set_ylabel("活跃客户数")
axes[1].set_title("月度活跃客户数趋势")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "monthly_trend.png"), dpi=150)
plt.close()
print("  [V] monthly_trend.png")

# ---- 周内分布 ----
df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()  # Monday, Tuesday, ...
# 按周一→周日排序
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]
dow_orders = df.groupby("DayOfWeek")["Invoice"].nunique()
# reindex 保证顺序, fillna(0) 兜底
dow_orders = dow_orders.reindex(day_order).fillna(0)

fig, ax = plt.subplots(figsize=(8, 4))
colors = ["#FF6B6B" if d in ["Saturday", "Sunday"] else "#4ECDC4"
          for d in dow_orders.index]
ax.bar(dow_orders.index, dow_orders.values, color=colors, edgecolor="white")
ax.set_ylabel("订单数")
ax.set_title("各星期几的订单量分布 (红=周末, 绿=工作日)")

# 在柱子上标注数字
for i, v in enumerate(dow_orders.values):
    ax.text(i, v + 50, f"{v:,}", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "day_of_week.png"), dpi=150)
plt.close()
print("  [V] day_of_week.png")

# 判断: 周末 vs 工作日的订单量差多少
weekday_avg = dow_orders[["Monday","Tuesday","Wednesday","Thursday","Friday"]].mean()
weekend_avg = dow_orders[["Saturday","Sunday"]].mean()
print(f"  工作日日均订单: {weekday_avg:,.0f}, 周末日均: {weekend_avg:,.0f}")
# 12月 vs 其他月份的销售额占比 (判断是否有圣诞效应)
dec_revenue = df[df["InvoiceDate"].dt.month == 12]["TotalAmount"].sum()
print(f"  12月销售额占比: {dec_revenue/total_revenue*100:.1f}% (总共{total_revenue:,.0f}英镑)")
print(f"  [一句话发现] 观察月度趋势图，若12月有明显峰值 → 礼品电商在圣诞季是旺季")


# =============================================================================
# 2.3 国家维度分析
# =============================================================================
print(f"\n{'─' * 50}")
print(f"  2.3 国家维度 —— 跨国对比")
print(f"{'─' * 50}")

# ---- 按国家汇总 ----
country_stats = df.groupby("Country").agg(
    销售额=("TotalAmount", "sum"),
    订单数=("Invoice", "nunique"),
    客户数=("Customer ID", "nunique"),
    客单价=("TotalAmount", "mean"),
).sort_values("销售额", ascending=False)

# 英国占比
uk_pct = country_stats.loc["United Kingdom", "销售额"] / total_revenue * 100
print(f"\n  United Kingdom 销售额占比: {uk_pct:.1f}%")

# Top 10 国家 (销售额)
top10 = country_stats.head(10)
print(f"\n  Top 10 国家销售额排名:")
for rank, (country, row) in enumerate(top10.iterrows(), 1):
    print(f"    {rank:2d}. {country:25s}  GBP{row['销售额']:>10,.0f}  "
          f"({row['客户数']:>5,.0f}人,  ARPU=GBP{row['销售额']/max(row['客户数'],1):>8,.1f})")

# 除 UK 外的 Top 5 客单价
non_uk = country_stats.drop("United Kingdom", errors="ignore")
# 只取客户数>=10 的小国家 (样本太小没意义)
non_uk_valid = non_uk[non_uk["客户数"] >= 10]
top5_arpu = non_uk_valid.nlargest(5, "客单价")

print(f"\n  除 UK 外，客单价最高的 5 个国家 (>=10客户):")
for country, row in top5_arpu.iterrows():
    print(f"    {country:25s}  客单价=GBP{row['客单价']:>8.2f}  "
          f"(订单数={row['订单数']:>5,.0f}, 客户数={row['客户数']:>4,.0f})")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左: Top 10 销售额 (含 UK)
axes[0].barh(range(len(top10)), top10["销售额"].values / 1000,
             color=["#FF6B6B" if i == 0 else "#4ECDC4" for i in range(len(top10))])
axes[0].set_yticks(range(len(top10)))
axes[0].set_yticklabels(top10.index)
axes[0].set_xlabel("销售额 (千英镑)")
axes[0].set_title("Top 10 国家销售额")
axes[0].invert_yaxis()  # 最高排最上面

# 右: 排除 UK, Top 10
non_uk_top10 = non_uk.head(10)
axes[1].barh(range(len(non_uk_top10)), non_uk_top10["销售额"].values / 1000,
             color="#45B7D1")
axes[1].set_yticks(range(len(non_uk_top10)))
axes[1].set_yticklabels(non_uk_top10.index)
axes[1].set_xlabel("销售额 (千英镑)")
axes[1].set_title("Top 10 国家销售额 (不含 UK)")
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "country_sales.png"), dpi=150)
plt.close()
print("  [V] country_sales.png")

print(f"\n  [一句话发现] UK 占了 {uk_pct:.0f}% 的销售额 → 这是一个高度集中的本地化市场")
print(f"  跨国差异是否存在 → 将在 Phase 4 中用假设检验验证")


# =============================================================================
# 2.4 商品维度分析
# =============================================================================
print(f"\n{'─' * 50}")
print(f"  2.4 商品维度 —— 畅销商品")
print(f"{'─' * 50}")

# ---- Top 20 畅销商品 (按销售额) ----
product_sales = df.groupby(["StockCode", "Description"]).agg(
    销售额=("TotalAmount", "sum"),
    销量=("Quantity", "sum"),
    出现订单数=("Invoice", "nunique"),
).sort_values("销售额", ascending=False)

top20_products = product_sales.head(20)
print(f"\n  Top 5 最畅销商品:")
for rank, ((code, desc), row) in enumerate(top20_products.head(5).iterrows(), 1):
    desc_short = str(desc)[:40] if pd.notna(desc) else "N/A"
    print(f"    {rank:2d}. [{code}] {desc_short:45s}"
          f" GBP{row['销售额']:>8,.0f}  ({row['销量']:>6,.0f}件)")

# ---- 商品集中度: Top 20 商品贡献了多少销售? ----
top20_revenue = top20_products["销售额"].sum()
print(f"\n  Top 20 商品贡献: GBP{top20_revenue:,.0f} "
      f"({top20_revenue/total_revenue*100:.1f}% 的销售额)")
print(f"  [一句话发现] 观察 Top 20 占比 → 如果占比高，说明少数爆品贡献大部分收入")

# ---- 可视化 Top 15 ----
fig, ax = plt.subplots(figsize=(10, 5))
top15 = top20_products.head(15)
# 取 Description 的截断文本作为标签
labels = [str(d)[:30] + "..." if pd.notna(d) and len(str(d))>30
          else str(d) if pd.notna(d) else "N/A"
          for _, d in top15.index]
ax.barh(range(len(top15)), top15["销售额"].values / 1000, color="#96CEB4")
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("销售额 (千英镑)")
ax.set_title("Top 15 畅销商品")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "top_products.png"), dpi=150)
plt.close()
print("  [V] top_products.png")


# =============================================================================
# 2.5 用户维度分析
# =============================================================================
print(f"\n{'─' * 50}")
print(f"  2.5 用户维度 —— 消费行为分布")
print(f"{'─' * 50}")

# ---- 按客户汇总 ----
customer_summary = df.groupby("Customer ID").agg(
    总消费=("TotalAmount", "sum"),
    订单数=("Invoice", "nunique"),
    首购日期=("InvoiceDate", "min"),
    末购日期=("InvoiceDate", "max"),
    购买品类数=("StockCode", "nunique"),
    所在国家=("Country", "first"),
).sort_values("总消费", ascending=False)

# ---- 客单价(Customer Lifetime Value)分布 ----
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# (a) CLV 分布 —— log 刻度 (因为右偏严重)
clv = customer_summary["总消费"]
axes[0].hist(clv, bins=80, color="#4ECDC4", edgecolor="white", alpha=0.8)
axes[0].axvline(clv.mean(), color="red", linestyle="--", label=f"均值=GBP{clv.mean():.0f}")
axes[0].axvline(clv.median(), color="orange", linestyle="--", label=f"中位=GBP{clv.median():.0f}")
axes[0].set_xlabel("总消费 (英镑)")
axes[0].set_ylabel("客户数")
axes[0].set_title("客户终身价值分布 (CLV)")
axes[0].legend(fontsize=8)
axes[0].set_xlim(0, clv.quantile(0.95))  # 只看前95%，避免极端值撑大坐标轴

# (b) 订单数分布
order_count = customer_summary["订单数"]
# 7个区间 → 8个边界 (labels比bins少一个, pd.cut要求)
bins = [0, 1, 2, 5, 11, 21, 51, float("inf")]
labels = ["1", "2", "3-5", "6-10", "11-20", "21-50", "50+"]
order_binned = pd.cut(order_count, bins=bins, labels=labels, right=True)
order_dist = order_binned.value_counts().sort_index()
axes[1].bar(range(len(order_dist)), order_dist.values, color="#45B7D1", edgecolor="white")
axes[1].set_xticks(range(len(order_dist)))
axes[1].set_xticklabels(labels)
axes[1].set_xlabel("订单数")
axes[1].set_ylabel("客户数")
axes[1].set_title("客户消费频次分布")
for i, v in enumerate(order_dist.values):
    axes[1].text(i, v + 10, str(v), ha="center", fontsize=8)

# (c) 客户 Top 5% vs 其余贡献
top5_cutoff = customer_summary["总消费"].quantile(0.95)
top5_rev = customer_summary[customer_summary["总消费"] >= top5_cutoff]["总消费"].sum()
rest_rev = customer_summary[customer_summary["总消费"] < top5_cutoff]["总消费"].sum()
top5_share = top5_rev / (top5_rev + rest_rev) * 100  # 提前算好百分比，用于标题

axes[2].pie([top5_rev, rest_rev],
            labels=[f"Top 5%客户\nGBP{top5_rev/1000:.0f}K", f"其余95%客户\nGBP{rest_rev/1000:.0f}K"],
            autopct="%1.1f%%", colors=["#FF6B6B", "#C8C8C8"],
            startangle=90, explode=(0.05, 0))
axes[2].set_title(f"Top 5% 客户贡献 ({top5_share:.1f}% of revenue)")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "customer_behavior.png"), dpi=150)
plt.close()
print("  [V] customer_behavior.png")

# ---- VIP 客户输出 ----
print(f"\n  客户价值统计:")
print(f"    CLV 均值: GBP{clv.mean():>10,.1f}")
print(f"    CLV 中位: GBP{clv.median():>10,.1f}")
print(f"    CLV 最大值: GBP{clv.max():>10,.1f}")
print(f"    购买>=50次客户: {(order_count >= 50).sum():>5}人")
print(f"    只买1次客户:    {(order_count == 1).sum():>5}人 ({order_count.eq(1).mean()*100:.1f}%)")

print(f"\n  Top 5 客户:")
for rank, (cid, row) in enumerate(customer_summary.head(5).iterrows(), 1):
    print(f"    #{rank} Customer {cid}: GBP{row['总消费']:,.0f}, "
          f"{int(row['订单数'])}单, 来自{row['所在国家']}")

print(f"\n  Top 5% 客户贡献了 {top5_share:.1f}% 的营收")
print(f"  [一句话发现] 若 Top 5% 占 >50% → 典型的帕累托分布(二八定律),")
print(f"  高价值客户的留存是业务的生命线")

# =============================================================================
# 完成
# =============================================================================
print(f"\n{'=' * 70}")
print(f"  Phase 2 完成。图表输出: {FIG_DIR}")
print(f"  下一步: python scripts/03_rfm_segmentation.py")
print(f"{'=' * 70}")
