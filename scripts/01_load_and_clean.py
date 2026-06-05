"""
===============================================================================
Phase 1: 数据加载与清洗
===============================================================================
文件:   scripts/01_load_and_clean.py
输入:   data/online_retail_II.csv (原始数据集, 1,067,371 行)
输出:   outputs/cleaned_data.csv (清洗后的数据)
        outputs/returns_data.csv (退货记录, 供后续分析参考)
       终端打印清洗报告

流程概述:
  1. 加载 CSV，查看基本信息
  2. 处理 Customer ID 缺失 → 剔除（无法做 RFM 分析）
  3. 分离正常订单 vs 退货/取消订单（Invoice 以 C 开头, Quantity < 0）
  4. 创建 TotalAmount = Quantity × Price
  5. 数据过滤：剔除异常 Quantity、Price、极端金额
  6. 确认数据可用性，输出清洗报告

注意: 本项目所有注释遵循"步骤级 + 原理级"双级模式
      - 步骤级: 告诉你在做什么
      - 原理级: 告诉你为什么这样做
===============================================================================
"""

import pandas as pd
import numpy as np
import os

# =============================================================================
# 0. 路径配置
# =============================================================================
# os.path 方式拼接路径，避免 Windows/Mac 斜杠差异
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# __file__ = 当前脚本的路径
# dirname() 第一次 = scripts/ 目录
# dirname() 第二次 = ecommerce-analysis/ 根目录
DATA_PATH = os.path.join(BASE_DIR, "data", "online_retail_II.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)  # 确保 outputs/ 存在

print("=" * 70)
print("  Phase 1: 数据加载与清洗")
print("=" * 70)

# =============================================================================
# 1. 加载数据
# =============================================================================
print("\n[1/6] 加载 CSV 文件...")

# encoding='ISO-8859-1' 或 'latin1': 英欧电商数据常用编码
# 如果默认 utf-8 报错就用这个
df_raw = pd.read_csv(
    DATA_PATH,
    encoding="ISO-8859-1",           # 兼容英镑符号 等特殊字符
    parse_dates=["InvoiceDate"],      # 直接把 InvoiceDate 解析为 datetime 类型
    dtype={
        "Invoice": str,              # 订单号当作字符串（因为有 C 前缀样式）
        "Customer ID": str,           # 客户 ID 也是分类/标识符，不是数字
        "StockCode": str,            # 商品编码同理
    },
)

print(f"  原始数据: {df_raw.shape[0]:,} 行, {df_raw.shape[1]} 列")
print(f"  列名: {list(df_raw.columns)}")

# ---- 先扫一眼列名，确保和处理计划一致 ----
# CSV 里列名有时带空格，strip 一下避免后续索引报错
df_raw.columns = df_raw.columns.str.strip()
print(f"  修剪后列名: {list(df_raw.columns)}")

# ---- 基本信息 ----
print(f"\n  各列数据类型:")
for col in df_raw.columns:
    # dtype.name 把 numpy dtype 转成 string，输出更整齐
    print(f"    {col:20s}  ->  {df_raw[col].dtype.name}")

print(f"\n  时间范围: {df_raw['InvoiceDate'].min()} ~ {df_raw['InvoiceDate'].max()}")


# =============================================================================
# 2. 处理缺失值
# =============================================================================
print("\n[2/6] 处理缺失值...")

# ---- 统计缺失情况 ----
missing = df_raw.isnull().sum()
missing_pct = (missing / len(df_raw) * 100).round(2)
print("  各列缺失值统计:")
for col in df_raw.columns:
    if missing[col] > 0:
        print(f"    {col:20s}: {missing[col]:>8,} 行 ({missing_pct[col]:>5.1f}%)")

# ---- Customer ID: 直接删除 ----
# 原因：RFM 分析的核心是按 Customer ID 聚合，没有 ID 的行无法归属。
#       24 万行听起来多 (23%)，但整体结论只影响"已知客户数"
#       "处理缺失的策略"本身就是面试时的讨论点
n_before = len(df_raw)
df = df_raw.dropna(subset=["Customer ID"]).copy()
n_dropped_id = n_before - len(df)
print(f"\n  删除 Customer ID 缺失的行: {n_dropped_id:,} 行 ({n_dropped_id/n_before*100:.1f}%)")
print(f"  剩余: {len(df):,} 行")

# ---- Description: 保留但不用于商品维度分析 ----
# 不删除的原因：Description 对 RFM 分析（按客户聚合金额/频次）不是必须字段
#             但保留它可以在后续筛选特定商品时提供便利
desc_missing = df["Description"].isnull().sum()
print(f"  Description 缺失 (保留): {desc_missing:,} 行")


# =============================================================================
# 3. 分离正常订单与退货/取消
# =============================================================================
print("\n[3/6] 分离正常交易 vs 退货/取消...")

# 退货/取消有两类标记，都要兼顾：
#   (a) Invoice 以 'C' 开头 → 原始数据中标注的取消订单
#   (b) Quantity < 0       → 商品数量为负，属于退货
is_cancelled = df["Invoice"].str.startswith("C", na=False)
is_negative_qty = df["Quantity"] < 0
# | 是 or（按位），合并两个条件
is_return = is_cancelled | is_negative_qty

df_returns = df[is_return].copy()
df_clean = df[~is_return].copy()  # ~ 取反，| 是或

print(f"  正常交易: {len(df_clean):,} 行")
print(f"  退货/取消: {len(df_returns):,} 行 ({len(df_returns)/len(df)*100:.1f}%)")

# ---- 保存退货数据（供后续分析参考） ----
# 比如后续可以分析退货率、哪些商品退货多、哪些国家退货率高
returns_path = os.path.join(OUTPUT_DIR, "returns_data.csv")
df_returns.to_csv(returns_path, index=False, encoding="utf-8-sig")
print(f"  退货数据已保存 -> outputs/returns_data.csv")


# =============================================================================
# 4. 创建衍生字段
# =============================================================================
print("\n[4/6] 创建衍生字段...")

# ---- TotalAmount: 每笔交易的总金额 ----
# 单价 × 数量。注意 Price 是英镑，直接乘就好
df_clean["TotalAmount"] = df_clean["Quantity"] * df_clean["Price"]

# ---- YearMonth: 年-月，用于时间趋势分析 ----
# dt.to_period("M") 把时间戳变成"年月"标记，比如 2010-01
df_clean["YearMonth"] = df_clean["InvoiceDate"].dt.to_period("M")

# ---- Hour: 交易所在的小时 (0-23) ----
# 后续分析"用户的购买时段习惯"时会用到
df_clean["Hour"] = df_clean["InvoiceDate"].dt.hour

print(f"  新建列: TotalAmount (= Quantity × Price)")
print(f"  新建列: YearMonth  (用于月度趋势)")
print(f"  新建列: Hour       (用于时段分析)")


# =============================================================================
# 5. 过滤异常数据
# =============================================================================
print("\n[5/6] 过滤异常数据...")

anomalies = {}  # 记录每一步过滤了多少行，最后统一输出

# ---- 5.1 Quantity <= 0 ----
# 在第 3 步已经用 Quantity < 0 标记了退货，但 Quantity = 0 的行也没有意义（买了 0 个）
n_before = len(df_clean)
df_clean = df_clean[df_clean["Quantity"] > 0]
anomalies["Quantity <= 0"] = n_before - len(df_clean)

# ---- 5.2 Price <= 0 ----
# 单价为 0 或负数，可能是数据录入错误或赠品，不计入分析
n_before = len(df_clean)
df_clean = df_clean[df_clean["Price"] > 0]
anomalies["Price <= 0"] = n_before - len(df_clean)

# ---- 5.3 极端金额 (IQR 法) ----
# 不是删所有"金额大的"，而是删"远超合理范围"的
# 用 IQR 法：上界 = Q3 + 3.0 × IQR（3.0 是比较宽松的阈值，避免误删）
Q1 = df_clean["TotalAmount"].quantile(0.25)
Q3 = df_clean["TotalAmount"].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 3.0 * IQR
print(f"\n  TotalAmount 分位数: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
print(f"  上界 (Q3+3*IQR) = {upper_bound:.2f}")

n_before = len(df_clean)
df_clean = df_clean[df_clean["TotalAmount"] <= upper_bound]
anomalies["极端金额"] = n_before - len(df_clean)

# ---- 5.4 Customer ID 为空字符串或 'nan' ----
# dropna 已经处理了 NaN，但如果有字符串 "nan" 也过滤掉
n_before = len(df_clean)
df_clean = df_clean[~df_clean["Customer ID"].str.lower().isin(["nan", ""])]
anomalies["无效 Customer ID"] = n_before - len(df_clean)

# ---- 汇总输出 ----
print(f"\n  数据过滤汇总:")
total_removed = 0
for reason, count in anomalies.items():
    if count > 0:
        print(f"    {reason:20s}: 去掉 {count:>7,} 行")
        total_removed += count
print(f"    {'总计':20s}: 去掉 {total_removed:>7,} 行")


# =============================================================================
# 6. 保存清洗结果 & 输出报告
# =============================================================================
print(f"\n[6/6] 保存清洗结果...")

# ---- 保存清洗后的数据 ----
clean_data_path = os.path.join(OUTPUT_DIR, "cleaned_data.csv")
df_clean.to_csv(clean_data_path, index=False, encoding="utf-8-sig")
print(f"  清洗后数据已保存 -> outputs/cleaned_data.csv")

# ---- 终审：确认数据可用性 ----
print(f"\n{'=' * 70}")
print(f"  清洗报告")
print(f"{'=' * 70}")
print(f"  原始数据行数:         {len(df_raw):>10,}")
print(f"  - Customer ID 缺失:   {n_dropped_id:>10,}")
print(f"  - 退货/取消:          {len(df_returns):>10,}")
print(f"  - 异常值过滤:         {total_removed:>10,}")
print(f"  {'─' * 35}")
print(f"  最终可用数据:         {len(df_clean):>10,} 行")
print(f"  可分析客户数:          {df_clean['Customer ID'].nunique():>10,}")
print(f"  可分析订单数:          {df_clean['Invoice'].nunique():>10,}")
print(f"  覆盖国家数:            {df_clean['Country'].nunique():>10,}")
print(f"  时间范围:             {df_clean['InvoiceDate'].min().strftime('%Y-%m-%d'):>18s}")
print(f"                       ~ {df_clean['InvoiceDate'].max().strftime('%Y-%m-%d'):>18s}")
print(f"  总销售额 (英镑):       {df_clean['TotalAmount'].sum():>10,.2f}")
print(f"  平均客单价 (英镑):     {df_clean['TotalAmount'].mean():>10,.2f}")
print(f"  中位客单价 (英镑):     {df_clean['TotalAmount'].median():>10,.2f}")

# ---- 顾客层面的快速统计 ----
customer_order_counts = df_clean.groupby("Customer ID")["Invoice"].nunique()
print(f"\n  客户消费频次分布:")
# value_counts + bins: 看有多少人只买1次、2-5次、6-10次等
bins = [0, 1, 2, 5, 10, 50, float("inf")]
labels = ["1次", "2次", "3-5次", "6-10次", "11-50次", "50+次"]
freq_dist = pd.cut(customer_order_counts, bins=bins, labels=labels, right=True)
for label, count in freq_dist.value_counts().sort_index().items():
    pct = count / len(customer_order_counts) * 100
    print(f"    {label:10s}: {count:>6,}人 ({pct:>5.1f}%)")

print(f"\n[OK] Phase 1 完成。下一步: Phase 2 (EDA)")
print(f"  运行 python scripts/02_eda.py 开始探索性分析")
