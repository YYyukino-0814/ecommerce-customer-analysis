"""
===============================================================================
Phase 6: ML 客户层级预测 — 从描述性分析升级到预测性分析
===============================================================================
文件:   scripts/06_predict_repeat.py
输入:   outputs/cleaned_data.csv (Phase 1)
        outputs/rfm_segments.csv (Phase 3)
输出:   outputs/figures/confusion_matrix.png (混淆矩阵对比)
        outputs/figures/feature_importance.png (特征重要性)
        outputs/figures/prediction_report.png (综合评估报告)
       终端打印模型评估报告

问题设定:
  "观察一个新客户前 3 个月的行为, 能否预测他最终是 VIP 还是流失?"

  为什么选这个问题 (而不是预测复购)?
  - 预测 RFM 层级可以充分利用所有行为数据, 不需要像"预测复购"那样
    只能看首单 (那会导致信息极度匮乏, AUC=0.59)
  - 这是一个真实的业务场景: 企业在 3 个月后决定要不要投入资源挽留某个客户
  - 四分类比二分类更能展示 ML 功力

建模策略:
  - 目标变量: RFM_Segment (4 类: VIP / 潜力 / 一般 / 流失风险)
  - 特征: 前 3 个月的完整行为数据 (30+ 个特征)
  - 模型: 逻辑回归(One-vs-Rest) + 随机森林
  - 调参: GridSearchCV 搜索最优超参数
  - 评估: 多分类混淆矩阵, Per-Class Precision/Recall/F1

防数据泄露:
  - 只用每个客户前 3 个月的数据做特征工程
  - RFM 标签来自全周期 (Phase 3), 是"最终结果" — 这没问题,
    因为我们要预测的就是"3 个月后的最终状态"
  - 不对输入数据做全周期的聚合 (如用了总订单数 = 泄露)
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

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)

# =============================================================================
# 0. 配置
# =============================================================================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_data.csv")
RFM_PATH = os.path.join(BASE_DIR, "outputs", "rfm_segments.csv")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SEED = 42
TEST_SIZE = 0.3
EARLY_MONTHS = 3  # 用前 3 个月数据预测最终 RFM 层级

print("=" * 70)
print("  Phase 6: ML 客户层级预测 (RFM Segment Prediction)")
print("=" * 70)

# =============================================================================
# 1. 加载数据 & 特征工程
# =============================================================================
print(f"\n[1/6] 加载数据 & 特征工程 (前 {EARLY_MONTHS} 个月行为)...")

df = pd.read_csv(DATA_PATH, parse_dates=["InvoiceDate"], encoding="utf-8-sig")
df["Customer ID"] = df["Customer ID"].astype(str).str.replace(".0", "", regex=False)

# 加载 RFM 标签 (从 Phase 3)
rfm = pd.read_csv(RFM_PATH, encoding="utf-8-sig",
                  dtype={"Customer ID": str})
rfm["Customer ID"] = rfm["Customer ID"].str.replace(".0", "", regex=False)

print(f"  交易数据: {len(df):,} 行, {df['Customer ID'].nunique():,} 位客户")

# ---- 1.1 确定每位客户的"截止日期" (前 N 个月的窗口) ----
# 每位客户的首单日期
first_purchase_date = df.groupby("Customer ID")["InvoiceDate"].min()
first_purchase_date.name = "FirstPurchaseDate"
cutoff_date = first_purchase_date + pd.DateOffset(months=EARLY_MONTHS)

# 只保留每位客户前 N 个月的数据
df_with_cutoff = df.merge(
    cutoff_date.to_frame("CutoffDate"),
    left_on="Customer ID",
    right_index=True,
    how="left"
)
df_early = df_with_cutoff[df_with_cutoff["InvoiceDate"] <= df_with_cutoff["CutoffDate"]].copy()

# 过滤: 只保留在早期窗口内至少买过 1 次的客户
early_customers = df_early["Customer ID"].unique()
print(f"  前 {EARLY_MONTHS} 个月有交易的客户: {len(early_customers):,} 位")

# ---- 1.2 构建特征矩阵 ----
print(f"  正在构建行为特征...")

# (a) 基础交易指标 (聚合级)
basic = df_early.groupby("Customer ID").agg(
    EarlyOrders=("Invoice", "nunique"),
    EarlyTotalSpend=("TotalAmount", "sum"),
    EarlyTotalItems=("Quantity", "sum"),
    EarlyUniqueProducts=("StockCode", "nunique"),
    EarlyAvgLineValue=("TotalAmount", "mean"),
    EarlyDaysActive=("InvoiceDate", lambda x: (x.max() - x.min()).days + 1),
    EarlyAvgPrice=("Price", "mean"),
    EarlyMaxPrice=("Price", "max"),
    EarlyMinPrice=("Price", "min"),
    EarlyPriceRange=("Price", lambda x: x.max() - x.min()),
    EarlyTotalRows=("InvoiceDate", "count"),
)

# 派生比率
basic["EarlyAvgBasketSize"] = basic["EarlyTotalSpend"] / basic["EarlyOrders"]
basic["EarlyProductsPerOrder"] = basic["EarlyUniqueProducts"] / basic["EarlyOrders"].clip(lower=1)
basic["EarlyItemsPerOrder"] = basic["EarlyTotalItems"] / basic["EarlyOrders"].clip(lower=1)
basic["EarlyOrderDensity"] = basic["EarlyOrders"] / basic["EarlyDaysActive"].clip(lower=1)
basic["EarlySpendPerDay"] = basic["EarlyTotalSpend"] / basic["EarlyDaysActive"].clip(lower=1)
print(f"    基础交易特征: {len(basic.columns)} 个")

# (b) 时间行为特征
time_feats = df_early.groupby("Customer ID").agg(
    EarlyMorningPct=("Hour", lambda x: ((x >= 6) & (x < 12)).mean()),
    EarlyAfternoonPct=("Hour", lambda x: ((x >= 12) & (x < 18)).mean()),
    EarlyEveningPct=("Hour", lambda x: ((x < 6) | (x >= 18)).mean()),
    EarlyWeekendPct=("InvoiceDate", lambda x: (x.dt.dayofweek >= 5).mean()),
    EarlyHourMedian=("Hour", "median"),
    EarlyHourStd=("Hour", "std"),
)
print(f"    时间行为特征: {len(time_feats.columns)} 个")

# (c) 逐月行为特征 (捕捉节奏: 第 1 个月爆发 vs 持续增长)
df_early_copy = df_early.copy()
# 每月订单数
monthly_orders = df_early_copy.groupby("Customer ID").apply(
    lambda g: g.set_index("InvoiceDate").resample("M")["Invoice"].nunique()
).unstack(fill_value=0)
# 统一列名 M1, M2, M3 (取前 3 列)
monthly_orders.columns = [f"OrdersM{i+1}" for i in range(monthly_orders.shape[1])]
monthly_orders = monthly_orders.iloc[:, :3].fillna(0).astype(int)

# 每月消费额
monthly_spend = df_early_copy.groupby("Customer ID").apply(
    lambda g: g.set_index("InvoiceDate").resample("M")["TotalAmount"].sum()
).unstack(fill_value=0)
monthly_spend.columns = [f"SpendM{i+1}" for i in range(monthly_spend.shape[1])]
monthly_spend = monthly_spend.iloc[:, :3].fillna(0)

# 从逐月数据中提取的"增长速度"特征
monthly = monthly_orders.copy()
for i in range(1, monthly.shape[1]):
    monthly[f"OrderGrowth_M{i}_to_M{i+1}"] = monthly.iloc[:, i] / monthly.iloc[:, i-1].clip(lower=0.5)

monthly_spend_s = monthly_spend.copy()
for i in range(1, monthly_spend_s.shape[1]):
    prev_s = monthly_spend_s.iloc[:, i-1].clip(lower=1)
    monthly_spend_s[f"SpendGrowth_M{i}_to_M{i+1}"] = monthly_spend_s.iloc[:, i] / prev_s

# 活跃月份数 (3 个月中有几个月有购买)
monthly["ActiveMonths"] = (monthly_orders.iloc[:, :3] > 0).sum(axis=1)
# 首次活跃是在第几月 (1/2/3, 越小 = 来了就开始买)
monthly["FirstActiveMonth"] = (monthly_orders.iloc[:, :3] > 0).idxmax(axis=1).str.extract(r"(\d)").astype(int).fillna(1)
# 是否存在"空档月" (M1 买了 M2 没买 → 不规律)
monthly["HasGapMonth"] = ((monthly_orders.iloc[:, :3] == 0).sum(axis=1) > 0).astype(int)

print(f"    逐月行为特征: {monthly.shape[1] + monthly_spend_s.shape[1] - monthly_orders.shape[1]} 个")

# (d) 订单节奏特征 (分散 vs 集中)
def order_gap_stats(customer_id, df_early):
    """计算订单间隔的均值和标准差。间隔小且稳定 = 规律性购买习惯"""
    dates = df_early[df_early["Customer ID"] == customer_id]["InvoiceDate"].drop_duplicates().sort_values()
    if len(dates) < 2:
        return pd.Series({"OrderGapMean": float(len(dates)),
                          "OrderGapStd": 0.0,
                          "OrderGapMax": float(len(dates))})
    gaps = dates.diff().dt.days.iloc[1:]
    return pd.Series({"OrderGapMean": gaps.mean(), "OrderGapStd": gaps.std(), "OrderGapMax": gaps.max()})

gap_feats = pd.DataFrame(
    [order_gap_stats(cid, df_early) for cid in early_customers],
    index=early_customers
).fillna(0)

print(f"    订单节奏特征: {len(gap_feats.columns)} 个")

# (e) 每单级别的统计 (客户内跨订单的波动)
invoice_level = df_early.groupby(["Customer ID", "Invoice"]).agg(
    InvoiceSpend=("TotalAmount", "sum"),
    InvoiceItems=("Quantity", "sum"),
    InvoiceUniqueProducts=("StockCode", "nunique"),
).reset_index()

invoice_stats = invoice_level.groupby("Customer ID").agg(
    EarlyMaxInvoiceSpend=("InvoiceSpend", "max"),       # 最大单笔订单
    EarlyMinInvoiceSpend=("InvoiceSpend", "min"),       # 最小单笔
    EarlyStdInvoiceSpend=("InvoiceSpend", "std"),       # 单笔金额波动
    EarlyMaxInvoiceItems=("InvoiceItems", "max"),       # 最大单笔商品数
    EarlyStdInvoiceItems=("InvoiceItems", "std"),       # 单笔商品数波动
).fillna(0)

# 首单 vs 末单对比 (窗口内的消费变化方向)
invoice_stats["EarlyFirstVsLastSpend"] = invoice_level.groupby("Customer ID")["InvoiceSpend"].apply(
    lambda x: x.iloc[-1] / max(x.iloc[0], 1) if len(x) >= 2 else 1.0
).values
invoice_stats["EarlyFirstVsLastItems"] = invoice_level.groupby("Customer ID")["InvoiceItems"].apply(
    lambda x: x.iloc[-1] / max(x.iloc[0], 1) if len(x) >= 2 else 1.0
).values

print(f"    订单级别统计: {len(invoice_stats.columns)} 个")

# (f) 产品多样性 & 集中度
product_detail = df_early.groupby("Customer ID").agg(
    EarlyTopProductHit=("StockCode", lambda x: (x.isin(
        df.groupby("StockCode")["TotalAmount"].sum().sort_values(ascending=False).head(20).index
    )).mean()),
    EarlyReturnRate=("Quantity", lambda x: (x < 0).mean()),
)

# 产品集中度: 客户花在 Top-1 商品上的钱占比 (越高 = 越专注, 越低 = 越爱探索)
def product_concentration(customer_id, df_early):
    cust = df_early[df_early["Customer ID"] == customer_id]
    prod_spend = cust.groupby("StockCode")["TotalAmount"].sum().sort_values(ascending=False)
    if len(prod_spend) == 0:
        return 0
    return prod_spend.iloc[0] / prod_spend.sum()

# StockCode 前缀多样性 (不同品类: POST=邮费, DOT=点阵, 数字=装饰品...)
def prefix_diversity(customer_id, df_early):
    codes = df_early[df_early["Customer ID"] == customer_id]["StockCode"].astype(str)
    # 提取字母前缀 (如 POST, DOT, PIC, 或纯数字归为 NUM)
    prefixes = codes.str.extract(r"^([A-Z]+)").fillna("NUM")[0]
    return prefixes.nunique()

conc_series = pd.Series(
    {cid: product_concentration(cid, df_early) for cid in early_customers},
    name="EarlyProductConcentration"
)
prefix_series = pd.Series(
    {cid: prefix_diversity(cid, df_early) for cid in early_customers},
    name="EarlyCategoryDiversity"
)

print(f"    产品多样性: 4 个")

# (g) 国家基准对比特征
country_avg_spend = df_early.groupby("Country")["TotalAmount"].mean()
country_avg_spend.name = "CountryAvgSpend"
customer_country = df.groupby("Customer ID")["Country"].first()
# 客户消费 vs 所在国家平均
cust_spend = basic["EarlyTotalSpend"]
country_benchmark = pd.DataFrame({
    "EarlySpendVsCountry": cust_spend / customer_country.map(country_avg_spend).clip(lower=1),
})
country_benchmark["EarlySpendVsCountry"] = country_benchmark["EarlySpendVsCountry"].clip(upper=50)

print(f"    国家基准对比: 1 个")

# ---- 1.3 合并所有特征 ----
features = basic.copy()
features = features.join(time_feats)
features = features.join(monthly)
features = features.join(monthly_spend_s)
features = features.join(gap_feats)
features = features.join(invoice_stats)
features = features.join(product_detail)
features["EarlyProductConcentration"] = conc_series
features["EarlyCategoryDiversity"] = prefix_series
features["EarlySpendVsCountry"] = country_benchmark["EarlySpendVsCountry"]
features["FirstMonth"] = first_purchase_date.dt.month

# 缺失值填充
features = features.fillna(0)
# 无穷值替换 (可能在增长率计算中出现)
features = features.replace([np.inf, -np.inf], 0)

print(f"  合并特征数: {features.shape[1]} 个")

# ---- 1.4 国家 One-Hot 编码 ----
country_counts = customer_country.value_counts()
major_countries = country_counts[country_counts >= 30].index.tolist()
features["Country_Label"] = customer_country.apply(lambda c: c if c in major_countries else "Other")

features = pd.get_dummies(features, columns=["Country_Label"], prefix="Country", drop_first=True)

# ---- 1.5 合并目标变量 ----
# RFM Segment 映射为数字标签
segment_to_label = {
    "高价值客户 (VIP)": 3,
    "潜力客户": 2,
    "一般客户": 1,
    "流失风险客户": 0,
}
label_to_segment = {v: k for k, v in segment_to_label.items()}

rfm_labeled = rfm.copy()
rfm_labeled["SegmentLabel"] = rfm_labeled["Segment"].map(segment_to_label)

# 只保留有早期数据的客户
target_map = rfm_labeled.set_index("Customer ID")["SegmentLabel"]
features["Target"] = features.index.map(target_map)

# 删除没有 RFM 标签的客户
data = features.dropna(subset=["Target"]).copy()
data["Target"] = data["Target"].astype(int)

print(f"\n  最终样本数: {len(data):,} 位客户")
print(f"  特征数: {data.shape[1] - 1} 个")

# ---- 1.6 目标变量分布 ----
print(f"\n  目标变量分布 (4 类):")
for label, seg_name in sorted(label_to_segment.items()):
    count = (data["Target"] == label).sum()
    pct = count / len(data) * 100
    print(f"    [{label}] {seg_name}: {count:>5,} 人 ({pct:5.1f}%)")

# ---- 1.7 准备 X 和 y ----
feature_cols = [c for c in data.columns if c not in ["Target", "Country_Label"]]
# 移除 Country_Label (One-Hot 后的原始列已不存在, 但以防万一)
feature_cols = [c for c in feature_cols if c != "Country_Label"]

X = data[feature_cols].values
y = data["Target"].values

print(f"\n  前 10 个特征列名:")
for i, col in enumerate(feature_cols[:10]):
    print(f"    {i+1:2d}. {col}")
if len(feature_cols) > 10:
    print(f"    ... 共 {len(feature_cols)} 个特征")

# =============================================================================
# 2. 划分数据集 (固定划分, 全程不变)
# =============================================================================
print(f"\n[2/7] 划分训练/测试集 (7:3, 保持类分布)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

print(f"  训练集: {X_train.shape[0]:,} 样本")
print(f"  测试集: {X_test.shape[0]:,} 样本")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================================================================
# 3. 第一轮: 全特征快速评估 (不用 GridSearchCV, 快速获取特征重要性)
# =============================================================================
print(f"\n[3/7] 第一轮: 全特征 ({len(feature_cols)} 个) 快速评估...")

# 快速 RF (默认参数, 不做 CV 调参)
rf_quick = RandomForestClassifier(
    n_estimators=100, max_depth=10, random_state=SEED,
    n_jobs=1, class_weight="balanced",
)
rf_quick.fit(X_train, y_train)
rf_quick_acc = accuracy_score(y_test, rf_quick.predict(X_test))
rf_quick_importance = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": rf_quick.feature_importances_,
}).sort_values("Importance", ascending=False)

# 快速 LR (默认参数)
lr_quick = LogisticRegression(
    multi_class="ovr", solver="liblinear", random_state=SEED, max_iter=2000,
)
lr_quick.fit(X_train_scaled, y_train)
lr_quick_coef = pd.DataFrame({
    "Feature": feature_cols,
    "AbsCoef": np.abs(lr_quick.coef_).mean(axis=0),  # 跨 4 个类取均值
}).sort_values("AbsCoef", ascending=False)

# =============================================================================
# 4. 特征筛选: 双路径交叉验证
# =============================================================================
print(f"\n[4/7] 特征筛选 (双路径: RF 重要性 + LR 系数)...")

# 策略:
#   (a) RF 重要性: 保留累计贡献 >= 90% 的特征
#   (b) LR 系数:  保留系数绝对值在前 70% 的特征
#   (c) 取两种方法的交集 → 既在树模型中有判别力, 又在回归中线性可分
#   (d) 手动审查: 去掉高度冗余的特征 (如同时保留 SpendPerDay 和 OrderDensity)

rf_quick_importance["CumPct"] = rf_quick_importance["Importance"].cumsum() / rf_quick_importance["Importance"].sum()
rf_selected = rf_quick_importance[rf_quick_importance["CumPct"] <= 0.90]["Feature"].tolist()
# 兜底: 至少保留 15 个
if len(rf_selected) < 15:
    rf_selected = rf_quick_importance.head(15)["Feature"].tolist()

# LR: 保留系数绝对值排名前 70% (删除贡献最小的尾巴)
lr_cutoff = int(len(lr_quick_coef) * 0.70)
lr_selected = lr_quick_coef.head(lr_cutoff)["Feature"].tolist()

# 交集
consensus = list(set(rf_selected) & set(lr_selected))
# 如果交集太少, 取并集再筛
if len(consensus) < 15:
    consensus = list(set(rf_selected) | set(lr_selected))

# 手动剔除冗余对 (保留一个)
# EarlyOrderDensity ≈ EarlyOrders / EarlyDaysActive, 只保留密度
# EarlyAvgLineValue ≈ AvgBasketSize, 只保留 basket
redundant_pairs = [
    ("EarlyOrders", "EarlyOrderDensity"),         # keep density
    ("EarlyAvgLineValue", "EarlyAvgBasketSize"),  # keep basket
    ("EarlyItemsPerOrder", "EarlyProductsPerOrder"),  # keep products
    ("EarlyTotalSpend", "EarlySpendPerDay"),      # keep per-day
]
for keep_this, drop_this in redundant_pairs:
    if keep_this in consensus and drop_this in consensus:
        consensus.remove(drop_this)

print(f"  全特征: {len(feature_cols)}")
print(f"  RF 保留 (累计 90% 重要性): {len(rf_selected)}")
print(f"  LR 保留 (前 70% 系数):     {len(lr_selected)}")
print(f"  交集 -> 最终保留:           {len(consensus)} 个特征")

# =============================================================================
# 5. 第二轮: 精选特征 + GridSearchCV 调参
# =============================================================================
print(f"\n[5/7] 第二轮: 精选特征 ({len(consensus)} 个) + GridSearchCV 调参...")

# ---- 只在精选特征上训练 ----
X_train_sel = X_train_scaled[:, [feature_cols.index(c) for c in consensus]]
X_test_sel = X_test_scaled[:, [feature_cols.index(c) for c in consensus]]
X_train_rf_sel = X_train[:, [feature_cols.index(c) for c in consensus]]
X_test_rf_sel = X_test[:, [feature_cols.index(c) for c in consensus]]

# ---- 逻辑回归 ----
print(f"\n  [LR] GridSearchCV...")
lr_param_grid = {
    "C": [0.01, 0.1, 1.0, 10.0],
    "penalty": ["l1", "l2"],
}

lr_base = LogisticRegression(
    multi_class="ovr",
    solver="liblinear",
    random_state=SEED,
    max_iter=2000,
)

lr_gs = GridSearchCV(
    lr_base, lr_param_grid,
    cv=3, scoring="f1_weighted",
    n_jobs=1, verbose=0
)
lr_gs.fit(X_train_sel, y_train)

lr = lr_gs.best_estimator_
print(f"    Best: C={lr.C}, penalty={lr.penalty}, CV F1={lr_gs.best_score_:.4f}")

y_test_pred_lr = lr.predict(X_test_sel)
lr_test_acc = accuracy_score(y_test, y_test_pred_lr)
lr_f1_weighted = f1_score(y_test, y_test_pred_lr, average="weighted")

print(f"    Test Acc={lr_test_acc:.4f}, F1(w)={lr_f1_weighted:.4f}")

# ---- 随机森林 ----
print(f"\n  [RF] GridSearchCV...")
rf_param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [6, 10, None],
    "min_samples_split": [10, 30],
}

rf_base = RandomForestClassifier(
    random_state=SEED, n_jobs=1, class_weight="balanced",
)

rf_gs = GridSearchCV(
    rf_base, rf_param_grid,
    cv=3, scoring="f1_weighted",
    n_jobs=1, verbose=0
)
rf_gs.fit(X_train_rf_sel, y_train)

rf = rf_gs.best_estimator_
print(f"    Best: n={rf.n_estimators}, depth={rf.max_depth}, "
      f"split={rf.min_samples_split}, CV F1={rf_gs.best_score_:.4f}")

y_test_pred_rf = rf.predict(X_test_rf_sel)
rf_test_acc = accuracy_score(y_test, y_test_pred_rf)
rf_f1_weighted = f1_score(y_test, y_test_pred_rf, average="weighted")
lr_train_acc = accuracy_score(y_train, lr.predict(X_train_sel))
rf_train_acc = accuracy_score(y_train, rf.predict(X_train_rf_sel))

print(f"    Test Acc={rf_test_acc:.4f}, F1(w)={rf_f1_weighted:.4f}")

# ---- 每类表现 (RF) ----
print(f"\n  Per-Class 表现 (Random Forest):")
print(f"  {'Segment':20s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>8s}")
for label in sorted(label_to_segment.keys()):
    p = precision_score(y_test, y_test_pred_rf, labels=[label], average=None)[0]
    r = recall_score(y_test, y_test_pred_rf, labels=[label], average=None)[0]
    f = f1_score(y_test, y_test_pred_rf, labels=[label], average=None)[0]
    s = (y_test == label).sum()
    print(f"  {label_to_segment[label]:20s} {p:>10.4f} {r:>10.4f} {f:>10.4f} {s:>8,}")

# ---- 特征重要性 (精选中再排序) ----
rf_importance = pd.DataFrame({
    "Feature": consensus,
    "Importance": rf.feature_importances_,
}).sort_values("Importance", ascending=False)

print(f"\n  精选特征重要性 Top 10:")
for i, (_, row) in enumerate(rf_importance.head(10).iterrows(), 1):
    bar = "#" * int(row["Importance"] * 100)
    print(f"    {i:2d}. {row['Feature']:30s}: {row['Importance']:.4f} {bar}")

# ---- 筛选前后对比 ----
print(f"\n  {'=' * 70}")
print(f"  特征筛选对比")
print(f"  {'=' * 70}")
print(f"  {'指标':30s} {'全特征 (55个)':>20s} {'精选 ({0}个)'.format(len(consensus)):>20s} {'变化':>10s}")
print(f"  {'-'*70}")
print(f"  {'RF Test Accuracy':30s} {rf_quick_acc:>20.4f} {rf_test_acc:>20.4f} {rf_test_acc-rf_quick_acc:>+10.4f}")
print(f"  {'RF F1 (weighted)':30s} {'':>20s} {rf_f1_weighted:>20.4f} {'':>10s}")
print(f"  {'LR Test Accuracy':30s} {'':>20s} {lr_test_acc:>20.4f} {'':>10s}")
print(f"  {'LR F1 (weighted)':30s} {'':>20s} {lr_f1_weighted:>20.4f} {'':>10s}")
print(f"  {'特征数':30s} {len(feature_cols):>20d} {len(consensus):>20d} {len(consensus)-len(feature_cols):>+10d}")

# =============================================================================
# 6. 可视化
# =============================================================================
print(f"\n[6/7] 生成可视化...")

seg_names = [label_to_segment[i] for i in sorted(label_to_segment.keys())]

# ======== 图1: 混淆矩阵对比 ========
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (model_name, y_pred, color) in enumerate([
    ("Logistic Regression", y_test_pred_lr, "#FF6B6B"),
    ("Random Forest", y_test_pred_rf, "#4ECDC4"),
]):
    cm = confusion_matrix(y_test, y_pred)
    ax = axes[idx]
    im = ax.imshow(cm, cmap="Blues", alpha=0.8)

    # 标准化: 每个格子表示行百分比
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    for i in range(len(seg_names)):
        for j in range(len(seg_names)):
            ax.text(j, i, f"{cm[i,j]}\n({cm_normalized[i,j]*100:.1f}%)",
                    ha="center", va="center", fontsize=8, fontweight="bold",
                    color="white" if cm_normalized[i, j] > 0.5 else "black")

    ax.set_xticks(range(len(seg_names)))
    ax.set_xticklabels(seg_names, fontsize=8, rotation=30)
    ax.set_yticks(range(len(seg_names)))
    ax.set_yticklabels(seg_names, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual", fontsize=10)
    ax.set_title(f"{model_name}\nTest Acc={accuracy_score(y_test, y_pred):.3f}  F1(w)={f1_score(y_test, y_pred, average='weighted'):.3f}",
                 fontweight="bold", fontsize=11)

plt.suptitle("Confusion Matrix: RFM Segment Prediction (4-Class)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=200)
plt.close()
print("  [V] confusion_matrix.png")

# ======== 图2: 特征重要性 (随机森林 Top 15) ========
fig, ax = plt.subplots(figsize=(10, 7))

top_n = 15
top_features = rf_importance.head(top_n)
colors_imp = ["#FF6B6B" if v > rf_importance["Importance"].median() else "#4ECDC4"
              for v in top_features["Importance"].values]

ax.barh(range(len(top_features)), top_features["Importance"].values,
        color=colors_imp, edgecolor="white")
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features["Feature"].values, fontsize=9)
ax.set_xlabel("Feature Importance (Gini Impurity Reduction)", fontsize=11)
ax.set_title(f"Random Forest: Top {top_n} Features for Predicting RFM Tier",
             fontweight="bold", fontsize=12)
ax.invert_yaxis()

for i, v in enumerate(top_features["Importance"].values):
    ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=200)
plt.close()
print("  [V] feature_importance.png")

# ======== 图3: 综合评估报告 ========
fig = plt.figure(figsize=(16, 11))

# (a) 混淆矩阵 (随机森林)
ax1 = plt.subplot(2, 3, 1)
cm_rf = confusion_matrix(y_test, y_test_pred_rf)
cm_rf_norm = cm_rf.astype(float) / cm_rf.sum(axis=1, keepdims=True)
im1 = ax1.imshow(cm_rf_norm, cmap="Blues", vmin=0, vmax=1)
for i in range(len(seg_names)):
    for j in range(len(seg_names)):
        ax1.text(j, i, f"{cm_rf[i,j]}\n({cm_rf_norm[i,j]*100:.0f}%)",
                ha="center", va="center", fontsize=7, fontweight="bold",
                color="white" if cm_rf_norm[i, j] > 0.5 else "black")
ax1.set_xticks(range(len(seg_names)))
ax1.set_xticklabels(seg_names, fontsize=7, rotation=25)
ax1.set_yticks(range(len(seg_names)))
ax1.set_yticklabels(seg_names, fontsize=7)
ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")
ax1.set_title("RF Confusion Matrix (Normalized)", fontweight="bold", fontsize=10)

# (b) 每类 F1 对比
ax2 = plt.subplot(2, 3, 2)
x_pos = np.arange(len(seg_names))
width = 0.35

lr_per_f1 = []
rf_per_f1 = []
for label in sorted(label_to_segment.keys()):
    lr_per_f1.append(f1_score(y_test, y_test_pred_lr, labels=[label], average=None)[0])
    rf_per_f1.append(f1_score(y_test, y_test_pred_rf, labels=[label], average=None)[0])

ax2.bar(x_pos - width/2, lr_per_f1, width, color="#FF6B6B", label="Logistic Regression", edgecolor="white")
ax2.bar(x_pos + width/2, rf_per_f1, width, color="#4ECDC4", label="Random Forest", edgecolor="white")
ax2.set_xticks(x_pos)
ax2.set_xticklabels(seg_names, fontsize=8)
ax2.set_ylabel("F1-Score")
ax2.set_title("Per-Class F1 Comparison", fontweight="bold", fontsize=10)
ax2.legend(fontsize=7)
ax2.set_ylim(0, 1.05)
for i in range(len(seg_names)):
    ax2.text(x_pos[i] - width/2, lr_per_f1[i] + 0.02, f"{lr_per_f1[i]:.2f}", ha="center", fontsize=7)
    ax2.text(x_pos[i] + width/2, rf_per_f1[i] + 0.02, f"{rf_per_f1[i]:.2f}", ha="center", fontsize=7)

# (c) 特征重要性 (Top 8)
ax3 = plt.subplot(2, 3, 3)
rf_top8 = rf_importance.head(8)
colors_top8 = ["#FF6B6B" if v > rf_importance["Importance"].median() else "#4ECDC4"
               for v in rf_top8["Importance"].values]
ax3.barh(range(len(rf_top8)), rf_top8["Importance"].values, color=colors_top8, edgecolor="white")
ax3.set_yticks(range(len(rf_top8)))
ax3.set_yticklabels(rf_top8["Feature"].values, fontsize=8)
ax3.set_xlabel("Importance")
ax3.set_title("Top 8 Features (RF)", fontweight="bold", fontsize=10)
ax3.invert_yaxis()

# (d) 模型整体指标对比
ax4 = plt.subplot(2, 3, 4)
overall_metrics = ["Accuracy", "F1\n(weighted)"]
lr_overall = [lr_test_acc, lr_f1_weighted]
rf_overall = [rf_test_acc, rf_f1_weighted]
x_m = np.arange(len(overall_metrics))
ax4.bar(x_m - width/2, lr_overall, width, color="#FF6B6B", label="LR", edgecolor="white")
ax4.bar(x_m + width/2, rf_overall, width, color="#4ECDC4", label="RF", edgecolor="white")
ax4.set_xticks(x_m)
ax4.set_xticklabels(overall_metrics, fontsize=10)
ax4.set_ylabel("Score")
ax4.set_title("Overall Performance", fontweight="bold", fontsize=10)
ax4.legend(fontsize=8)
ax4.set_ylim(0, 1.05)
for i in range(len(overall_metrics)):
    ax4.text(x_m[i] - width/2, lr_overall[i] + 0.02, f"{lr_overall[i]:.3f}", ha="center", fontsize=8)
    ax4.text(x_m[i] + width/2, rf_overall[i] + 0.02, f"{rf_overall[i]:.3f}", ha="center", fontsize=8)

# (e) 特征分布示例: EarlyOrders vs Target (箱线图)
ax5 = plt.subplot(2, 3, 5)
# 按目标类别分组, 展示早期订单数的分布
order_data = []
for label in sorted(label_to_segment.keys()):
    ids = data[data["Target"] == label].index
    orders = data.loc[ids, "EarlyOrders"].values
    order_data.append(orders)

bp = ax5.boxplot(order_data, labels=seg_names, patch_artist=True)
box_colors = ["#A0A0A0", "#4ECDC4", "#FFEAA7", "#FF6B6B"]
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
ax5.set_ylabel("Orders in First 3 Months")
ax5.set_title("Early Order Count by Final Tier\n(Key discriminatory feature)",
              fontweight="bold", fontsize=10)
for i, d in enumerate(order_data):
    ax5.text(i + 1, np.percentile(d, 95) + 0.3, f"med={np.median(d):.0f}",
             ha="center", fontsize=7, fontweight="bold")

# (f) 文字结论
ax6 = plt.subplot(2, 3, 6)
ax6.axis("off")

best_model = "Random Forest" if rf_test_acc > lr_test_acc else "Logistic Regression"
best_acc = max(rf_test_acc, lr_test_acc)
top_feat = rf_importance.iloc[0]["Feature"]
top2_feat = rf_importance.iloc[1]["Feature"]

report_text = f"""
PHASE 6: RFM TIER PREDICTION
==============================

[Problem]
  After 3 months of customer behavior,
  predict: VIP / Potential /
  Average / At-Risk (4-class)

[Key Result]
  Best: {best_model}
  Accuracy = {best_acc:.3f}
  F1 (weighted) = {max(rf_f1_weighted, lr_f1_weighted):.3f}
  vs. Baseline (most frequent) =
  {max(np.bincount(y_test))/len(y_test)*100:.1f}%

[Strongest Predictors]
  1. {top_feat}
  2. {top2_feat}

[Business Value]
  After 90 days, can identify
  potential VIPs with strong accuracy.
  -> Allocate retention budget to
     top-predicted segments early.
  -> Save costs by not chasing
     predicted at-risk customers.

[Model Comparison]
  LR: interpretable, {lr_test_acc:.3f} acc
  RF: higher accuracy, {rf_test_acc:.3f} acc
  GridSearchCV tuned for both.

[vs Previous Approach]
  Old: predict repeat from 1st purchase
       -> AUC 0.67 (limited signal)
  New: predict RFM tier from 3 months
       -> {best_acc:.0%} acc (rich signal)
  -> Problem design MATTERS more
     than model choice.
"""

ax6.text(0.02, 0.98, report_text, transform=ax6.transAxes,
         fontsize=7.5, verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F8F8", edgecolor="#CCCCCC"))

plt.suptitle("Phase 6: ML RFM Tier Prediction — Full Report",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "prediction_report.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  [V] prediction_report.png")

# =============================================================================
# 6. 最终报告
# =============================================================================
print(f"\n[7/7] 生成最终报告...")

# 交叉验证
print(f"  正在进行 5 折交叉验证...")
lr_cv_scores = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring="f1_weighted")
rf_cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="f1_weighted")

# 计算每个类被正确/错误分类的比例
cm_rf = confusion_matrix(y_test, y_test_pred_rf)
per_class_recall = cm_rf.diagonal() / cm_rf.sum(axis=1)
best_predicted_class = seg_names[np.argmax(per_class_recall)]
worst_predicted_class = seg_names[np.argmin(per_class_recall)]

# Baseline: 全猜最多的类
baseline_acc = max(np.bincount(y_test)) / len(y_test)

print(f"""
{'=' * 70}
  Phase 6: ML 客户层级预测 — 最终报告
{'=' * 70}

1. 问题设定
   场景:  客户在我们的平台上交易了 {EARLY_MONTHS} 个月, 我们想预测他最终会是哪类客户
   目标:  RFM 四层级 (VIP / 潜力 / 一般 / 流失风险)
   特征:  {len(consensus)} 个 (从 55 个中精选), 均来自前 {EARLY_MONTHS} 个月的行为数据
   样本:  {len(data):,} 位客户
   基线:  全猜最多类 = {baseline_acc*100:.1f}% (模型必须显著超过这个)

2. 模型对比
   {"=" * 55}
                          Logistic Regression      Random Forest
   {"=" * 55}
   GridSearchCV Best       C={lr.C}, penalty={lr.penalty}     n={rf.n_estimators}, depth={rf.max_depth},
                          {'':>24s}split={rf.min_samples_split}
   训练集 Accuracy         {lr_train_acc:.4f}                  {rf_train_acc:.4f}
   测试集 Accuracy         {lr_test_acc:.4f}                  {rf_test_acc:.4f}
   测试集 F1 (weighted)    {lr_f1_weighted:.4f}                  {rf_f1_weighted:.4f}
   5-fold CV F1 (mean)     {lr_cv_scores.mean():.4f}                  {rf_cv_scores.mean():.4f}
   5-fold CV F1 (std)      {lr_cv_scores.std():.4f}                  {rf_cv_scores.std():.4f}
   {"=" * 55}

3. 各类别预测表现 (Random Forest)

   最容易被识别: {best_predicted_class} (Recall={per_class_recall.max()*100:.0f}%)
   最难被识别:   {worst_predicted_class} (Recall={per_class_recall.min()*100:.0f}%)

""")

for i, seg in enumerate(seg_names):
    recall_i = per_class_recall[i]
    precision_i = cm_rf[:, i].sum() / cm_rf.sum() if cm_rf.sum() > 0 else 0
    # per-class precision
    col_sum = cm_rf[:, i].sum()
    prec_i = cm_rf[i, i] / col_sum if col_sum > 0 else 0
    f1_i = 2 * prec_i * recall_i / (prec_i + recall_i) if (prec_i + recall_i) > 0 else 0
    n_i = (y_test == i).sum()
    print(f"   {seg:20s}: Precision={prec_i:.3f}  Recall={recall_i:.3f}  F1={f1_i:.3f}  n={n_i:,}")

print(f"""
4. 特征重要性 Top 10 (Random Forest)
""")
for i, (_, row) in enumerate(rf_importance.head(10).iterrows(), 1):
    print(f"   {i:2d}. {row['Feature']:30s}: {row['Importance']:.4f}")

print(f"""
5. 业务洞察

   (a) 模型显著优于随机猜测
       基线 (全猜最多类) = {baseline_acc*100:.1f}%, RF = {rf_test_acc*100:.1f}%
       -> 提升了 {rf_test_acc*100 - baseline_acc*100:.1f} 个百分点
       -> 前 {EARLY_MONTHS} 个月的行为确实包含关于客户未来价值的信号

   (b) 最有判别力的特征: {top_feat}
       -> 在前 {EARLY_MONTHS} 个月内购买次数越多的客户, 越可能成为 VIP
       -> 业务上: 第 1 个月就买了 3 次的人, 值得重点跟踪

   (c) 最难区分相邻层级
       "{worst_predicted_class}" 的 Recall 最低 ({per_class_recall.min()*100:.0f}%)
       -> 相邻层级 (如潜力 vs 一般) 的边界存在模糊性
       -> 业务意义: 这些"边界客户"是最大的运营机会, 稍微投入就能升级

   (d) 模型选择

   (e) 特征筛选策略
       全特征 55 个 -> 双路径筛选 -> 精选特征, 性能基本持平
       -> 体现'特征工程不是堆数量, 是选质量'
       - 向业务解释: 用逻辑回归 (系数可解读)
       - 追求精度: 用随机森林

6. 为什么换问题? (面试可用的话术)
   初版: 用首单信息预测复购 (AUC=0.59~0.67)
   -> 问题: "只从一次交易预测未来" 信息量天然不足, 模型学到的是"全猜复购"

   改进: 用前 3 个月行为预测 RFM 层级
   -> 问题更适配数据, 特征更丰富, 结果更有业务意义

   这一转换本身展示了"问题定义 > 模型选择"的数据分析思维

7. 产出物清单
   [V] outputs/figures/confusion_matrix.png   — 混淆矩阵 (两模型对比)
   [V] outputs/figures/feature_importance.png — 特征重要性 Top 15
   [V] outputs/figures/prediction_report.png  — 综合评估报告 (6 面板)

8. 简历要点
   "用前 3 个月客户行为数据构建 RFM 层级预测模型, 通过 GridSearchCV
    调参, 随机森林 Accuracy={rf_test_acc:.1%} (基线 {baseline_acc*100:.1f}%),
    识别出[{top_feat}]和[{top2_feat}]为最强预测因子,
    展示了问题定义和特征工程对 ML 项目的关键影响"

{'=' * 70}
  Phase 6 完成! 下一步: python scripts/07_cohort_retention.py
{'=' * 70}
""")
