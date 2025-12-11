import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 第一部分：计算一个电池的水耗
# --- 1. 构建小型数据集 ---

# -----------------------------
# 1. 输入参数（文献数据 —— 换成水耗强度 m³/kg）
# -----------------------------

# Li₂CO₃ water consumption factors (m³ per kg Li2CO3)
# 从文献区间中选取三档位
Li_water_factors = [0.10, 0.30, 0.80]   # low / mid / high

# Co metal water consumption (m³ per kg Co)
# 来自 Cobalt Institute Blue Water Consumption = 992 kg water/kg Co → 0.992 m³/kg Co
Co_water_factors = [0.992]  # 只有一个值，不分区间

# EV battery sizes (kWh)
packs = [60, 80, 100]

# Chemistry-specific material intensities (kg/kWh)
# Source: IEA Global EV Outlook 2018 & Argonne Battery Cost Model
chemistry_data = {
    "NMC111": {"Li_int": 0.15, "Co_int": 0.40},
    "NMC622": {"Li_int": 0.13, "Co_int": 0.19},
    "NMC811": {"Li_int": 0.11, "Co_int": 0.09},
    "NMC955": {"Li_int": 0.11, "Co_int": 0.045}
}

chemistries = list(chemistry_data.keys())

# -----------------------------
# 2. 生成数据集（X + y） —— 只把排放换成水耗 (m³/vehicle)
# -----------------------------

data = []
for li_factor in Li_water_factors:
    for co_factor in Co_water_factors:
        for cap in packs:
            for chem in chemistries:

                Li_intensity = chemistry_data[chem]["Li_int"]
                Co_intensity = chemistry_data[chem]["Co_int"]

                # 上游水耗 (m³/vehicle)
                upstream_water = (
                    Li_intensity * cap * li_factor +
                    Co_intensity * cap * co_factor
                )

                # one-hot chemistry
                chem_111 = 1 if chem == "NMC111" else 0
                chem_622 = 1 if chem == "NMC622" else 0
                chem_811 = 1 if chem == "NMC811" else 0
                chem_955 = 1 if chem == "NMC955" else 0

                data.append([
                    li_factor, co_factor, cap,
                    chem_111, chem_622, chem_811, chem_955,
                    Li_intensity, Co_intensity,
                    upstream_water
                ])

columns = [
    "Li_factor", "Co_factor", "Capacity",
    "NMC111", "NMC622", "NMC811", "NMC955",
    "Li_intensity", "Co_intensity",
    "Upstream_Water"
]

df = pd.DataFrame(data, columns=columns)




# --- 2. 划分训练数据 ---
X = df[["Li_factor", "Co_factor", "Capacity", "NMC111", "NMC622", "NMC811", "NMC955"]]
y = df["Upstream_Water"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# --- 3. 训练线性回归模型 ---
model = LinearRegression()
model.fit(X_train, y_train)

print("\n========= 水耗回归模型 (m³/vehicle) =========")
print("模型系数：", model.coef_)
print("模型截距：", model.intercept_)
print("R²:", model.score(X_test, y_test))

# 第二部分：每年平均每辆车的水耗趋势
# --- 1. 读取sustainable manual.csv数据 ---
print("\n" + "="*50)
print("第二部分：每年平均每辆车的水耗趋势分析")
print("="*50)

manual_df = pd.read_csv("sustainable manual.csv")

# --- 2. 提取flow share数据列 ---
flow_share_cols = {
    "NMC111": "实际生产的NMC111 flow share",
    "NMC622": "实际生产的NMC622 flow share", 
    "NMC811": "实际生产的NMC811flow share",
    "NMC955": "实际生产的NMC955flow share",
    "Others": "实际生产的Others flow share"
}

# 提取年份和flow share数据
years = manual_df["年份"].values

# 处理flow share数据（将百分比字符串转换为数值）
flow_shares = {}
for chem, col in flow_share_cols.items():
    if col in manual_df.columns:
        # 移除百分号并转换为浮点数
        flow_shares[chem] = manual_df[col].str.rstrip('%').astype(float) / 100.0
        print(f"成功读取 {chem} flow share 数据")
    else:
        print(f"警告：未找到列 '{col}'，使用默认值0")
        flow_shares[chem] = pd.Series([0.0] * len(years))

# --- 3. 计算三种组合：min / avg / max ---
min_li_factor = min(Li_water_factors)
max_li_factor = max(Li_water_factors)
avg_li_factor = np.mean(Li_water_factors)

# Co 只有 1 个值，因此 min=avg=max
min_co_factor = max_co_factor = avg_co_factor = Co_water_factors[0]

min_capacity = min(packs)
max_capacity = max(packs)
avg_capacity = np.mean(packs)

print(f"\n使用的因子组合：")
print(f"  最小组合: Li={min_li_factor:.2f}, Co={min_co_factor:.2f}, Capacity={min_capacity:.1f} kWh")
print(f"  平均组合: Li={avg_li_factor:.2f}, Co={avg_co_factor:.2f}, Capacity={avg_capacity:.1f} kWh")
print(f"  最大组合: Li={max_li_factor:.2f}, Co={max_co_factor:.2f}, Capacity={max_capacity:.1f} kWh")

# 计算三种组合下每种化学类型的水耗
def calculate_chemistry_water(li_factor, co_factor, capacity):
    """计算给定因子组合下各化学类型的水耗"""
    water = {}
    for chem in chemistries:
        chem_111 = 1 if chem == "NMC111" else 0
        chem_622 = 1 if chem == "NMC622" else 0
        chem_811 = 1 if chem == "NMC811" else 0
        chem_955 = 1 if chem == "NMC955" else 0
        
        X_pred = pd.DataFrame([[li_factor, co_factor, capacity,
                                chem_111, chem_622, chem_811, chem_955]],
                              columns=["Li_factor","Co_factor","Capacity",
                                       "NMC111","NMC622","NMC811","NMC955"])
        water[chem] = model.predict(X_pred)[0]
    water["Others"] = water["NMC811"]  # 近似处理
    return water

min_chem = calculate_chemistry_water(min_li_factor, min_co_factor, min_capacity)
avg_chem = calculate_chemistry_water(avg_li_factor, avg_co_factor, avg_capacity)
max_chem = calculate_chemistry_water(max_li_factor, max_co_factor, max_capacity)

# --- 4. 年度加权平均水耗 ---
def calc_annual_water(chem_dict):
    annual = []
    for i in range(len(years)):
        avg_w = (
            flow_shares["NMC111"].iloc[i] * chem_dict["NMC111"] +
            flow_shares["NMC622"].iloc[i] * chem_dict["NMC622"] +
            flow_shares["NMC811"].iloc[i] * chem_dict["NMC811"] +
            flow_shares["NMC955"].iloc[i] * chem_dict["NMC955"] +
            flow_shares["Others"].iloc[i] * chem_dict["Others"]
        )
        annual.append(avg_w)
    return annual

annual_min = calc_annual_water(min_chem)
annual_avg = calc_annual_water(avg_chem)
annual_max = calc_annual_water(max_chem)

# --- 5. 创建结果DataFrame并保存 ---
results_df = pd.DataFrame({
    "年份": years,
    "平均每辆车水耗(m³/vehicle)": annual_avg,
    "最小组合水耗(m³/vehicle)": annual_min,
    "最大组合水耗(m³/vehicle)": annual_max,
    "NMC111_share": [flow_shares["NMC111"].iloc[i] if "NMC111" in flow_shares else 0 for i in range(len(years))],
    "NMC622_share": [flow_shares["NMC622"].iloc[i] if "NMC622" in flow_shares else 0 for i in range(len(years))],
    "NMC811_share": [flow_shares["NMC811"].iloc[i] if "NMC811" in flow_shares else 0 for i in range(len(years))],
    "NMC955_share": [flow_shares["NMC955"].iloc[i] if "NMC955" in flow_shares else 0 for i in range(len(years))],
    "Others_share": [flow_shares["Others"].iloc[i] if "Others" in flow_shares else 0 for i in range(len(years))]
})

print("\n每年平均水耗 (m³/vehicle)：")
for y, v in zip(years, annual_avg):
    print(f"{y}: {v:.2f}")

print("\n最低水耗年份：", years[np.argmin(annual_avg)], f"({min(annual_avg):.2f} m³/vehicle)")
print("最高水耗年份：", years[np.argmax(annual_avg)], f"({max(annual_avg):.2f} m³/vehicle)")
print("平均水耗：", np.mean(annual_avg), "m³/vehicle")
print("变化趋势：", annual_avg[-1] - annual_avg[0], "m³/vehicle")

print("\n" + "="*50)
print("每年平均每辆车的水耗趋势：")
print("="*50)
print(results_df[["年份", "平均每辆车水耗(m³/vehicle)"]].to_string(index=False))

# 保存结果到CSV
results_df.to_csv("annual_avg_water_per_vehicle.csv", index=False, encoding='utf-8-sig')
print(f"\n结果已保存到: annual_avg_water_per_vehicle.csv")

# --- 6. 可视化趋势（三条线：最小、平均、最大） ---
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # 只显示2020年及之后的数据
    mask_2020_plus = years >= 2020
    years_filtered = years[mask_2020_plus]
    annual_min_filtered = np.array(annual_min)[mask_2020_plus]
    annual_avg_filtered = np.array(annual_avg)[mask_2020_plus]
    annual_max_filtered = np.array(annual_max)[mask_2020_plus]
    
    plt.figure(figsize=(14, 8))
    
    # 绘制三条线（仅2020年及之后）
    plt.plot(years_filtered, annual_min_filtered, 
             marker='s', linewidth=2.5, markersize=5, 
             label=f'Minimum Scenario (Li={min_li_factor:.2f}, Co={min_co_factor:.2f}, Cap={min_capacity:.0f}kWh)',
             color='#2ecc71', linestyle='-', alpha=0.8)
    
    plt.plot(years_filtered, annual_avg_filtered, 
             marker='o', linewidth=2.5, markersize=6, 
             label=f'Average Scenario (Li={avg_li_factor:.2f}, Co={avg_co_factor:.2f}, Cap={avg_capacity:.0f}kWh)',
             color='#3498db', linestyle='-', alpha=0.9)
    
    plt.plot(years_filtered, annual_max_filtered, 
             marker='^', linewidth=2.5, markersize=5, 
             label=f'Maximum Scenario (Li={max_li_factor:.2f}, Co={max_co_factor:.2f}, Cap={max_capacity:.0f}kWh)',
             color='#e74c3c', linestyle='-', alpha=0.8)
    
    # 填充上下限之间的区域
    plt.fill_between(years_filtered, annual_min_filtered, annual_max_filtered, 
                     alpha=0.2, color='gray', label='Uncertainty Range')
    
    plt.xlabel('Year', fontsize=13, fontweight='bold')
    plt.ylabel('Average Water Consumption per Vehicle (m³/vehicle)', fontsize=13, fontweight='bold')
    plt.title('Annual Average Water Consumption per Vehicle Trend (2020-2050)\n(Comparison of Three Factor Combinations)', fontsize=15, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=11, framealpha=0.9, shadow=True)
    plt.xticks(rotation=45, ha='right')
    
    # 添加一些关键年份的标注（基于过滤后的数据）
    min_idx_filtered = np.argmin(annual_avg_filtered)
    max_idx_filtered = np.argmax(annual_avg_filtered)
    plt.annotate(f'Minimum Point\n{years_filtered[min_idx_filtered]}', 
                xy=(years_filtered[min_idx_filtered], annual_avg_filtered[min_idx_filtered]),
                xytext=(10, 20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=9)
    
    plt.tight_layout()
    plt.savefig('annual_avg_water_trend.png', dpi=300, bbox_inches='tight')
    print("趋势图已保存到: annual_avg_water_trend.png (仅显示2020年及之后的数据)")
    plt.show()
except ImportError:
    print("\n注意：未安装matplotlib，跳过可视化")
except Exception as e:
    print(f"\n可视化时出错: {e}")

# --- 7. 统计分析 ---
print("\n" + "="*50)
print("统计分析（平均组合）：")
print("="*50)
print(f"最低水耗年份: {years[np.argmin(annual_avg)]} ({min(annual_avg):.2f} m³/vehicle)")
print(f"最高水耗年份: {years[np.argmax(annual_avg)]} ({max(annual_avg):.2f} m³/vehicle)")
print(f"平均水耗: {np.mean(annual_avg):.2f} m³/vehicle")
print(f"水耗变化趋势: {annual_avg[-1] - annual_avg[0]:.2f} m³/vehicle ({((annual_avg[-1] - annual_avg[0])/annual_avg[0]*100):.1f}%)")

print("\n" + "="*50)
print("三种组合对比：")
print("="*50)
print(f"{'指标':<20} {'最小组合':<15} {'平均组合':<15} {'最大组合':<15}")
print(f"{'初始年(2011)':<20} {annual_min[0]:<15.2f} {annual_avg[0]:<15.2f} {annual_max[0]:<15.2f}")
print(f"{'最终年(2050)':<20} {annual_min[-1]:<15.2f} {annual_avg[-1]:<15.2f} {annual_max[-1]:<15.2f}")
print(f"{'平均值':<20} {np.mean(annual_min):<15.2f} {np.mean(annual_avg):<15.2f} {np.mean(annual_max):<15.2f}")
print(f"{'变化幅度':<20} {annual_min[-1]-annual_min[0]:<15.2f} {annual_avg[-1]-annual_avg[0]:<15.2f} {annual_max[-1]-annual_max[0]:<15.2f}")
print(f"{'不确定性范围':<20} {max(annual_max)-min(annual_min):<15.2f} (最大差值)")
