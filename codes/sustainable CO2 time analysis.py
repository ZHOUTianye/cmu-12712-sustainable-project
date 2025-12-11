import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 第一部分：计算一个电池的排放
# --- 1. 构建小型数据集 ---

# -----------------------------
# 1. 输入参数（文献数据）
# -----------------------------

# Li₂CO₃ emission factors (kg CO2 per kg Li2CO3)
Li_factors = [4.06, 15]

# Co metal emission factors (kg CO2 per kg Co)
Co_factors = [24, 26, 28]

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
# 2. 生成数据集（X + y）
# -----------------------------

data = []
for li_factor in Li_factors:
    for co_factor in Co_factors:
        for cap in packs:
            for chem in chemistries:

                Li_intensity = chemistry_data[chem]["Li_int"]
                Co_intensity = chemistry_data[chem]["Co_int"]

                # 上游排放 CO2（kg/vehicle）
                upstream = (Li_intensity * cap * li_factor) + (Co_intensity * cap * co_factor)

                # one-hot
                chem_111 = 1 if chem == "NMC111" else 0
                chem_622 = 1 if chem == "NMC622" else 0
                chem_811 = 1 if chem == "NMC811" else 0
                chem_955 = 1 if chem == "NMC955" else 0

                data.append([
                    li_factor, co_factor, cap,
                    chem_111, chem_622, chem_811, chem_955,
                    Li_intensity, Co_intensity,
                    upstream
                ])

columns = [
    "Li_factor", "Co_factor", "Capacity",
    "NMC111", "NMC622", "NMC811", "NMC955",
    "Li_intensity", "Co_intensity",
    "Upstream_CO2"
]

df = pd.DataFrame(data, columns=columns)




# --- 2. 划分训练数据 ---
X = df[["Li_factor","Co_factor","Capacity","NMC111","NMC622","NMC811","NMC955"]]
y = df["Upstream_CO2"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# --- 3. 训练线性回归模型 ---
model = LinearRegression()
model.fit(X_train, y_train)

print("模型系数：", model.coef_)
print("模型截距：", model.intercept_)
print("R^2:", model.score(X_test, y_test))

# 第二部分：分析每年平均每辆车的碳排放趋势
# --- 1. 读取sustainable manual.csv数据 ---
print("\n" + "="*50)
print("第二部分：每年平均每辆车的碳排放趋势分析")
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

# --- 3. 计算三种因子组合下的排放 ---
# 定义三种因子组合
min_li_factor = min(Li_factors)  # 最小Li因子
min_co_factor = min(Co_factors)  # 最小Co因子
min_capacity = min(packs)  # 最小电池容量

max_li_factor = max(Li_factors)  # 最大Li因子
max_co_factor = max(Co_factors)  # 最大Co因子
max_capacity = max(packs)  # 最大电池容量

avg_li_factor = np.mean(Li_factors)  # 平均Li因子
avg_co_factor = np.mean(Co_factors)  # 平均Co因子
avg_capacity = np.mean(packs)  # 平均电池容量

print(f"\n使用的因子组合：")
print(f"  最小组合: Li={min_li_factor:.2f}, Co={min_co_factor:.2f}, Capacity={min_capacity:.1f} kWh")
print(f"  平均组合: Li={avg_li_factor:.2f}, Co={avg_co_factor:.2f}, Capacity={avg_capacity:.1f} kWh")
print(f"  最大组合: Li={max_li_factor:.2f}, Co={max_co_factor:.2f}, Capacity={max_capacity:.1f} kWh")

# 计算三种组合下每种化学类型的排放
def calculate_chemistry_emissions(li_factor, co_factor, capacity):
    """计算给定因子组合下各化学类型的排放"""
    emissions = {}
    for chem in chemistries:
        chem_111 = 1 if chem == "NMC111" else 0
        chem_622 = 1 if chem == "NMC622" else 0
        chem_811 = 1 if chem == "NMC811" else 0
        chem_955 = 1 if chem == "NMC955" else 0
        
        X_pred = pd.DataFrame([[li_factor, co_factor, capacity, 
                                chem_111, chem_622, chem_811, chem_955]],
                              columns=["Li_factor", "Co_factor", "Capacity", 
                                       "NMC111", "NMC622", "NMC811", "NMC955"])
        emission = model.predict(X_pred)[0]
        emissions[chem] = emission
    # Others类型使用NMC811的排放（作为近似值）
    emissions["Others"] = emissions["NMC811"]
    return emissions

# 计算三种组合的排放
min_chemistry_emissions = calculate_chemistry_emissions(min_li_factor, min_co_factor, min_capacity)
avg_chemistry_emissions = calculate_chemistry_emissions(avg_li_factor, avg_co_factor, avg_capacity)
max_chemistry_emissions = calculate_chemistry_emissions(max_li_factor, max_co_factor, max_capacity)

print(f"\n各化学类型在不同组合下的排放 (kg CO2/vehicle):")
print(f"{'化学类型':<10} {'最小组合':<12} {'平均组合':<12} {'最大组合':<12}")
for chem in chemistries:
    min_val = min_chemistry_emissions[chem]
    avg_val = avg_chemistry_emissions[chem]
    max_val = max_chemistry_emissions[chem]
    # 如果出现负值，添加说明
    if min_val < 0:
        print(f"{chem:<10} {min_val:<12.2f}* {avg_val:<12.2f} {max_val:<12.2f}")
    else:
        print(f"{chem:<10} {min_val:<12.2f} {avg_val:<12.2f} {max_val:<12.2f}")

# 检查是否有负值
if any(v < 0 for v in min_chemistry_emissions.values()):
    print("\n*注：最小组合下某些化学类型出现负值，这是线性回归模型在极端参数下的预测结果，")
    print("  在实际应用中，排放值应通过其他方法进行边界约束。")

# --- 4. 计算每年平均每辆车的碳排放（三种组合） ---
def calculate_annual_emissions(chemistry_emissions_dict):
    """根据给定的化学类型排放字典计算每年的平均排放"""
    annual_emissions = []
    for i, year in enumerate(years):
        # 获取该年的flow share
        nmc111_share = flow_shares["NMC111"].iloc[i] if "NMC111" in flow_shares else 0
        nmc622_share = flow_shares["NMC622"].iloc[i] if "NMC622" in flow_shares else 0
        nmc811_share = flow_shares["NMC811"].iloc[i] if "NMC811" in flow_shares else 0
        nmc955_share = flow_shares["NMC955"].iloc[i] if "NMC955" in flow_shares else 0
        others_share = flow_shares["Others"].iloc[i] if "Others" in flow_shares else 0
        
        # 计算加权平均排放
        avg_emission = (nmc111_share * chemistry_emissions_dict["NMC111"] +
                       nmc622_share * chemistry_emissions_dict["NMC622"] +
                       nmc811_share * chemistry_emissions_dict["NMC811"] +
                       nmc955_share * chemistry_emissions_dict["NMC955"] +
                       others_share * chemistry_emissions_dict["Others"])
        
        annual_emissions.append(avg_emission)
    return annual_emissions

# 计算三种组合的年度排放
annual_avg_emissions_min = calculate_annual_emissions(min_chemistry_emissions)
annual_avg_emissions_avg = calculate_annual_emissions(avg_chemistry_emissions)
annual_avg_emissions_max = calculate_annual_emissions(max_chemistry_emissions)

# 保留平均组合作为主要结果
annual_avg_emissions = annual_avg_emissions_avg

# --- 5. 创建结果DataFrame并保存 ---
results_df = pd.DataFrame({
    "年份": years,
    "平均每辆车碳排放(kg CO2/vehicle)": annual_avg_emissions,
    "最小组合排放(kg CO2/vehicle)": annual_avg_emissions_min,
    "最大组合排放(kg CO2/vehicle)": annual_avg_emissions_max,
    "NMC111_share": [flow_shares["NMC111"].iloc[i] if "NMC111" in flow_shares else 0 for i in range(len(years))],
    "NMC622_share": [flow_shares["NMC622"].iloc[i] if "NMC622" in flow_shares else 0 for i in range(len(years))],
    "NMC811_share": [flow_shares["NMC811"].iloc[i] if "NMC811" in flow_shares else 0 for i in range(len(years))],
    "NMC955_share": [flow_shares["NMC955"].iloc[i] if "NMC955" in flow_shares else 0 for i in range(len(years))],
    "Others_share": [flow_shares["Others"].iloc[i] if "Others" in flow_shares else 0 for i in range(len(years))]
})

print("\n" + "="*50)
print("每年平均每辆车的碳排放趋势：")
print("="*50)
print(results_df[["年份", "平均每辆车碳排放(kg CO2/vehicle)"]].to_string(index=False))

# 保存结果到CSV
results_df.to_csv("annual_avg_emission_per_vehicle.csv", index=False, encoding='utf-8-sig')
print(f"\n结果已保存到: annual_avg_emission_per_vehicle.csv")

# --- 6. 可视化趋势（三条线：最小、平均、最大） ---
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # 只显示2020年及之后的数据
    mask_2020_plus = years >= 2020
    years_filtered = years[mask_2020_plus]
    annual_avg_emissions_min_filtered = np.array(annual_avg_emissions_min)[mask_2020_plus]
    annual_avg_emissions_avg_filtered = np.array(annual_avg_emissions_avg)[mask_2020_plus]
    annual_avg_emissions_max_filtered = np.array(annual_avg_emissions_max)[mask_2020_plus]
    
    plt.figure(figsize=(14, 8))
    
    # 绘制三条线（仅2020年及之后）
    plt.plot(years_filtered, annual_avg_emissions_min_filtered, 
             marker='s', linewidth=2.5, markersize=5, 
             label=f'Minimum Scenario (Li={min_li_factor:.2f}, Co={min_co_factor:.2f}, Cap={min_capacity:.0f}kWh)',
             color='#2ecc71', linestyle='-', alpha=0.8)
    
    plt.plot(years_filtered, annual_avg_emissions_avg_filtered, 
             marker='o', linewidth=2.5, markersize=6, 
             label=f'Average Scenario (Li={avg_li_factor:.2f}, Co={avg_co_factor:.2f}, Cap={avg_capacity:.0f}kWh)',
             color='#3498db', linestyle='-', alpha=0.9)
    
    plt.plot(years_filtered, annual_avg_emissions_max_filtered, 
             marker='^', linewidth=2.5, markersize=5, 
             label=f'Maximum Scenario (Li={max_li_factor:.2f}, Co={max_co_factor:.2f}, Cap={max_capacity:.0f}kWh)',
             color='#e74c3c', linestyle='-', alpha=0.8)
    
    # 填充上下限之间的区域
    plt.fill_between(years_filtered, annual_avg_emissions_min_filtered, annual_avg_emissions_max_filtered, 
                     alpha=0.2, color='gray', label='Uncertainty Range')
    
    plt.xlabel('Year', fontsize=13, fontweight='bold')
    plt.ylabel('Average CO2 Emissions per Vehicle (kg CO2/vehicle)', fontsize=13, fontweight='bold')
    plt.title('Annual Average CO2 Emissions per Vehicle Trend (2020-2050)\n(Comparison of Three Factor Combinations)', fontsize=15, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=11, framealpha=0.9, shadow=True)
    plt.xticks(rotation=45, ha='right')
    
    # 添加一些关键年份的标注（基于过滤后的数据）
    min_idx_filtered = np.argmin(annual_avg_emissions_avg_filtered)
    max_idx_filtered = np.argmax(annual_avg_emissions_avg_filtered)
    plt.annotate(f'Minimum Point\n{years_filtered[min_idx_filtered]}', 
                xy=(years_filtered[min_idx_filtered], annual_avg_emissions_avg_filtered[min_idx_filtered]),
                xytext=(10, 20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=9)
    
    plt.tight_layout()
    plt.savefig('annual_avg_emission_trend.png', dpi=300, bbox_inches='tight')
    print("趋势图已保存到: annual_avg_emission_trend.png (仅显示2020年及之后的数据)")
    plt.show()
except ImportError:
    print("\n注意：未安装matplotlib，跳过可视化")
except Exception as e:
    print(f"\n可视化时出错: {e}")

# --- 7. 统计分析 ---
print("\n" + "="*50)
print("统计分析（平均组合）：")
print("="*50)
print(f"最低排放年份: {years[np.argmin(annual_avg_emissions)]} ({min(annual_avg_emissions):.2f} kg CO2/vehicle)")
print(f"最高排放年份: {years[np.argmax(annual_avg_emissions)]} ({max(annual_avg_emissions):.2f} kg CO2/vehicle)")
print(f"平均排放: {np.mean(annual_avg_emissions):.2f} kg CO2/vehicle")
print(f"排放变化趋势: {annual_avg_emissions[-1] - annual_avg_emissions[0]:.2f} kg CO2/vehicle ({((annual_avg_emissions[-1] - annual_avg_emissions[0])/annual_avg_emissions[0]*100):.1f}%)")

print("\n" + "="*50)
print("三种组合对比：")
print("="*50)
print(f"{'指标':<20} {'最小组合':<15} {'平均组合':<15} {'最大组合':<15}")
print(f"{'初始年(2011)':<20} {annual_avg_emissions_min[0]:<15.2f} {annual_avg_emissions_avg[0]:<15.2f} {annual_avg_emissions_max[0]:<15.2f}")
print(f"{'最终年(2050)':<20} {annual_avg_emissions_min[-1]:<15.2f} {annual_avg_emissions_avg[-1]:<15.2f} {annual_avg_emissions_max[-1]:<15.2f}")
print(f"{'平均值':<20} {np.mean(annual_avg_emissions_min):<15.2f} {np.mean(annual_avg_emissions_avg):<15.2f} {np.mean(annual_avg_emissions_max):<15.2f}")
print(f"{'变化幅度':<20} {annual_avg_emissions_min[-1]-annual_avg_emissions_min[0]:<15.2f} {annual_avg_emissions_avg[-1]-annual_avg_emissions_avg[0]:<15.2f} {annual_avg_emissions_max[-1]-annual_avg_emissions_max[0]:<15.2f}")
print(f"{'不确定性范围':<20} {max(annual_avg_emissions_max)-min(annual_avg_emissions_min):<15.2f} (最大差值)")
