import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 第一部分：计算一个电池的能源消耗
# --- 1. 构建小型数据集 ---

# ============================================================
# 0. 从 Schenker (2025) Table 1 录入各站点 Li2CO3 过程能耗数据
#    E_process = heat (MJ) + power (kWh) * PEF
# ============================================================

PEF = 3.0  # 电力一次能源折算系数，3 MJ/kWh 是常见取值

li_sites = [
    #  site,                 technology,  heat(MJ), power(kWh)
    {"site": "Atacama",            "tech": "A", "heat": 18,  "power": 1.1},
    {"site": "Tres Quebradas",     "tech": "A", "heat": 24,  "power": 1.7},
    {"site": "Maricunga",          "tech": "A", "heat": 49,  "power": 1.6},
    {"site": "Sal de Vida",        "tech": "A", "heat": 13,  "power": 1.1},
    {"site": "Hombre Muerto North","tech": "A", "heat": 48,  "power": 1.3},
    {"site": "Cauchari-Olaroz",    "tech": "A", "heat": 24,  "power": 1.2},
    {"site": "Pastos Grandes",     "tech": "A", "heat": 18,  "power": 2.5},

    {"site": "Olaroz",             "tech": "B", "heat": 9,   "power": 1.2},
    {"site": "Silver Peak",        "tech": "B", "heat": 8,   "power": 1.4},

    {"site": "Uyuni",              "tech": "C", "heat": 241, "power": 3.9},
    {"site": "Fenix",              "tech": "C", "heat": 352, "power": 4.2},
    {"site": "Rio Grande",         "tech": "C", "heat": 388, "power": 4.2},
    {"site": "Centenario",         "tech": "C", "heat": 387, "power": 4.3},
    {"site": "Rincon",             "tech": "C", "heat": 430, "power": 4.4},
    {"site": "Tolillar",           "tech": "C", "heat": 442, "power": 5.4},
    {"site": "Arizaro",            "tech": "C", "heat": 457, "power": 4.5},
    {"site": "Antofalla",          "tech": "C", "heat": 446, "power": 4.5},
    {"site": "Salinas Grandes",    "tech": "C", "heat": 524, "power": 4.6},
    {"site": "Kachi",              "tech": "C", "heat": 546, "power": 6.1},
    {"site": "Los Angeles",        "tech": "C", "heat": 561, "power": 4.8},
    {"site": "Pozuelos",           "tech": "C", "heat": 656, "power": 5.0},
    {"site": "Chaerhan",           "tech": "C", "heat": 465, "power": 10.0},
    {"site": "Qinghai Yiliping",   "tech": "C", "heat": 444, "power": 10.0},

    {"site": "Upper Rhine Graben", "tech": "D", "heat": 179, "power": 14.0},
    {"site": "Salton Sea",         "tech": "D", "heat": 172, "power": 13.8},
]

df_li = pd.DataFrame(li_sites)
df_li["E_process_MJkg"] = df_li["heat"] + df_li["power"] * PEF

# 按工艺 A/B/C/D 求平均过程能耗 (MJ/kg Li2CO3)
Li_energy_by_tech = df_li.groupby("tech")["E_process_MJkg"].mean().to_dict()

print("各工艺平均 Li2CO3 过程能耗 (MJ/kg)：")
for tech, val in Li_energy_by_tech.items():
    print(f"  Technology {tech}: {val:.2f} MJ/kg")

# ============================================================
# 1. Co 金属一次能源（Cobalt Institute 2020, cradle-to-gate）
# ============================================================

Co_energy = 561  # MJ/kg Co

# ============================================================
# 2. 电池化学体系材料强度（kg/kWh — IEA + Argonne）
# ============================================================

chemistry_data = {
    "NMC111": {"Li_int": 0.15, "Co_int": 0.40},
    "NMC622": {"Li_int": 0.13, "Co_int": 0.19},
    "NMC811": {"Li_int": 0.11, "Co_int": 0.09},
    "NMC955": {"Li_int": 0.11, "Co_int": 0.045},
}

chemistries = list(chemistry_data.keys())
packs = [60, 80, 100]  # kWh

# ============================================================
# 3. 用工艺平均 MJ/kg 构造 Upstream_Energy (MJ/vehicle) 数据集
# ============================================================

data = []

for li_tech, Li_MJkg in Li_energy_by_tech.items():
    for cap in packs:
        for chem in chemistries:
            Li_int = chemistry_data[chem]["Li_int"]
            Co_int = chemistry_data[chem]["Co_int"]

            # Li2CO3 部分能耗
            Li_energy_total = Li_int * cap * Li_MJkg  # (kg Li2CO3/kWh * kWh * MJ/kg)

            # Co 部分能耗
            Co_energy_total = Co_int * cap * Co_energy

            upstream_energy = Li_energy_total + Co_energy_total

            # 化学体系 one-hot
            chem_111 = 1 if chem == "NMC111" else 0
            chem_622 = 1 if chem == "NMC622" else 0
            chem_811 = 1 if chem == "NMC811" else 0
            chem_955 = 1 if chem == "NMC955" else 0

            data.append([
                li_tech,
                cap,
                chem_111, chem_622, chem_811, chem_955,
                Li_int, Co_int,
                upstream_energy,
            ])

columns = [
    "Li_tech", "Capacity",
    "NMC111", "NMC622", "NMC811", "NMC955",
    "Li_intensity", "Co_intensity",
    "Upstream_Energy",
]

df = pd.DataFrame(data, columns=columns)

# 把 Li_tech (A/B/C/D) 转为哑变量
df = pd.get_dummies(df, columns=["Li_tech"], prefix="LiTech", drop_first=True)

# --- 2. 划分训练数据 ---
feature_cols = [
    "Capacity", "NMC111", "NMC622", "NMC811", "NMC955",
] + [c for c in df.columns if c.startswith("LiTech_")]

X = df[feature_cols]
y = df["Upstream_Energy"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# --- 3. 训练线性回归模型 ---
model = LinearRegression()
model.fit(X_train, y_train)

print("\n========= 能源回归模型 (MJ/vehicle) =========")
print("Intercept (截距)：", model.intercept_)
print("Coefficients (系数)：")
for name, coef in zip(feature_cols, model.coef_):
    print(f"   {name}: {coef:.4f}")
print("R²：", model.score(X_test, y_test))

# 第二部分：分析每年平均每辆车的能源消耗趋势
# --- 1. 读取sustainable manual.csv数据 ---
print("\n" + "="*50)
print("第二部分：每年平均每辆车的能源消耗趋势分析")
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

# --- 3. 计算三种因子组合下的能源消耗 ---
# 定义三种因子组合（使用不同的Li工艺和电池容量）
tech_list = list(Li_energy_by_tech.keys())
min_li_tech = tech_list[0]  # 最小能耗工艺（通常是B）
max_li_tech = tech_list[-1]  # 最大能耗工艺（通常是C）
avg_li_tech = tech_list[len(tech_list)//2]  # 平均能耗工艺（通常是A或D）

min_capacity = min(packs)  # 最小电池容量
max_capacity = max(packs)  # 最大电池容量
avg_capacity = np.mean(packs)  # 平均电池容量

print(f"\n使用的因子组合：")
print(f"  最小组合: Li_tech={min_li_tech}, Capacity={min_capacity:.1f} kWh")
print(f"  平均组合: Li_tech={avg_li_tech}, Capacity={avg_capacity:.1f} kWh")
print(f"  最大组合: Li_tech={max_li_tech}, Capacity={max_capacity:.1f} kWh")

# 计算三种组合下每种化学类型的能源消耗
def calculate_chemistry_energy(li_tech, capacity):
    """计算给定因子组合下各化学类型的能源消耗"""
    energies = {}
    for chem in chemistries:
        chem_111 = 1 if chem == "NMC111" else 0
        chem_622 = 1 if chem == "NMC622" else 0
        chem_811 = 1 if chem == "NMC811" else 0
        chem_955 = 1 if chem == "NMC955" else 0
        
        # 构建预测特征向量，初始化为全0
        X_pred_dict = {col: [0] for col in feature_cols}
        
        # 设置基本特征
        X_pred_dict["Capacity"] = [capacity]
        X_pred_dict["NMC111"] = [chem_111]
        X_pred_dict["NMC622"] = [chem_622]
        X_pred_dict["NMC811"] = [chem_811]
        X_pred_dict["NMC955"] = [chem_955]
        
        # 设置Li_tech的哑变量（drop_first=True，所以第一个类别不包含）
        li_tech_col = f"LiTech_{li_tech}"
        if li_tech_col in feature_cols:
            X_pred_dict[li_tech_col] = [1]
        
        # 构建DataFrame，确保列的顺序与训练时一致
        X_pred = pd.DataFrame(X_pred_dict, columns=feature_cols)
        
        energy = model.predict(X_pred)[0]
        energies[chem] = energy
    # Others类型使用NMC811的能源消耗（作为近似值）
    energies["Others"] = energies["NMC811"]
    return energies

# 计算三种组合的能源消耗
min_chemistry_energies = calculate_chemistry_energy(min_li_tech, min_capacity)
avg_chemistry_energies = calculate_chemistry_energy(avg_li_tech, avg_capacity)
max_chemistry_energies = calculate_chemistry_energy(max_li_tech, max_capacity)

print(f"\n各化学类型在不同组合下的能源消耗 (MJ/vehicle):")
print(f"{'化学类型':<10} {'最小组合':<15} {'平均组合':<15} {'最大组合':<15}")
for chem in chemistries:
    min_val = min_chemistry_energies[chem]
    avg_val = avg_chemistry_energies[chem]
    max_val = max_chemistry_energies[chem]
    print(f"{chem:<10} {min_val:<15.2f} {avg_val:<15.2f} {max_val:<15.2f}")

# --- 4. 计算每年平均每辆车的能源消耗（三种组合） ---
def calculate_annual_energy(chemistry_energy_dict):
    """根据给定的化学类型能源消耗字典计算每年的平均能源消耗"""
    annual_energies = []
    for i, year in enumerate(years):
        # 获取该年的flow share
        nmc111_share = flow_shares["NMC111"].iloc[i] if "NMC111" in flow_shares else 0
        nmc622_share = flow_shares["NMC622"].iloc[i] if "NMC622" in flow_shares else 0
        nmc811_share = flow_shares["NMC811"].iloc[i] if "NMC811" in flow_shares else 0
        nmc955_share = flow_shares["NMC955"].iloc[i] if "NMC955" in flow_shares else 0
        others_share = flow_shares["Others"].iloc[i] if "Others" in flow_shares else 0
        
        # 计算加权平均能源消耗
        avg_energy = (nmc111_share * chemistry_energy_dict["NMC111"] +
                     nmc622_share * chemistry_energy_dict["NMC622"] +
                     nmc811_share * chemistry_energy_dict["NMC811"] +
                     nmc955_share * chemistry_energy_dict["NMC955"] +
                     others_share * chemistry_energy_dict["Others"])
        
        annual_energies.append(avg_energy)
    return annual_energies

# 计算三种组合的年度能源消耗
annual_avg_energies_min = calculate_annual_energy(min_chemistry_energies)
annual_avg_energies_avg = calculate_annual_energy(avg_chemistry_energies)
annual_avg_energies_max = calculate_annual_energy(max_chemistry_energies)

# 保留平均组合作为主要结果
annual_avg_energies = annual_avg_energies_avg

# --- 5. 创建结果DataFrame并保存 ---
results_df = pd.DataFrame({
    "年份": years,
    "平均每辆车能源消耗(MJ/vehicle)": annual_avg_energies,
    "最小组合能源消耗(MJ/vehicle)": annual_avg_energies_min,
    "最大组合能源消耗(MJ/vehicle)": annual_avg_energies_max,
    "NMC111_share": [flow_shares["NMC111"].iloc[i] if "NMC111" in flow_shares else 0 for i in range(len(years))],
    "NMC622_share": [flow_shares["NMC622"].iloc[i] if "NMC622" in flow_shares else 0 for i in range(len(years))],
    "NMC811_share": [flow_shares["NMC811"].iloc[i] if "NMC811" in flow_shares else 0 for i in range(len(years))],
    "NMC955_share": [flow_shares["NMC955"].iloc[i] if "NMC955" in flow_shares else 0 for i in range(len(years))],
    "Others_share": [flow_shares["Others"].iloc[i] if "Others" in flow_shares else 0 for i in range(len(years))]
})

print("\n" + "="*50)
print("每年平均每辆车的能源消耗趋势：")
print("="*50)
print(results_df[["年份", "平均每辆车能源消耗(MJ/vehicle)"]].to_string(index=False))

# 保存结果到CSV
results_df.to_csv("annual_avg_energy_per_vehicle.csv", index=False, encoding='utf-8-sig')
print(f"\n结果已保存到: annual_avg_energy_per_vehicle.csv")

# --- 6. 可视化趋势（三条线：最小、平均、最大） ---
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # 只显示2020年及之后的数据
    mask_2020_plus = years >= 2020
    years_filtered = years[mask_2020_plus]
    annual_avg_energies_min_filtered = np.array(annual_avg_energies_min)[mask_2020_plus]
    annual_avg_energies_avg_filtered = np.array(annual_avg_energies_avg)[mask_2020_plus]
    annual_avg_energies_max_filtered = np.array(annual_avg_energies_max)[mask_2020_plus]
    
    plt.figure(figsize=(14, 8))
    
    # 绘制三条线（仅2020年及之后）
    plt.plot(years_filtered, annual_avg_energies_min_filtered, 
             marker='s', linewidth=2.5, markersize=5, 
             label=f'Minimum Scenario (Li_tech={min_li_tech}, Cap={min_capacity:.0f}kWh)',
             color='#2ecc71', linestyle='-', alpha=0.8)
    
    plt.plot(years_filtered, annual_avg_energies_avg_filtered, 
             marker='o', linewidth=2.5, markersize=6, 
             label=f'Average Scenario (Li_tech={avg_li_tech}, Cap={avg_capacity:.0f}kWh)',
             color='#3498db', linestyle='-', alpha=0.9)
    
    plt.plot(years_filtered, annual_avg_energies_max_filtered, 
             marker='^', linewidth=2.5, markersize=5, 
             label=f'Maximum Scenario (Li_tech={max_li_tech}, Cap={max_capacity:.0f}kWh)',
             color='#e74c3c', linestyle='-', alpha=0.8)
    
    # 填充上下限之间的区域
    plt.fill_between(years_filtered, annual_avg_energies_min_filtered, annual_avg_energies_max_filtered, 
                     alpha=0.2, color='gray', label='Uncertainty Range')
    
    plt.xlabel('Year', fontsize=13, fontweight='bold')
    plt.ylabel('Average Energy Consumption per Vehicle (MJ/vehicle)', fontsize=13, fontweight='bold')
    plt.title('Annual Average Energy Consumption per Vehicle Trend (2020-2050)\n(Comparison of Three Factor Combinations)', fontsize=15, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=11, framealpha=0.9, shadow=True)
    plt.xticks(rotation=45, ha='right')
    
    # 添加一些关键年份的标注（基于过滤后的数据）
    min_idx_filtered = np.argmin(annual_avg_energies_avg_filtered)
    max_idx_filtered = np.argmax(annual_avg_energies_avg_filtered)
    plt.annotate(f'Minimum Point\n{years_filtered[min_idx_filtered]}', 
                xy=(years_filtered[min_idx_filtered], annual_avg_energies_avg_filtered[min_idx_filtered]),
                xytext=(10, 20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=9)
    
    plt.tight_layout()
    plt.savefig('annual_avg_energy_trend.png', dpi=300, bbox_inches='tight')
    print("趋势图已保存到: annual_avg_energy_trend.png (仅显示2020年及之后的数据)")
    plt.show()
except ImportError:
    print("\n注意：未安装matplotlib，跳过可视化")
except Exception as e:
    print(f"\n可视化时出错: {e}")

# --- 7. 统计分析 ---
print("\n" + "="*50)
print("统计分析（平均组合）：")
print("="*50)
print(f"最低能源消耗年份: {years[np.argmin(annual_avg_energies)]} ({min(annual_avg_energies):.2f} MJ/vehicle)")
print(f"最高能源消耗年份: {years[np.argmax(annual_avg_energies)]} ({max(annual_avg_energies):.2f} MJ/vehicle)")
print(f"平均能源消耗: {np.mean(annual_avg_energies):.2f} MJ/vehicle")
print(f"能源消耗变化趋势: {annual_avg_energies[-1] - annual_avg_energies[0]:.2f} MJ/vehicle ({((annual_avg_energies[-1] - annual_avg_energies[0])/annual_avg_energies[0]*100):.1f}%)")

print("\n" + "="*50)
print("三种组合对比：")
print("="*50)
print(f"{'指标':<20} {'最小组合':<15} {'平均组合':<15} {'最大组合':<15}")
print(f"{'初始年(2011)':<20} {annual_avg_energies_min[0]:<15.2f} {annual_avg_energies_avg[0]:<15.2f} {annual_avg_energies_max[0]:<15.2f}")
print(f"{'最终年(2050)':<20} {annual_avg_energies_min[-1]:<15.2f} {annual_avg_energies_avg[-1]:<15.2f} {annual_avg_energies_max[-1]:<15.2f}")
print(f"{'平均值':<20} {np.mean(annual_avg_energies_min):<15.2f} {np.mean(annual_avg_energies_avg):<15.2f} {np.mean(annual_avg_energies_max):<15.2f}")
print(f"{'变化幅度':<20} {annual_avg_energies_min[-1]-annual_avg_energies_min[0]:<15.2f} {annual_avg_energies_avg[-1]-annual_avg_energies_avg[0]:<15.2f} {annual_avg_energies_max[-1]-annual_avg_energies_max[0]:<15.2f}")
print(f"{'不确定性范围':<20} {max(annual_avg_energies_max)-min(annual_avg_energies_min):<15.2f} (最大差值)")
