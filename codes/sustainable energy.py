import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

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

# 结果大致为：
# A ≈ 32.21 MJ/kg
# B ≈ 12.40 MJ/kg
# C ≈ 469.05 MJ/kg
# D ≈ 217.20 MJ/kg
# （你可以对照论文再检查一遍）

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

# ============================================================
# 4. 线性回归模型：预测 MJ/vehicle
# ============================================================

feature_cols = [
    "Capacity", "NMC111", "NMC622", "NMC811", "NMC955",
] + [c for c in df.columns if c.startswith("LiTech_")]

X = df[feature_cols]
y = df["Upstream_Energy"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)

print("\n========= 能源回归模型 (MJ/vehicle) =========")
print("Intercept (截距)：", model.intercept_)
print("Coefficients (系数)：")
for name, coef in zip(feature_cols, model.coef_):
    print(f"   {name}: {coef:.4f}")
print("R²：", model.score(X_test, y_test))
