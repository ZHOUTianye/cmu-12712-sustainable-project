import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ============================================================
# 0. 参数：材料强度、容量、化学体系
# ============================================================

# 每 kWh 电池所需的材料强度（kg/kWh）
chemistry_data = {
    "NMC111": {"Li_int": 0.15, "Co_int": 0.40},
    "NMC622": {"Li_int": 0.13, "Co_int": 0.19},
    "NMC811": {"Li_int": 0.11, "Co_int": 0.09},
    "NMC955": {"Li_int": 0.11, "Co_int": 0.045},
}

chemistries = list(chemistry_data.keys())
packs = [60, 80, 100]  # 单位：kWh

# ============================================================
# 1. 水耗强度参数（m³/kg）
# ============================================================

# 钴（Co metal）
Co_water_m3_per_kg = 0.992  # 0.992 m³/kg Co

# 锂碳酸盐 (Li₂CO₃) 三个档位：低／中／高
Li_water_m3_per_kg_map = {
    "low": 0.10,
    "mid": 0.30,
    "high": 0.80,
}

# ============================================================
# 2. 构造数据集（水耗模型 — m³/vehicle）
# ============================================================

data = []

for li_case, Li_m3kg in Li_water_m3_per_kg_map.items():
    for cap in packs:
        for chem in chemistries:
            Li_int = chemistry_data[chem]["Li_int"]
            Co_int = chemistry_data[chem]["Co_int"]

            # Li₂CO₃ 部分水耗 (m³/vehicle)
            Li_water_total = Li_int * cap * Li_m3kg

            # Co 金属部分水耗 (m³/vehicle)
            Co_water_total = Co_int * cap * Co_water_m3_per_kg

            upstream_water = Li_water_total + Co_water_total

            # one-hot 化学体系
            chem_111 = 1 if chem == "NMC111" else 0
            chem_622 = 1 if chem == "NMC622" else 0
            chem_811 = 1 if chem == "NMC811" else 0
            chem_955 = 1 if chem == "NMC955" else 0

            data.append([
                li_case,           # 锂水耗档位
                cap,
                chem_111, chem_622, chem_811, chem_955,
                Li_int, Co_int,
                upstream_water,
            ])

columns = [
    "Li_case", "Capacity",
    "NMC111", "NMC622", "NMC811", "NMC955",
    "Li_intensity", "Co_intensity",
    "Upstream_Water",  # 目标变量：m³/vehicle
]

df = pd.DataFrame(data, columns=columns)

# 将 Li_case 转为哑变量
df = pd.get_dummies(df, columns=["Li_case"], drop_first=True)

# ============================================================
# 3. 训练线性回归模型（预测 m³/vehicle）
# ============================================================

feature_cols = [
    "Capacity", "NMC111", "NMC622", "NMC811", "NMC955",
] + [c for c in df.columns if c.startswith("Li_case_")]

X = df[feature_cols]
y = df["Upstream_Water"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)

print("\n========= 水耗回归模型 (m³/vehicle) =========")
print("Intercept (截距)：", model.intercept_)
print("Coefficients (系数)：")
for name, coef in zip(feature_cols, model.coef_):
    print(f"   {name}: {coef:.4f}")
print("R²：", model.score(X_test, y_test))
