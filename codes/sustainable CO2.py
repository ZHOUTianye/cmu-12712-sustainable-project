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
packs = [60,  80, 100]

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
