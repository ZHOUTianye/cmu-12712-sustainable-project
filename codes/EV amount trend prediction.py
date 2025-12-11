import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']  # 支持中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ========= 1. 读取并清洗 IEA CSV =========
# 文件名用你本地的名字，这里假设和脚本在同一目录
csv_path = "electric-vehicle-stock-by-mode-in-the-stated-policies-scenario-2023-2035.csv"

# 读取整个CSV文件，使用分号作为分隔符，跳过前3行（版权、单位、表头说明）
# 第 0 行是版权，1 行是单位，2 行是表头，3 行开始是数据
raw_df = pd.read_csv(csv_path, header=None, sep=";", skiprows=3)

# 获取表头行（现在是第0行）
header_parts = raw_df.iloc[0].tolist()
# header_parts[0] 是空字符串，从 [1:] 起是各个模式
cols = ["Year"] + [col for col in header_parts[1:] if pd.notna(col)]

# 提取数据行（从第1行开始，跳过表头）
data_df = raw_df.iloc[1:].copy()
data_df.columns = cols
df = data_df.copy()

# 转类型
df["Year"] = df["Year"].astype(int)
for c in cols[1:]:
    df[c] = df[c].astype(float)

# ========= 2. 计算 2023–2035 EV 总保有量 =========
mode_cols = cols[1:]
df["EV_stock_total"] = df[mode_cols].sum(axis=1)  # 单位：million vehicles

stock_2035 = df.loc[df["Year"] == 2035, "EV_stock_total"].iloc[0]

print("IEA STEPS 情景 2023–2035 年 EV 总保有量（百万辆）：")
print(df[["Year", "EV_stock_total"]])

# ========= 3. 设定 2050 年目标 & 推算 2036–2050 =========
# 目标：2050 年 EV 车队规模（单位：million vehicles）
target_2050 = 1500.0  # 你可以改，比如 1200 / 1800 等

start_year = 2035
end_year = 2050
years_future = list(range(start_year + 1, end_year + 1))

# 计算2035年的净增量（作为最小增速要求）
stock_2034 = df.loc[df["Year"] == 2034, "EV_stock_total"].iloc[0] if 2034 in df["Year"].values else None
if stock_2034 is not None:
    min_annual_increase = stock_2035 - stock_2034  # 2035年的净增量
    print(f"\n2035年净增量（最小增速要求）：{min_annual_increase:.2f} 百万辆")
else:
    # 如果没有2034年数据，使用2033-2035的平均增量
    stock_2033 = df.loc[df["Year"] == 2033, "EV_stock_total"].iloc[0] if 2033 in df["Year"].values else None
    if stock_2033 is not None:
        min_annual_increase = (stock_2035 - stock_2033) / 2
        print(f"\n使用2033-2035平均增量作为最小增速要求：{min_annual_increase:.2f} 百万辆")
    else:
        min_annual_increase = 58.9  # 使用用户指定的值
        print(f"\n使用默认最小增速要求：{min_annual_increase:.2f} 百万辆")

# 计算如果每年都按最小增量增长，到2050年能达到多少
num_years = end_year - start_year
min_total_increase = min_annual_increase * num_years
min_target_2050 = stock_2035 + min_total_increase

print(f"如果每年按最小增量增长，2050年将达到：{min_target_2050:.2f} 百万辆")
print(f"目标值：{target_2050:.2f} 百万辆")

# 如果最小增量已经超过目标，则全部使用最小增量
if min_target_2050 >= target_2050:
    print("最小增量已满足目标，全部使用最小增量")
    stocks_future = [
        stock_2035 + min_annual_increase * (y - start_year)
        for y in years_future
    ]
else:
    # 需要额外增量
    extra_increase_needed = target_2050 - min_target_2050
    print(f"需要额外增量：{extra_increase_needed:.2f} 百万辆")
    print("将额外增量按指数分布到剩余年份")
    
    # 计算指数分布的权重（年份越远，权重越大）
    # 使用指数增长因子，使得后期年份获得更多增量
    years_remaining = num_years
    # 使用指数权重：年份越远，权重越大（符合指数增长趋势）
    # 这里使用指数函数，使得后期年份获得更多增量
    growth_factor = 0.08  # 指数增长因子，可以调整
    weights = [np.exp(growth_factor * i) for i in range(years_remaining)]
    total_weight = sum(weights)
    
    # 计算每年的额外增量
    extra_increases = [extra_increase_needed * w / total_weight for w in weights]
    
    # 计算每年的保有量
    stocks_future = []
    current_stock = stock_2035
    for i, year in enumerate(years_future):
        # 基础增量（最小增量）+ 额外增量（指数分布）
        annual_increase = min_annual_increase + extra_increases[i]
        current_stock += annual_increase
        stocks_future.append(current_stock)
    
    # 精确调整到目标值（确保2050年正好是1500）
    final_stock = stocks_future[-1]
    if abs(final_stock - target_2050) > 0.001:  # 如果误差大于0.001
        adjustment = target_2050 - final_stock
        # 将调整量按指数权重分配到所有年份（保持指数分布特性）
        adjust_weights = weights.copy()
        adjust_total_weight = sum(adjust_weights)
        adjust_per_year = [adjustment * w / adjust_total_weight for w in adjust_weights]
        
        # 重新计算，确保精确达到目标
        stocks_future = []
        current_stock = stock_2035
        for i, year in enumerate(years_future):
            annual_increase = min_annual_increase + extra_increases[i] + adjust_per_year[i]
            current_stock += annual_increase
            stocks_future.append(current_stock)

future_df = pd.DataFrame({
    "Year": years_future,
    "EV_stock_total": stocks_future
})

# 验证2050年是否达到目标
final_stock_2050 = stocks_future[-1]
print(f"\n验证：2050年实际保有量 = {final_stock_2050:.2f} 百万辆")
print(f"目标值 = {target_2050:.2f} 百万辆")
print(f"误差 = {abs(final_stock_2050 - target_2050):.2f} 百万辆")

# ========= 4. 添加 2010–2022 真实历史数据 =========
historical_stock_data = {
    "Year": [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022],
    "EV_stock_total": [0.02, 0.05, 0.11, 0.23, 0.44, 1.15, 2.00, 3.22, 5.07, 7.22, 10.2, 16.0, 26.3]
}
historical_df = pd.DataFrame(historical_stock_data)

# ========= 5. 合并 2010–2022 历史数据 + 2023–2035 历史/情景数据 + 2036–2050 预测 =========
combined = pd.concat(
    [historical_df, df[["Year", "EV_stock_total"]], future_df],
    ignore_index=True
).sort_values("Year").reset_index(drop=True)

print("\nSTEPS 情景下 2010–2050 EV 总保有量预测（单位：million vehicles）：")
print(combined)

# ========= 5. 如果要接到你之前的电池模型里用（单位：辆） =========
# 例如：作为 total_stock Series
total_stock = combined.set_index("Year")["EV_stock_total"] * 1_000_000  # 转成"辆"
print("\n示例：2050 年 EV 保有量（辆）：", int(total_stock.loc[2050]))

# ========= 7. 计算每五年净增量及考虑电池生命周期的实际生产量 =========
def calculate_production_with_retirement(stock_data, battery_lifetime, start_year_backcast=2010):
    """
    计算考虑电池生命周期的实际生产量（参考人口年龄结构模型）
    
    参数:
    stock_data: DataFrame，包含 Year 和 EV_stock_total 列（应该包含2010-2050的真实数据）
    battery_lifetime: 电池生命周期（年）
    start_year_backcast: 起始年份（现在应该从2010年开始，使用真实数据）
    
    返回:
    DataFrame，包含每年的新增量、淘汰量、净增量、实际生产量、车辆年龄分布
    """
    stock_dict = stock_data.set_index("Year")["EV_stock_total"].to_dict()
    years = sorted(stock_dict.keys())
    first_year = years[0]
    first_stock = stock_dict[first_year]
    
    # 现在使用真实数据，不需要backcast推算
    print(f"  使用真实历史数据，从 {first_year} 年开始，初始保有量: {first_stock:.2f} 百万辆")
    
    # 直接使用真实数据，不需要推算
    all_stocks = stock_dict
    all_years = sorted(all_stocks.keys())
    
    # 车辆年龄分布：{年份: {生产年份: 数量}}
    vehicle_age_structure = {}  # {年份: {生产年份: 数量}}
    annual_production = {}  # {年份: 生产量}
    
    # 初始化车辆年龄结构（从start_year_backcast开始）
    for year in all_years:
        vehicle_age_structure[year] = {}
    
    # 第一年：所有车辆都是新生产的
    vehicle_age_structure[start_year_backcast][start_year_backcast] = all_stocks[start_year_backcast]
    annual_production[start_year_backcast] = all_stocks[start_year_backcast]
    
    result = []
    
    # 逐年计算
    for i, year in enumerate(all_years):
        if i == 0:
            # 第一年已经初始化，跳过
            continue
        
        prev_year = all_years[i-1]
        net_change = all_stocks[year] - all_stocks[prev_year]
        
        # 计算淘汰量：找出 battery_lifetime 年前生产的车辆
        retirement_year = year - battery_lifetime
        if retirement_year in annual_production:
            retirement = annual_production[retirement_year]
        else:
            retirement = 0.0
        
        # 实际生产量 = 净增量 + 淘汰量
        production = net_change + retirement
        annual_production[year] = production
        
        # 更新车辆年龄结构（从上一年的结构复制）
        vehicle_age_structure[year] = vehicle_age_structure[prev_year].copy()
        
        # 移除淘汰的车辆（battery_lifetime年前生产的）
        if retirement_year in vehicle_age_structure[year]:
            current_retirement = min(retirement, vehicle_age_structure[year][retirement_year])
            vehicle_age_structure[year][retirement_year] -= current_retirement
            if vehicle_age_structure[year][retirement_year] <= 1e-6:  # 处理浮点数误差
                del vehicle_age_structure[year][retirement_year]
        
        # 添加新生产的车辆
        vehicle_age_structure[year][year] = vehicle_age_structure[year].get(year, 0) + production
        
        # 只输出实际数据年份（first_year及以后）
        if year >= first_year:
            # 计算车辆年龄分布统计
            total_vehicles = sum(vehicle_age_structure[year].values())
            new_vehicles_ratio = vehicle_age_structure[year].get(year, 0) / total_vehicles if total_vehicles > 0 else 0
            old_vehicles_ratio = 1 - new_vehicles_ratio
            
            result.append({
                "Year": year,
                "保有量": all_stocks[year],
                "净增量": round(net_change, 2),
                "淘汰量": round(retirement, 2),
                "实际生产量": round(production, 2),
                "新车比例": round(new_vehicles_ratio * 100, 2),
                "旧车比例": round(old_vehicles_ratio * 100, 2),
                "车辆总数": round(total_vehicles, 2)
            })
    
    return pd.DataFrame(result)

# 计算两种电池生命周期的情况
print("\n" + "="*80)
print("计算每五年净增量及实际生产量（考虑电池生命周期 + 真实历史数据 + 车辆年龄结构）")
print("="*80)
print("说明：")
print("  1. 使用2010-2022年真实历史数据，无需backcast推算")
print("  2. 建立车辆年龄分布模型（参考人口年龄结构），跟踪每年新增的车辆")
print("  3. 根据电池生命周期（12年/18年），计算每年淘汰的旧车辆")
print("  4. 实际生产量 = 净增量 + 淘汰量（考虑旧车淘汰后的补充需求）")
print("  5. 计算新车/旧车比例，反映车辆年龄结构")
print("  6. 使用真实数据后，age-distribution更真实，淘汰量更合理，生产量会自然下降")
print("="*80)

# 计算12年生命周期的生产量（使用真实数据从2010年开始）
production_12yr = calculate_production_with_retirement(combined, battery_lifetime=12, start_year_backcast=2010)
print("\n【12年电池生命周期】")
print(production_12yr[["Year", "保有量", "净增量", "淘汰量", "实际生产量", "新车比例", "旧车比例"]].to_string(index=False))

# 计算18年生命周期的生产量（使用真实数据从2010年开始）
production_18yr = calculate_production_with_retirement(combined, battery_lifetime=18, start_year_backcast=2010)
print("\n【18年电池生命周期】")
print(production_18yr[["Year", "保有量", "净增量", "淘汰量", "实际生产量", "新车比例", "旧车比例"]].to_string(index=False))

# 计算每五年的净增量和实际生产量
def calculate_five_year_summary(production_df, battery_lifetime):
    """
    计算每五年的净增量和实际生产量汇总
    
    时间段定义：从start_year年初到end_year年末（包含end_year）
    净增量 = end_year年末保有量 - start_year年初保有量
    实际生产量 = (start_year+1) 到 end_year 这5年的生产量总和
    """
    periods = [
        (2025, 2030),
        (2030, 2035),
        (2035, 2040),
        (2040, 2045),
        (2045, 2050)
    ]
    
    results = []
    for start_year, end_year in periods:
        # 筛选该时间段内的生产数据（从start_year+1到end_year，共5年）
        period_data = production_df[
            (production_df["Year"] > start_year) & (production_df["Year"] <= end_year)
        ]
        
        # 计算期初和期末保有量
        start_stock = production_df[production_df["Year"] == start_year]["保有量"].values
        end_stock = production_df[production_df["Year"] == end_year]["保有量"].values
        
        if len(start_stock) > 0 and len(end_stock) > 0:
            net_increase = end_stock[0] - start_stock[0]
            total_production = period_data["实际生产量"].sum()
            total_retirement = period_data["淘汰量"].sum()
            
            results.append({
                "时间段": f"{start_year}-{end_year}",
                "期初保有量(百万辆)": round(start_stock[0], 2),
                "期末保有量(百万辆)": round(end_stock[0], 2),
                "净增量(百万辆)": round(net_increase, 2),
                "总淘汰量(百万辆)": round(total_retirement, 2),
                "总实际生产量(百万辆)": round(total_production, 2)
            })
    
    return pd.DataFrame(results)

# 生成汇总表格
summary_12yr = calculate_five_year_summary(production_12yr, battery_lifetime=12)
summary_18yr = calculate_five_year_summary(production_18yr, battery_lifetime=18)

print("\n" + "="*80)
print("每五年净增量及实际生产量汇总表（12年电池生命周期）")
print("="*80)
print(summary_12yr.to_string(index=False))

print("\n" + "="*80)
print("每五年净增量及实际生产量汇总表（18年电池生命周期）")
print("="*80)
print(summary_18yr.to_string(index=False))

# 保存到CSV文件
summary_12yr.to_csv("ev_production_summary_12yr.csv", index=False, encoding='utf-8-sig')
summary_18yr.to_csv("ev_production_summary_18yr.csv", index=False, encoding='utf-8-sig')
print("\n汇总表格已保存：")
print("  - ev_production_summary_12yr.csv")
print("  - ev_production_summary_18yr.csv")

# ========= 生成每年的汇总表格 =========
def calculate_annual_summary(production_df, battery_lifetime):
    """
    计算每年的净增量和实际生产量汇总
    
    参数:
    production_df: DataFrame，包含Year、保有量、净增量、淘汰量、实际生产量
    battery_lifetime: 电池生命周期（年）
    
    返回:
    DataFrame，包含每年的详细数据
    """
    results = []
    years = sorted(production_df["Year"].tolist())
    
    for i, year in enumerate(years):
        year_data = production_df[production_df["Year"] == year].iloc[0]
        
        # 期初保有量（上一年的期末保有量）
        if i == 0:
            start_stock = 0  # 第一年没有期初保有量
        else:
            prev_year_data = production_df[production_df["Year"] == years[i-1]].iloc[0]
            start_stock = prev_year_data["保有量"]
        
        # 期末保有量（当年的保有量）
        end_stock = year_data["保有量"]
        
        # 净增量
        net_increase = end_stock - start_stock
        
        # 淘汰量
        retirement = year_data["淘汰量"]
        
        # 实际生产量
        production = year_data["实际生产量"]
        
        results.append({
            "年份": year,
            "期初保有量(百万辆)": round(start_stock, 2),
            "期末保有量(百万辆)": round(end_stock, 2),
            "净增量(百万辆)": round(net_increase, 2),
            "淘汰量(百万辆)": round(retirement, 2),
            "实际生产量(百万辆)": round(production, 2)
        })
    
    return pd.DataFrame(results)

# 生成每年的汇总表格
annual_summary_12yr = calculate_annual_summary(production_12yr, battery_lifetime=12)
annual_summary_18yr = calculate_annual_summary(production_18yr, battery_lifetime=18)

print("\n" + "="*80)
print("每年净增量及实际生产量汇总表（12年电池生命周期）")
print("="*80)
print(annual_summary_12yr.to_string(index=False))

print("\n" + "="*80)
print("每年净增量及实际生产量汇总表（18年电池生命周期）")
print("="*80)
print(annual_summary_18yr.to_string(index=False))

# 保存每年的汇总表格
annual_summary_12yr.to_csv("ev_production_annual_12yr.csv", index=False, encoding='utf-8-sig')
annual_summary_18yr.to_csv("ev_production_annual_18yr.csv", index=False, encoding='utf-8-sig')
print("\n每年汇总表格已保存：")
print("  - ev_production_annual_12yr.csv")
print("  - ev_production_annual_18yr.csv")

# ========= 6. 绘制折线图 =========
plt.figure(figsize=(12, 7))

# 绘制历史数据（2023-2035）
historical_data = df[["Year", "EV_stock_total"]]
plt.plot(historical_data["Year"], historical_data["EV_stock_total"], 
         marker='o', linewidth=2, markersize=8, label='IEA STEPS Scenario Data (2023-2035)', 
         color='#2E86AB')

# 绘制预测数据（2036-2050）
plt.plot(future_df["Year"], future_df["EV_stock_total"], 
         marker='s', linewidth=2, markersize=6, linestyle='--', 
         label='Forecast Data (2036-2050)', color='#A23B72')

# 添加分界线（2035年）
plt.axvline(x=2035, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='Data Boundary')

# 设置图表标题和标签
plt.title('IEA STEPS Scenario: EV Stock Forecast 2023-2050', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Year', fontsize=12)
plt.ylabel('EV Total Stock (Million Vehicles)', fontsize=12)

# 添加网格
plt.grid(True, alpha=0.3, linestyle='--')

# 设置图例
plt.legend(loc='best', fontsize=10, framealpha=0.9)

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('ev_stock_forecast_2023_2050.png', dpi=300, bbox_inches='tight')
print("\n图表已保存为：ev_stock_forecast_2023_2050.png")

# 显示图表
plt.show()
