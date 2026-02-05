# -*- coding: utf-8 -*-
"""
PINN 预测流程可视化演示
这个脚本逐步演示预测值是如何一步步计算出来的
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

print("=" * 80)
print("PINN 模型预测过程：详细步骤演示")
print("=" * 80)

# ============================================================================
# 模拟场景设置
# ============================================================================
print("\n【第0步】原始数据和参数设置")
print("-" * 80)

# 假设某个用户的原始特征
sample_features = {
    'Screen On Time (hours/day)': 5.0,
    'App Usage Time (min/day)': 120,
    'Data Usage (MB/day)': 800,
    'Number of Apps Installed': 45
}

# 对应的实际电池耗电（标签）
actual_drain = 3800  # mAh/day

print(f"输入特征：")
for key, val in sample_features.items():
    print(f"  {key}: {val}")
print(f"\n实际标签（Ground Truth）: Battery Drain = {actual_drain} mAh/day")

# ============================================================================
# 模拟训练数据的统计信息（StandardScaler会保存这些）
# ============================================================================
print("\n【第1步】数据标准化（StandardScaler）")
print("-" * 80)

# 假设从训练数据学到的统计量
training_stats = {
    'Screen On Time': {'mean': 4.5, 'std': 2.0},
    'App Usage Time': {'mean': 100, 'std': 50},
    'Data Usage': {'mean': 750, 'std': 300},
    'Number of Apps': {'mean': 40, 'std': 15},
    'Battery Drain': {'mean': 3500, 'std': 1000}
}

print("从训练数据学到的统计量：")
print(f"  Battery Drain: mean={training_stats['Battery Drain']['mean']}, "
      f"std={training_stats['Battery Drain']['std']}")

# 标准化特征
X_scaled = []
feature_names = ['Screen On Time', 'App Usage Time', 'Data Usage', 'Number of Apps']
raw_values = [5.0, 120, 800, 45]

print("\n标准化过程（原始值 → 标准化值）:")
for i, (name, raw_val) in enumerate(zip(feature_names, raw_values)):
    mean = training_stats[name]['mean']
    std = training_stats[name]['std']
    scaled = (raw_val - mean) / std
    X_scaled.append(scaled)
    print(f"  {name}:")
    print(f"    原始值: {raw_val}")
    print(f"    mean={mean}, std={std}")
    print(f"    标准化: ({raw_val} - {mean}) / {std} = {scaled:.4f}")

X_scaled = np.array(X_scaled).reshape(1, -1)
print(f"\n标准化后的特征向量: X_scaled = {X_scaled[0]}")

# ============================================================================
# 模拟 BaseNet 的输出
# ============================================================================
print("\n【第2步】BaseNet 前向传播")
print("-" * 80)
print("BaseNet 是一个多层感知机，学到了以下参数：")

# 模拟 BaseNet 学到的参数（这些是通过训练学到的）
simulated_weights = {
    'W1_input_to_hidden': np.random.randn(4, 32),
    'W2_hidden_to_hidden': np.random.randn(32, 16),
    'W3_hidden_to_output': np.random.randn(16, 3),
}

# 模拟 BaseNet 的输出（实际会通过几个隐藏层计算）
k1 = 0.1234  # Screen 的线性系数
k2 = 0.5678  # App Usage 的线性系数
base_power = 0.0123  # 基础功耗（标准化后）

print(f"BaseNet 输出的参数：")
print(f"  k1 (Screen 系数) = {k1}")
print(f"  k2 (App Usage 系数) = {k2}")
print(f"  base_power = {base_power}")

# ============================================================================
# 模拟 PhysicsLayer 的计算
# ============================================================================
print("\n【第3步】PhysicsLayer - 应用物理方程")
print("-" * 80)

# 获取学到的 delta 参数（通过softplus约束 > 0）
delta = 0.050432

print(f"学到的 delta 参数（热耦合系数）: {delta}")
print(f"物理方程: Total_Drain = k1*Screen + k2*App + delta*(Screen*App²) + base_power")

# 从标准化的特征中提取需要的值
screen_scaled = X_scaled[0, 0]
app_scaled = X_scaled[0, 1]

print(f"\n代入数值：")
print(f"  screen (标准化) = {screen_scaled:.4f}")
print(f"  app (标准化) = {app_scaled:.4f}")
print(f"  k1 = {k1}")
print(f"  k2 = {k2}")
print(f"  delta = {delta}")
print(f"  base_power = {base_power}")

# 计算各项
linear_term = k1 * screen_scaled + k2 * app_scaled
coupling_term = delta * screen_scaled * (app_scaled ** 2)
pred_scaled = linear_term + coupling_term + base_power

print(f"\n分项计算：")
print(f"  线性项 = k1*screen + k2*app")
print(f"        = {k1} × {screen_scaled:.4f} + {k2} × {app_scaled:.4f}")
print(f"        = {k1 * screen_scaled:.6f} + {k2 * app_scaled:.6f}")
print(f"        = {linear_term:.6f}")

print(f"\n  耦合项 = delta * screen * (app²)")
print(f"        = {delta} × {screen_scaled:.4f} × ({app_scaled:.4f}²)")
print(f"        = {delta} × {screen_scaled:.4f} × {app_scaled**2:.6f}")
print(f"        = {coupling_term:.6f}")

print(f"\n  总预测（标准化后）= 线性项 + 耦合项 + base_power")
print(f"                   = {linear_term:.6f} + {coupling_term:.6f} + {base_power:.6f}")
print(f"                   = {pred_scaled:.6f}")

# ============================================================================
# 反标准化
# ============================================================================
print("\n【第4步】反标准化 - 转换回原始数据范围")
print("-" * 80)

mean_y = training_stats['Battery Drain']['mean']
std_y = training_stats['Battery Drain']['std']

print(f"从训练数据保存的标准化参数：")
print(f"  mean = {mean_y}")
print(f"  std = {std_y}")

pred_original = pred_scaled * std_y + mean_y

print(f"\n反标准化公式: original = scaled × std + mean")
print(f"计算: {pred_scaled:.6f} × {std_y} + {mean_y}")
print(f"    = {pred_scaled * std_y:.2f} + {mean_y}")
print(f"    = {pred_original:.2f} mAh/day")

# ============================================================================
# 最终结果
# ============================================================================
print("\n【第5步】绘图 - 这就是散点图的一个点！")
print("-" * 80)

error = pred_original - actual_drain
error_percent = (error / actual_drain) * 100

print(f"【最终预测结果】")
print(f"  实际值 (Actual):   {actual_drain} mAh/day")
print(f"  预测值 (Predicted): {pred_original:.2f} mAh/day")
print(f"  误差 (Error):     {error:.2f} mAh/day ({error_percent:.2f}%)")

print(f"\n在散点图上的位置：")
print(f"  横坐标 (X轴) = 实际值 = {actual_drain}")
print(f"  纵坐标 (Y轴) = 预测值 = {pred_original:.2f}")
print(f"  这就是你看到的一个蓝色的点！")

# ============================================================================
# 完整流程总结
# ============================================================================
print("\n" + "=" * 80)
print("完整数据流总结")
print("=" * 80)

print(f"""
输入层 (原始特征)
├─ Screen On Time: {raw_values[0]}
├─ App Usage Time: {raw_values[1]}
├─ Data Usage: {raw_values[2]}
└─ Number of Apps: {raw_values[3]}
   ↓
   [StandardScaler 标准化]
   ↓
隐藏层 (标准化特征)
├─ Screen: {X_scaled[0, 0]:.4f}
├─ App: {X_scaled[0, 1]:.4f}
├─ Data: {X_scaled[0, 2]:.4f}
└─ Apps: {X_scaled[0, 3]:.4f}
   ↓
   [BaseNet (MLP)]
   ↓
学到的参数
├─ k1: {k1}
├─ k2: {k2}
└─ base_power: {base_power}
   ↓
   [PhysicsLayer 应用方程]
   + delta: {delta}
   ↓
预测值 (标准化)
└─ {pred_scaled:.6f}
   ↓
   [StandardScaler 反标准化]
   ↓
最终预测值: {pred_original:.2f} mAh/day
   ↓
   ★ 这就是散点图的纵坐标！
""")

# ============================================================================
# 额外信息：物理方程的直观理解
# ============================================================================
print("=" * 80)
print("物理方程的含义解析")
print("=" * 80)

print(f"""
方程: Total_Drain = k1*Screen + k2*App + Δ*Screen*App² + base_power

各项含义：
  k1*Screen         = 屏幕开启对功耗的线性贡献
                      值: {k1 * screen_scaled:.4f} (标准化)
                      
  k2*App           = 应用运行对功耗的线性贡献  
                      值: {k2 * app_scaled:.4f} (标准化)
                      
  Δ*Screen*App²    = 【关键】热耦合非线性项
                      表示屏幕+应用同时运行产生的额外热损耗
                      delta值 {delta} 保证了这一项 > 0（物理约束）
                      值: {coupling_term:.4f} (标准化)
                      
  base_power       = 系统待机功耗（后台服务等）
                      值: {base_power:.4f} (标准化)

数据特点：
  • 当应用使用时间 (App) 越长，App² 越大，耦合项越大
  • 当屏幕和应用都在使用时，耦合项最明显
  • delta > 0 确保耦合总是增加功耗（符合热力学第二定律）
""")

print("\n" + "=" * 80)
print("🎯 总结：横坐标（预测值）的完整推导路径")
print("=" * 80)

print(f"""
1️⃣  原始特征 Screen={raw_values[0]}, App={raw_values[1]}, ...
         ↓ 标准化
2️⃣  标准化特征 Screen={X_scaled[0, 0]:.4f}, App={X_scaled[0, 1]:.4f}, ...
         ↓ 通过BaseNet
3️⃣  学到的参数 k1={k1}, k2={k2}, base_power={base_power}
         ↓ 结合delta={delta}
4️⃣  应用物理方程 Linear={linear_term:.4f} + Coupling={coupling_term:.4f} + Base={base_power:.4f}
         ↓
5️⃣  标准化预测 {pred_scaled:.6f}
         ↓ 反标准化
6️⃣  最终预测 {pred_original:.2f} mAh/day ← 【这就是散点图的纵坐标！】
         ↓
7️⃣  与实际值对比 实际={actual_drain}, 误差={error:.2f} ({error_percent:.2f}%)
""")
