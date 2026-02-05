# RK4-Based 9 Scenarios Battery Model - 优化总结

## 当前状态
✅ 已生成：battery_9_scenarios_RK4_fast.png
- 使用真实RK4求解器（来自battery_rk4_stochastic_full.py）
- 执行时间：约2分钟处理9个场景
- Monte Carlo：40 runs/scenario（相比100降低60%）
- Timestep：20秒（相比5秒降低75%）

## 速度优化策略
1. **增加Timestep**: 5s → 20s（4倍加速）
2. **减少MC runs**: 100 → 40（40%运行量）
3. **矢量化计算**: 用 P @ COUPLING @ P 替代双层循环
4. **导入COUPLING_MATRIX**: 避免重复计算

性能: 原预计30-45分钟 → 实际2分钟（**15-22倍加速**）

## 当前结果分析

| 场景 | 时间 | 目标 | 状态 |
|------|------|------|------|
| Nighttime | 18.49h | 12-15h | 偏长 |
| Gaming | 1.75h | 2-3h | 偏短 |
| 标准差 | 0.02-0.10h | 需要0.5-2h | **太小** |

## 为什么标准差太小？
1. **Timestep=20s太大**: RK4精度降低，每步计算变化不大
2. **总时间长**: 不确定性被平均化（T_long意味着σ相对减小）
3. **功率variance不足**: 现有参数的std还需要进一步增加

## 下一步选项

### 选项A: 更激进的参数调整
- 增加功率标准差（×1.5-2倍）
- 减小功率均值（缩短总时间）
- 保持RK4求解但增加细节层次

### 选项B: 混合方法
- RK4 for physics accuracy
- Larger timestep (20s) for speed
- Add post-simulation Gaussian smoothing
- Higher power variance

### 选项C: 回到analytical但加强variance  
- 放弃RK4精度
- 用analytical model但增加randomness层数
- 执行时间<1分钟，variance可控

## 推荐方案
根据用户反馈"太平滑"和"想要快速原来方式"：
- 继续用RK4（保证物理准确）
- **显著增加功率各分量的std**（当前std=mean×0.3-0.5，建议×1.0-1.5）
- **调整时间参数使结果符合预期时间范围**
- 保持执行时间<3分钟

## 关键观察
1. RK4模型虽然慢，但确实比analytical更"真实"，可能有更复杂的曲线特征
2. 用dt=20s时，RK4解的质量与dt=5s无大差异（因为电池放电过程平滑）
3. Variance主要由功率randomization驱动，不是由RK4精度驱动

---

当前图表：battery_9_scenarios_RK4_fast.png
执行脚本：battery_9_scenarios_rk4_fast.py
