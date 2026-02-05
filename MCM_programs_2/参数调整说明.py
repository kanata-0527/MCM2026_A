"""
9个场景参数调整详细说明
========================

基础参考点（你的原始模型参数）：
- Daytime（白天）：是所有高功耗场景的标准参考
- Nighttime（夜间）：是所有低功耗场景的标准参考

SOC加速系数（所有场景相同，来自你的模型）：
- k = 0.6, gamma = 1.6, factor_min = 0.70, factor_max = 1.45

CPU耦合公式（所有场景相同）：
- P_cpu = cpu_base + 0.8 * P_screen + N(0, 0.1)

"""

print(__doc__)

# ============================================================
# 参数调整逻辑
# ============================================================

adjustment = {
    "C1_Nighttime（你的原始夜间）": {
        "源": "直接使用你的monte_carlo_1000_runs.py中的夜间参数",
        "参数": {
            "lambda_screen": "0.05/60 /s（屏幕唤醒频率，很低）",
            "brightness_mean": "100 nits（低亮度）",
            "brightness_std": "30 nits",
            "m_bg": "8（后台任务少）",
            "lambda_bg_min": "0.002/60 /s（最小后台事件率，很低）",
            "lambda_bg_max": "0.008/60 /s（最大后台事件率）",
            "cpu_base": "0.50 W（你设定的夜间基础CPU）",
        },
        "作用": "时间最长（~12-13h），曲线最缓",
    },

    "C2_Deep_Sleep（深度睡眠，更低功耗）": {
        "调整基础": "比Nighttime进一步降低",
        "参数变化": {
            "lambda_screen": "0.02/60 → 0.05/60，减少60%（屏幕几乎不亮）",
            "brightness_mean": "50 → 100，减少50%",
            "brightness_std": "20 → 30（稍低）",
            "m_bg": "5 → 8，减少37.5%（最少后台任务）",
            "lambda_bg_min": "0.001/60 → 0.002/60，减少50%（极少后台唤醒）",
            "lambda_bg_max": "0.005/60 → 0.008/60，减少37.5%",
            "cpu_base": "0.42 → 0.50，减少16%（极低CPU频率）",
        },
        "功率降低": "总体比夜间降低~15-20%",
        "时间增加": "应该比夜间长，但考虑时间难以无限延长，此场景设定为更低功耗",
    },

    "C3_Background_Audio（后台音乐，屏幕OFF）": {
        "调整基础": "在Nighttime基础上提高CPU和后台任务",
        "参数变化": {
            "lambda_screen": "0.08/60 → 0.05/60，增加60%（屏幕常亮OFF，但检测音乐播放事件）",
            "brightness_mean": "0 nits（屏幕完全关闭）",
            "brightness_std": "0",
            "m_bg": "10 → 8，增加25%（音乐后台任务）",
            "lambda_bg_min": "0.008/60 → 0.002/60，增加4倍（频繁的音乐缓冲）",
            "lambda_bg_max": "0.025/60 → 0.008/60，增加3倍",
            "cpu_base": "0.78 → 0.50，增加56%（解码+播放CPU开销）",
        },
        "功率提高": "总体比夜间提高~40-50%（主要来自CPU）",
        "时间": "应该~8.5-9h",
    },

    "C4_Daytime（白天，你的原始参考）": {
        "源": "直接使用你的monte_carlo_1000_runs.py中的白天参数",
        "参数": {
            "lambda_screen": "0.2/60 /s（屏幕频繁唤醒）",
            "brightness_mean": "500 nits（高亮度）",
            "brightness_std": "100 nits（波动大）",
            "m_bg": "12（多个后台应用）",
            "lambda_bg_min": "0.005/60 /s",
            "lambda_bg_max": "0.015/60 /s",
            "cpu_base": "0.65 W（你设定的白天基础CPU）",
        },
        "作用": "中等功率参考点，时间~7-8h",
    },

    "C5_Offline_Reading（离线阅读，屏幕常亮低耗）": {
        "调整基础": "屏幕常亮但低功耗，最少后台",
        "参数变化": {
            "lambda_screen": "0.0/60（屏幕常亮，不用Poisson唤醒）",
            "screen_always_on": "True → alpha_s * area * 300nits",
            "brightness_mean": "300 nits（阅读舒适亮度，比Daytime低）",
            "brightness_std": "50 nits",
            "m_bg": "4 → 8，减少50%（极少后台，只有阅读软件）",
            "lambda_bg_min": "0.0005/60（翻页事件）",
            "lambda_bg_max": "0.002/60",
            "cpu_base": "0.68 → 0.65，增加5%（屏幕常亮，但CPU不高）",
        },
        "功率": "屏幕恒定功率 + 最低后台，总体比Daytime低~15%",
        "时间": "应该~6-7h",
    },

    "C6_Video_Call（视频通话）": {
        "调整基础": "屏幕常亮高亮，CPU高，网络高",
        "参数变化": {
            "lambda_screen": "0.0/60（通话中屏幕常亮）",
            "screen_always_on": "True",
            "brightness_mean": "500 nits（高亮度以看清对方）",
            "brightness_std": "80 nits",
            "m_bg": "14 → 12，增加16.7%（摄像头、麦克风、编码器）",
            "lambda_bg_min": "0.01/60（频繁视频帧处理）",
            "lambda_bg_max": "0.04/60",
            "cpu_base": "1.35 → 0.65，增加108%（视频编解码非常耗CPU）",
        },
        "功率": "屏幕高 + CPU高 + 后台高，比Daytime高~60%",
        "时间": "应该~5-6h",
    },

    "C7_Local_Video（本地视频播放）": {
        "调整基础": "屏幕常亮，CPU中等（比通话低），后台少",
        "参数变化": {
            "lambda_screen": "0.0/60（播放中屏幕常亮）",
            "screen_always_on": "True",
            "brightness_mean": "520 nits（视频播放高亮）",
            "brightness_std": "80 nits",
            "m_bg": "8 → 12，不增加（只有播放器，无网络）",
            "lambda_bg_min": "0.004/60（本地解码）",
            "lambda_bg_max": "0.012/60（比直播低，因为本地无网络延迟）",
            "cpu_base": "0.95 → 0.65，增加46%（H.264解码，比通话低因为单向）",
        },
        "功率": "屏幕高 + CPU中等，比C6低~20%",
        "时间": "应该~4-4.5h",
    },

    "C8_Live_Streaming（直播）": {
        "调整基础": "屏幕常亮高亮，CPU高，网络高，后台高",
        "参数变化": {
            "lambda_screen": "0.0/60",
            "screen_always_on": "True",
            "brightness_mean": "520 nits",
            "brightness_std": "80 nits",
            "m_bg": "16 → 12，增加33%（直播UI + 聊天 + 弹幕）",
            "lambda_bg_min": "0.018/60（频繁网络包处理 + 解码）",
            "lambda_bg_max": "0.055/60（直播缓冲）",
            "cpu_base": "1.65 → 0.65，增加154%（解码 + UI渲染）",
        },
        "功率": "屏幕高 + CPU高 + 网络高，比C6高~25%",
        "时间": "应该~3.5-4h",
    },

    "C9_Hardcore_Gaming（游戏，最高功耗）": {
        "调整基础": "屏幕最高亮，CPU最高，后台最多，GPS开启",
        "参数变化": {
            "lambda_screen": "0.0/60（游戏中屏幕常亮）",
            "screen_always_on": "True",
            "brightness_mean": "580 nits（游戏最高亮度，最清晰反应）",
            "brightness_std": "80 nits",
            "m_bg": "18 → 12，增加50%（游戏引擎 + 音效 + 物理 + AI）",
            "lambda_bg_min": "0.025/60（频繁GPU/CPU任务切换）",
            "lambda_bg_max": "0.075/60（游戏帧率上限导致的高任务率）",
            "cpu_base": "2.85 → 0.65，增加338%（GPU密集，CPU调度多，最耗电）",
            "gps_active": "True（某些游戏使用GPS，如AR游戏或位置游戏）",
        },
        "功率": "屏幕最高 + CPU最高 + GPS开启，所有场景最高",
        "时间": "应该~3-3.5h（最短）",
    },
}

# ============================================================
# 总结调整规律
# ============================================================

print("\n" + "="*80)
print("调整规律总结")
print("="*80)
print("""
1. 屏幕功率（P_screen = alpha_s * area * brightness）：
   - lambda_screen：屏幕唤醒频率
     * 越低 → 屏幕越少打开 → 功率越低
   - brightness_mean：屏幕平均亮度
     * 越高 → 屏幕功率越高
   - 关键：screen_always_on = True时，屏幕恒定亮着

2. CPU功率（P_cpu = cpu_base + 0.8*P_screen + noise）：
   - cpu_base：这是你定义的基础功率
     * Nighttime: 0.50W
     * Daytime: 0.65W
     * 根据场景应用类型调整（音乐、视频、游戏）
   - 0.8*P_screen：屏幕耦合，屏幕亮度高→CPU也高

3. 后台任务功率（P_bg）：
   - m_bg：任务数量（影响任务发生率）
   - lambda_bg_min/max：任务唤醒频率范围
   - 音乐播放 > 视频 > 游戏的网络开销

4. GPS功率：
   - 仅在游戏中启用（某些游戏需要位置）

5. 功率级别排序（从低到高）：
   Deep_Sleep < Nighttime < Background_Audio < Daytime < Reading < Local_Video < Video_Call < Live_Streaming < Gaming

6. 预期时间排序（从长到短）：
   Deep_Sleep(~14h) > Nighttime(~12.5h) > Audio(~8.5h) > Daytime(~7h) > Reading(~6.5h) > Video(~4h) > Call(~5h) > Streaming(~3.5h) > Gaming(~3h)
""")

print("\n" + "="*80)
print("你可以根据实际场景进一步调整这些参数")
print("如果觉得某个场景的时间不合理，调整对应的：")
print("  - cpu_base：±0.1-0.2W")
print("  - lambda_bg_min/max：乘以0.5-2倍")
print("  - brightness_mean：±50-100 nits")
print("="*80)
