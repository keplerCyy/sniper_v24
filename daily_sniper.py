# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import backtest_pro_v19 as engine # 引用上面的逻辑类

def analyze_today_matches(history_file, fixtures):
    """
    history_file: 历史结果 CSV
    fixtures: 今日赛程列表 [ {'Home': 'Arsenal', 'Away': 'Man City', 'Odds': 1.95}, ... ]
    """
    # 1. 预热模型：加载历史数据，训练 ELO 和 动能
    df = pd.read_csv(history_file)
    team_gs, team_gc, elo_ratings = {}, {}, {}
    league_goals = []
    
    print(f"🔄 正在从 {history_file} 提取球队当前状态...")
    for _, row in df.iterrows():
        h, a = str(row['HomeTeam']), str(row['AwayTeam'])
        if h not in elo_ratings: elo_ratings[h], team_gs[h], team_gc[h] = 1500, [], []
        if a not in elo_ratings: elo_ratings[a], team_gs[a], team_gc[a] = 1500, [], []
        gh, ga = row['FTHG'], row['FTAG']
        league_goals.append(gh + ga)
        team_gs[h].append(gh); team_gc[h].append(ga)
        team_gs[a].append(ga); team_gc[a].append(gh)
        # 简单 ELO 更新逻辑
        res = 1 if gh > ga else (0.5 if gh == ga else 0)
        e_h = 1 / (1 + 10**((elo_ratings[a] - elo_ratings[h])/400))
        elo_ratings[h] += 32 * (res - e_h); elo_ratings[a] += 32 * ((1-res) - (1-e_h))

    avg_g = np.mean(league_goals[-100:]) / 2
    
    # 2. 分析今日赛程
    print("\n" + "="*50)
    print(f"🎯 AI 足球狙击手 - 今日赛程分析 ({pd.Timestamp.now().strftime('%Y-%m-%d')})")
    print("="*50)
    
    signals_found = 0
    for match in fixtures:
        h, a, o_over = match['Home'], match['Away'], match['Odds']
        
        if h not in team_gs or a not in team_gs:
            print(f"⚠️ 跳过 {h} vs {a}: 库中缺少球队历史数据")
            continue
            
        h_mom = engine.V19Engine.get_momentum_factor(team_gs[h])
        a_mom = engine.V19Engine.get_momentum_factor(team_gs[a])
        
        l_h = engine.V19Engine.calculate_lambda(np.mean(team_gs[h][-5:]), np.mean(team_gc[a][-5:]), avg_g, h_mom)
        l_a = engine.V19Engine.calculate_lambda(np.mean(team_gs[a][-5:]), np.mean(team_gc[h][-5:]), avg_g, a_mom)
        
        p_model = engine.V19Engine.get_over_prob(l_h * (1 + (elo_ratings[h]-elo_ratings[a])/1200), l_a)
        ev = p_model * o_over
        edge = p_model - (1/o_over)
        
        status = "✅ [狙击信号]" if ev > 1.20 and edge > 0.07 else "⚪ [观望]"
        
        print(f"{status} {h} vs {a}")
        print(f"   - 预测大球概率: {p_model*100:.1f}% | 赔率: {o_over}")
        print(f"   - 期望值 (EV): {ev:.2f} | 优势边际 (Edge): {edge*100:.1f}%")
        if status.startswith("✅"): signals_found += 1
    
    if signals_found == 0:
        print("\n☕ 今日无高价值信号，建议空仓休息。")
    print("="*50)

# --- 实战：输入今日赛程 ---
if __name__ == "__main__":
    # 示例：你可以根据今日真实的赔率手动填入
    # 如果之后有 Fixture.csv 也可以直接读取
    today_matches = [
        {'Home': 'Arsenal', 'Away': 'Man United', 'Odds': 1.85},
        {'Home': 'Liverpool', 'Away': 'Everton', 'Odds': 1.65},
        {'Home': 'Man City', 'Away': 'Chelsea', 'Odds': 2.10}
    ]
    analyze_today_matches("E0_2526.csv", today_matches)