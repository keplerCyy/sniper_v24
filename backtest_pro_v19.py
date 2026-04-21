# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import math
import os

# --- V19.0 [动能校准版] 配置 ---
PROD_CONFIG = {
    "START_FUNDS": 10000,
    "BASE_KELLY": 0.04,
    "EV_THRESHOLD": 1.20,       # 动能版通过逻辑优化，可稍微放宽 EV 捕捉更多信号
    "EDGE_THRESHOLD": 0.07,
    "MIN_ODDS": 1.80,           # 配合动能逻辑，最低赔率放宽至 1.80
    "MAX_ODDS": 2.60,
    "WARM_UP": 80,
    "SINGLE_BET_CAP": 0.03,
    "EPSILON": 1e-5,
    "LAMBDA_CLIP": (0.4, 3.8),  # 动能爆发时，允许更高的 Lambda 峰值
    "MOMENTUM_WINDOW": 3,       # 考察最近 3 场比赛
    "MOMENTUM_BOOST": 1.12,     # 处于兴奋期，Lambda 增强 12%
    "MOMENTUM_DRAG": 0.88       # 处于低迷期，Lambda 减弱 12%
}

class V19Engine:
    @staticmethod
    def get_momentum_factor(team_history):
        """计算进球动能因子"""
        if len(team_history) < PROD_CONFIG["MOMENTUM_WINDOW"]:
            return 1.0
        recent_avg = np.mean(team_history[-PROD_CONFIG["MOMENTUM_WINDOW"]:])
        season_avg = np.mean(team_history) if len(team_history) > 0 else 1.5
        
        if recent_avg > season_avg * 1.25: return PROD_CONFIG["MOMENTUM_BOOST"]
        if recent_avg < season_avg * 0.75: return PROD_CONFIG["MOMENTUM_DRAG"]
        return 1.0

    @staticmethod
    def calculate_lambda(atk_score, def_score, league_avg, momentum_factor):
        denom = max(2.0 - (def_score / league_avg), PROD_CONFIG["EPSILON"])
        l_raw = league_avg * (atk_score / league_avg) / denom
        # 注入动能因子
        return np.clip(l_raw * momentum_factor, PROD_CONFIG["LAMBDA_CLIP"][0], PROD_CONFIG["LAMBDA_CLIP"][1])

    @staticmethod
    def get_over_prob(l_h, l_a):
        mu = l_h + l_a
        p_under = (1 + mu + (mu**2)/2) * math.exp(-mu)
        return 1 - p_under

def run_v19_backtest(file_name="E0_2526.csv"):
    df = pd.read_csv(file_name)
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    funds, peak_funds, max_drawdown = PROD_CONFIG["START_FUNDS"], PROD_CONFIG["START_FUNDS"], 0
    team_gs_hist, team_gc_hist, elo_ratings = {}, {}, {}
    league_goals, wins, total_bets = [], 0, 0

    for idx, row in df.iterrows():
        h, a = str(row['HomeTeam']), str(row['AwayTeam'])
        if h not in elo_ratings: elo_ratings[h], team_gs_hist[h], team_gc_hist[h] = 1500, [], []
        if a not in elo_ratings: elo_ratings[a], team_gs_hist[a], team_gc_hist[a] = 1500, [], []
        
        if idx > PROD_CONFIG["WARM_UP"]:
            avg_g = np.mean(league_goals[-100:]) / 2 if league_goals else 1.55
            # 计算动能
            h_momentum = V19Engine.get_momentum_factor(team_gs_hist[h])
            a_momentum = V19Engine.get_momentum_factor(team_gs_hist[a])
            
            l_h = V19Engine.calculate_lambda(np.mean(team_gs_hist[h][-5:]), np.mean(team_gc_hist[a][-5:]), avg_g, h_momentum)
            l_a = V19Engine.calculate_lambda(np.mean(team_gs_hist[a][-5:]), np.mean(team_gc_hist[h][-5:]), avg_g, a_momentum)
            
            p_model = V19Engine.get_over_prob(l_h * (1 + (elo_ratings[h]-elo_ratings[a])/1200), l_a)
            o_over = row.get('Avg>2.5', row.get('BbAv>2.5'))
            
            if pd.notnull(o_over) and PROD_CONFIG["MIN_ODDS"] <= o_over <= PROD_CONFIG["MAX_ODDS"]:
                ev = p_model * o_over
                edge = p_model - (1/o_over)
                if ev > PROD_CONFIG["EV_THRESHOLD"] and edge > PROD_CONFIG["EDGE_THRESHOLD"]:
                    b = o_over - 1
                    f_star = (b * p_model - (1 - p_model)) / b
                    bet_amt = funds * min(max(0, f_star * PROD_CONFIG["BASE_KELLY"]), PROD_CONFIG["SINGLE_BET_CAP"])
                    if bet_amt > 2:
                        total_bets += 1
                        if (row['FTHG'] + row['FTAG']) > 2.5:
                            wins += 1; funds += bet_amt * (o_over - 1)
                        else: funds -= bet_amt
                        peak_funds = max(peak_funds, funds)
                        max_drawdown = max(max_drawdown, (peak_funds - funds) / peak_funds)

        # 更新历史
        gh, ga = row['FTHG'], row['FTAG']
        league_goals.append(gh + ga)
        team_gs_hist[h].append(gh); team_gc_hist[h].append(ga)
        team_gs_hist[a].append(ga); team_gc_hist[a].append(gh)
        # ELO 更新 (略)
        e_h = 1 / (1 + 10**((elo_ratings[a] - elo_ratings[h])/400))
        elo_ratings[h] += 32 * ((1 if gh > ga else (0.5 if gh == ga else 0)) - e_h)
        elo_ratings[a] += 32 * ((1 if ga > gh else (0.5 if gh == ga else 0)) - (1-e_h))

    print(f"\n📊 V19.0 动能版回测总结: 最终本金 {funds:.2f}, ROI {(funds-10000)/100:.2f}%, 胜率 {wins/total_bets*100 if total_bets>0 else 0:.2f}%")

if __name__ == "__main__":
    run_v19_backtest("E0_2425.csv")