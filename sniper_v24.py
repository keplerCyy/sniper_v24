import requests
import pandas as pd
import numpy as np
import math
from datetime import datetime

class FootballSniperV24:
    def __init__(self, api_key):
        self.api_key = api_key
        self.events_url = "https://sofascore.p.rapidapi.com/tournaments/get-scheduled-events"
        self.odds_url = "https://sofascore.p.rapidapi.com/matches/get-all-odds" 
        
        self.headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": "sofascore.p.rapidapi.com"
        }
        
        self.team_mapping = {
            # 传统 Big 6
            "Manchester United": "Man United",
            "Manchester City": "Man City",
            "Arsenal": "Arsenal",
            "Liverpool": "Liverpool",
            "Chelsea": "Chelsea",
            "Tottenham Hotspur": "Tottenham",
            
            # 中坚力量
            "Aston Villa": "Aston Villa",
            "Newcastle United": "Newcastle",
            "Brighton & Hove Albion": "Brighton",
            "West Ham United": "West Ham",
            "Everton": "Everton",
            "Brentford": "Brentford",
            "Fulham": "Fulham",
            "Crystal Palace": "Crystal Palace",
            "Wolverhampton Wanderers": "Wolves",
            "Bournemouth": "Bournemouth",
            "Nottingham Forest": "Nott'm Forest",
            
            # 升班马及其他 (请根据 25/26 赛季实际升班马名单微调，此处以常见缩写为例)
            "Leicester City": "Leicester",
            "Ipswich Town": "Ipswich",
            "Southampton": "Southampton",
            "Sheffield United": "Sheffield Utd",
            "Burnley": "Burnley",
            "Luton Town": "Luton"
        }

    def load_local_data(self, filepath="E0_2526.csv"):
        try:
            df = pd.read_csv(filepath, encoding='utf-8-sig')
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding='gbk')
        return df

    def fetch_e0_fixtures(self):
        today_str = datetime.today().strftime('%Y-%m-%d')
        querystring = {"categoryId": "1", "date": today_str}
        try:
            response = requests.get(self.events_url, headers=self.headers, params=querystring)
            response.raise_for_status()
            data = response.json()
            e0_matches = []
            
            for event in data.get('events', []):
                tournament_name = event.get('tournament', {}).get('name', '')
                if "Premier League" in tournament_name:
                    home_raw = event.get('homeTeam', {}).get('name', 'Unknown')
                    away_raw = event.get('awayTeam', {}).get('name', 'Unknown')
                    e0_matches.append({
                        "id": event.get('id'),
                        "home": self.team_mapping.get(home_raw, home_raw),
                        "away": self.team_mapping.get(away_raw, away_raw)
                    })
            return e0_matches
        except Exception as e:
            print(f"[!] 赛程抓取失败: {e}")
            return []

    def fetch_over25_odds(self, match_id):
        """V24.6：终极实战数据解析内核"""
        querystring = {"matchId": str(match_id)}
        try:
            response = requests.get(self.odds_url, headers=self.headers, params=querystring)
            if response.status_code != 200:
                return None
                
            data = response.json()
            markets = data.get('markets', [])
            
            for market in markets:
                m_name = market.get('marketName')
                m_id = market.get('marketId')
                
                # 锁定 'Match goals' 市场
                if m_name == 'Match goals':
                    # 双重验证锁定 2.5 球：市场ID通常为11，或者原始JSON字符串中包含'2.5'
                    if m_id == 11 or '2.5' in str(market):
                        for choice in market.get('choices', []):
                            # 精确锁定 'Over' 选项
                            if choice.get('name') == 'Over':
                                frac_str = choice.get('fractionalValue')
                                if frac_str and '/' in frac_str:
                                    num, den = frac_str.split('/')
                                    # 分数赔率转欧洲十进制赔率：分子/分母 + 1
                                    return round((float(num) / float(den)) + 1.0, 2)
            return None
        except Exception:
            return None

    def calculate_v19_momentum_engine(self, df, home_team, away_team):
        if 'HomeTeam' not in df.columns or 'FTHG' not in df.columns:
            return 0
            
        home_games = df[df['HomeTeam'] == home_team]
        away_games = df[df['AwayTeam'] == away_team]
        if len(home_games) < 3 or len(away_games) < 3:
             return 0 

        league_avg_home_goals = df['FTHG'].mean()
        league_avg_away_goals = df['FTAG'].mean()
        
        home_attack_strength = home_games['FTHG'].mean() / league_avg_home_goals
        away_defense_strength = away_games['FTHG'].mean() / league_avg_home_goals
        away_attack_strength = away_games['FTAG'].mean() / league_avg_away_goals
        home_defense_strength = home_games['FTAG'].mean() / league_avg_away_goals
        
        base_home_lambda = home_attack_strength * away_defense_strength * league_avg_home_goals
        base_away_lambda = away_attack_strength * home_defense_strength * league_avg_away_goals
        
        def get_momentum_modifier(team_games, is_home):
            col = 'FTHG' if is_home else 'FTAG'
            recent_3_avg = team_games.tail(3)[col].mean()
            season_avg = team_games[col].mean()
            if season_avg == 0: return 0
            deviation = (recent_3_avg - season_avg) / season_avg
            return max(-0.12, min(0.12, deviation)) 

        home_modifier = get_momentum_modifier(home_games, True)
        away_modifier = get_momentum_modifier(away_games, False)
        
        final_home_lambda = np.clip(base_home_lambda * (1 + home_modifier), 0.4, 3.8)
        final_away_lambda = np.clip(base_away_lambda * (1 + away_modifier), 0.4, 3.8)
        
        total_lambda = final_home_lambda + final_away_lambda
        
        def poisson_prob(k, lam):
            return (lam**k * math.exp(-lam)) / math.factorial(k)
            
        prob_0 = poisson_prob(0, total_lambda)
        prob_1 = poisson_prob(1, total_lambda)
        prob_2 = poisson_prob(2, total_lambda)
        
        return 1 - (prob_0 + prob_1 + prob_2)

    def run_pipeline(self):
        print("\n=> [V24.6] 狙击手系统正式服启动 (全链路实战接驳完毕)...")
        df_history = self.load_local_data()
        matches = self.fetch_e0_fixtures()
        
        if not matches: 
            return
            
        print(f"=> 识别到 {len(matches)} 场赛事，开始实弹演算：\n")
        
        for m in matches:
            home, away = m['home'], m['away']
            print(f"⚔️ 锁定赛事: {home} VS {away} [ID: {m['id']}]")
            
            # 1. 模型概率计算
            prob_o25 = self.calculate_v19_momentum_engine(df_history, home, away)
            if prob_o25 == 0:
                print("   [!] 历史数据不足，跳过演算。\n")
                continue
                
            # 2. 真实盘口数据获取
            real_odds = self.fetch_over25_odds(m['id'])
            
            if real_odds is None:
                print("   [!] 尚未开盘或未获取到 2.5 球真实赔率，跳过风控。\n")
                continue
            
            # 3. 核心风控计算
            implied_prob = 1 / real_odds
            edge = prob_o25 - implied_prob
            ev = prob_o25 * real_odds
            
            print(f"   => 模型 O2.5 概率: {prob_o25:.2%} | 真实盘口: {real_odds} (隐含概率 {implied_prob:.2%})")
            print(f"   => Edge: {edge:.2%} | EV: {ev:.3f}")
            
            # 4. 触发判定
            if 1.85 <= real_odds <= 2.50 and ev > 1.22 and edge > 0.08:
                print(f"   🚨 [触发实战狙击信号] 条件满足！准备开火！\n")
            else:
                print(f"   🛡️ [静默] 价值门槛未满足。\n")

if __name__ == "__main__":
    MY_API_KEY = "1c77b88820mshbd12fc151d1a3b1p161770jsn1e5a287b9915" 
    sniper = FootballSniperV24(MY_API_KEY)
    sniper.run_pipeline()