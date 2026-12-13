from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from datetime import datetime

import injuries
import season_stats
import waiver
from fantasy import fantasy_points
from generate_nba_data_espn import normalize

app = Flask(__name__)

# Per-game stats from last season (build with generate_nba_data_espn.py).
PLAYER_DATA_FILE = 'nba_player_data_25_26.csv'

# Season being drafted for: injuries are measured against the part of it still to play.
DRAFT_SEASON_START = datetime(2026, 10, 1)
DRAFT_SEASON_END = datetime(2027, 4, 15)

def clean_scoring(value):
    """'points' or 'categories' (the default for anything else)."""
    return 'points' if value == 'points' else 'categories'


def fetch_and_rank_players(categories, invert_categories=None, min_gp=10, punt_categories=None, scoring='categories'):
    # Always invert turnovers so lower is better
    df = pd.read_csv(PLAYER_DATA_FILE)

    df_filtered = df[df['GP'] >= min_gp].copy()

    # Points leagues: rank by average fantasy points per game, with no z-score heuristic or injury discount
    if scoring == 'points':
        ranked = df_filtered[['PLAYER_NAME', 'GP']].copy()
        ranked['ADJUSTED_Z'] = fantasy_points(df_filtered)
        return ranked.sort_values(by='ADJUSTED_Z', ascending=False)

    # Live injury report: the more of the remaining season a player will miss, the lower his value
    injury_penalty = {}
    today = max(datetime.now(), DRAFT_SEASON_START)
    season_days = (DRAFT_SEASON_END - today).days
    if season_days > 0:
        for key, info in injuries.get_map().items():
            try:
                ret_date = datetime.strptime(info['return_date'][:10], '%Y-%m-%d')
            except ValueError:
                continue
            fraction_missed = min(1.0, max(0.0, (ret_date - today).days / season_days))
            # If missing > 80% of the remaining season, set a large negative penalty
            injury_penalty[key] = -100 if fraction_missed > 0.8 else -fraction_missed

    # FG% and FT% impact scoring
    league_avg_fg_pct = df_filtered['FGM'].sum() / df_filtered['FGA'].sum()
    df_filtered['FG_IMPACT'] = df_filtered['FGM'] - league_avg_fg_pct * df_filtered['FGA']
    league_avg_ft_pct = df_filtered['FTM'].sum() / df_filtered['FTA'].sum()
    df_filtered['FT_IMPACT'] = df_filtered['FTM'] - league_avg_ft_pct * df_filtered['FTA']

    # Replace raw percentages and volume with impact stats
    categories = [c for c in categories if c not in ['FG_PCT', 'FGA', 'FGM', 'FT_PCT', 'FTA', 'FTM']]
    categories += ['FG_IMPACT', 'FT_IMPACT']

    # Keep GP separate from stat standardization
    selected = df_filtered[['PLAYER_NAME', 'GP'] + categories].copy()
    numeric = selected.drop(columns=['PLAYER_NAME', 'GP'])

    # Standardize fantasy stats only (not GP)
    standardized_stats = (numeric - numeric.mean()) / numeric.std()
    # Re-add PLAYER_NAME and GP after standardization
    standardized_stats['PLAYER_NAME'] = selected['PLAYER_NAME']
    standardized_stats['GP'] = selected['GP']

    # ...existing code...
    cols = ['PLAYER_NAME', 'GP'] + [col for col in standardized_stats.columns if col not in ['PLAYER_NAME', 'GP']]
    standardized = standardized_stats[cols].copy()

    # Compute total score
    scoring_cols = [col for col in standardized.columns if col not in ['PLAYER_NAME', 'GP', 'FGA', 'FTA']]
    if punt_categories:
        # Remove FG_IMPACT if FG_PCT is punted
        if 'FG_PCT' in punt_categories:
            if 'FG_IMPACT' in scoring_cols:
                scoring_cols.remove('FG_IMPACT')
        # Remove FT_IMPACT if FT_PCT is punted
        if 'FT_PCT' in punt_categories:
            if 'FT_IMPACT' in scoring_cols:
                scoring_cols.remove('FT_IMPACT')
        # Remove any other punted categories from scoring_cols
        for cat in punt_categories:
            if cat not in ['FG_PCT', 'FT_PCT'] and cat in scoring_cols:
                scoring_cols.remove(cat)
    standardized['TOTAL_Z'] = standardized[scoring_cols].sum(axis=1)

    gp_weight = 0.15
    standardized['ADJUSTED_Z'] = standardized['TOTAL_Z'] * np.power(standardized['GP'] / standardized['GP'].max(), gp_weight)

    # Apply injury penalty to ADJUSTED_Z
    names = standardized['PLAYER_NAME'].map(normalize)
    for key, penalty in injury_penalty.items():
        if penalty == -100:
            standardized.loc[names == key, 'ADJUSTED_Z'] += penalty
        else:
            standardized.loc[names == key, 'ADJUSTED_Z'] *= max(0, 1 + penalty)

    return standardized.sort_values(by='ADJUSTED_Z', ascending=False)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/simulate_draft', methods=['POST'])
def simulate_draft():
    data = request.json
    categories = data.get('categories', [])
    invert = data.get('invert', [])
    punt = data.get('punt', [])
    min_gp = int(data.get('min_gp', 20))
    user_pick = int(data.get('user_pick'))
    num_teams = int(data.get('num_teams'))
    num_rounds = int(data.get('num_rounds'))
    scoring = clean_scoring(data.get('scoring'))
    global_ranked = fetch_and_rank_players(categories, invert, min_gp, punt_categories=None, scoring=scoring).reset_index(drop=True)
    user_ranked = fetch_and_rank_players(categories, invert, min_gp, punt_categories=punt, scoring=scoring).reset_index(drop=True)

    # Load raw player data from CSV instead of NBA API
    raw_df = pd.read_csv(PLAYER_DATA_FILE)
    # If PLAYER_ID is present, keep it; otherwise, drop or fill as needed
    columns_needed = ['PLAYER_NAME', 'PTS', 'REB', 'AST', 'STL', 'BLK', 'FGM', 'FGA', 'FTM', 'FTA', 'FG3M', 'TOV']
    if 'PLAYER_ID' in raw_df.columns:
        columns_needed = ['PLAYER_NAME', 'PLAYER_ID'] + columns_needed[1:]
    raw_df = raw_df[[col for col in columns_needed if col in raw_df.columns]]

    draft_order = []
    for rnd in range(num_rounds):
        order = list(range(num_teams))
        draft_order += order if rnd % 2 == 0 else order[::-1]

    team_rosters = {i: [] for i in range(num_teams)}

    # Track drafted players
    drafted_players = set()
    for pick_num in range(num_rounds * num_teams):
        team_idx = draft_order[pick_num]
        # User's pick: select highest available from user_ranked
        if team_idx == user_pick - 1:
            available_user = user_ranked[~user_ranked['PLAYER_NAME'].isin(drafted_players)]
            if available_user.empty:
                continue
            player = available_user.iloc[0]
        else:
            available_global = global_ranked[~global_ranked['PLAYER_NAME'].isin(drafted_players)]
            if available_global.empty:
                continue
            player = available_global.iloc[0]
        player_name = player['PLAYER_NAME']
        drafted_players.add(player_name)

        raw_stats = raw_df[raw_df['PLAYER_NAME'] == player_name].to_dict(orient='records')[0]
        player_id = raw_stats.get('PLAYER_ID', 0)

        # Always get the score from user_ranked (punt-adjusted)
        score_row = user_ranked[user_ranked['PLAYER_NAME'] == player_name]
        if not score_row.empty:
            user_score = score_row.iloc[0]['ADJUSTED_Z']
        else:
            user_score = player['ADJUSTED_Z']

        team_rosters[team_idx].append({
            'name': player_name,
            'player_id': player_id,
            'adjusted_z': round(user_score, 2),
            'gp': int(player['GP']),
            'stats': {k: round(v, 1) for k, v in raw_stats.items() if k not in ['PLAYER_NAME', 'PLAYER_ID']},
            'injury': injuries.lookup(player_name)
        })

    user_team = team_rosters[user_pick - 1]

    # Sort user_ranked by ADJUSTED_Z to reflect punted categories
    top_draft_pool = []
    for _, player in user_ranked.iterrows():
        raw_stats = raw_df[raw_df['PLAYER_NAME'] == player['PLAYER_NAME']].to_dict(orient='records')[0]
        player_id = raw_stats.get('PLAYER_ID', 0)
        top_draft_pool.append({
            'name': player['PLAYER_NAME'],
            'player_id': player_id,
            'adjusted_z': round(player['ADJUSTED_Z'], 2),
            'gp': int(player['GP']),
            'stats': {k: round(v, 1) for k, v in raw_stats.items() if k not in ['PLAYER_NAME', 'PLAYER_ID']},
            'injury': injuries.lookup(player['PLAYER_NAME'])
        })

    return jsonify({
        'your_team': user_team,
        'top_draft_pool': top_draft_pool
    })

@app.route('/team_analytics', methods=['POST'])
def team_analytics():
    data = request.json
    categories = data.get('categories', [])
    invert = data.get('invert', [])
    punt = data.get('punt', [])
    min_gp = int(data.get('min_gp', 20))
    user_pick = int(data.get('user_pick'))
    num_teams = int(data.get('num_teams'))
    num_rounds = int(data.get('num_rounds'))
    scoring = clean_scoring(data.get('scoring'))

    raw_df = pd.read_csv(PLAYER_DATA_FILE)

    # The page sends the roster it is showing, so the charts match it even if the settings changed since
    sent = data.get('team')
    if isinstance(sent, list) and sent and all(isinstance(n, str) for n in sent) \
            and set(sent) <= set(raw_df['PLAYER_NAME']):
        return jsonify(analytics_payload(raw_df, sent, min_gp))

    # Otherwise simulate the draft again to find the user's team
    global_ranked = fetch_and_rank_players(categories, invert, min_gp, punt_categories=None, scoring=scoring).reset_index(drop=True)
    user_ranked = fetch_and_rank_players(categories, invert, min_gp, punt_categories=punt, scoring=scoring).reset_index(drop=True)

    draft_order = []
    for rnd in range(num_rounds):
        order = list(range(num_teams))
        draft_order += order if rnd % 2 == 0 else order[::-1]

    user_names = []
    drafted_players = set()
    for pick_num in range(num_rounds * num_teams):
        team_idx = draft_order[pick_num]
        ranked = user_ranked if team_idx == user_pick - 1 else global_ranked
        available = ranked[~ranked['PLAYER_NAME'].isin(drafted_players)]
        if available.empty:
            continue
        player_name = available.iloc[0]['PLAYER_NAME']
        drafted_players.add(player_name)
        if team_idx == user_pick - 1:
            user_names.append(player_name)

    return jsonify(analytics_payload(raw_df, user_names, min_gp))


ANALYTICS_COUNTING = ['PTS', 'REB', 'AST', 'STL', 'BLK', 'FG3M', 'TOV']


def analytics_payload(raw_df, user_names, min_gp):
    """Your team next to the average player in the draft pool (players with at least min_gp games).

    Raw averages feed the side-by-side chart and the tooltips. The strength chart uses the same
    per-category z-scores as the draft ranking (FG% and FT% scored by impact, turnovers flipped),
    averaged over the roster, so every category sits on one scale.
    """
    pool = raw_df[raw_df['GP'] >= min_gp] if 'GP' in raw_df.columns else raw_df
    team = raw_df[raw_df['PLAYER_NAME'].isin(user_names)].drop_duplicates('PLAYER_NAME')
    team = team.set_index('PLAYER_NAME').loc[[n for n in user_names if n in set(team['PLAYER_NAME'])]].reset_index()

    def pct(frame, made, att):
        total = frame[att].sum()
        return round(float(frame[made].sum() / total * 100), 1) if total > 0 else 0.0

    league_averages = {c: round(float(pool[c].mean()), 2) for c in ANALYTICS_COUNTING}
    league_averages['FG_PCT'] = pct(pool, 'FGM', 'FGA')
    league_averages['FT_PCT'] = pct(pool, 'FTM', 'FTA')

    team_averages = {c: round(float(team[c].mean()), 2) if len(team) else 0.0 for c in ANALYTICS_COUNTING}
    team_averages['FG_PCT'] = pct(team, 'FGM', 'FGA')
    team_averages['FT_PCT'] = pct(team, 'FTM', 'FTA')

    # per-category z-scores, scored the same way as fetch_and_rank_players
    def z(series_pool, series_team):
        std = series_pool.std()
        if not std or len(series_team) == 0:
            return 0.0
        return float(((series_team - series_pool.mean()) / std).mean())

    category_z = {c: z(pool[c], team[c]) for c in ANALYTICS_COUNTING}
    category_z['TOV'] = -category_z['TOV']
    for key, made, att in (('FG_PCT', 'FGM', 'FGA'), ('FT_PCT', 'FTM', 'FTA')):
        rate = pool[made].sum() / pool[att].sum()
        category_z[key] = z(pool[made] - rate * pool[att], team[made] - rate * team[att])
    category_z = {k: round(v, 2) for k, v in category_z.items()}

    team_data = []
    for row in team.to_dict(orient='records'):
        stats = {c: round(float(row[c]), 1) for c in ANALYTICS_COUNTING}
        if row['FGA'] > 0:
            stats['FG_PCT'] = round(float(row['FGM'] / row['FGA'] * 100), 1)
        if row['FTA'] > 0:
            stats['FT_PCT'] = round(float(row['FTM'] / row['FTA'] * 100), 1)
        team_data.append({'name': row['PLAYER_NAME'], 'player_id': int(row.get('PLAYER_ID', 0) or 0), 'stats': stats})

    return {
        'team_data': team_data,
        'team_averages': team_averages,
        'league_averages': league_averages,
        'category_z': category_z,
        'pool_size': int(len(pool)),
        'stat_categories': ANALYTICS_COUNTING + ['FG_PCT', 'FT_PCT']
    }

@app.route('/season/stats')
def season_stats_route():
    """Per-game averages for the current season, scored and ranked."""
    try:
        data = season_stats.payload(
            min_gp=request.args.get('min_gp', type=int),
            refresh=request.args.get('refresh') == '1',            scoring=clean_scoring(request.args.get('scoring')),
        )
    except Exception:
        app.logger.exception('could not load current season stats')
        return jsonify({'error': 'Could not load current season stats.'}), 502
    return jsonify(data)

@app.route('/season/waiver')
def season_waiver_route():
    """Pickup candidates outside the top 110 who are trending up in minutes and production."""
    try:
        data = waiver.payload(
            window=request.args.get('window', default=waiver.DEFAULT_WINDOW, type=int),
            refresh=request.args.get('refresh') == '1',            scoring=clean_scoring(request.args.get('scoring')),
        )
    except Exception:
        app.logger.exception('could not build waiver wire list')
        return jsonify({'error': 'Could not load waiver wire help.'}), 502
    return jsonify(data)

@app.route('/season/gamelog/<espn_id>')
def season_gamelog_route(espn_id):
    """One player's games this season, oldest first, with fantasy points per game (for the form chart)."""
    if not espn_id.isdigit():
        return jsonify({'error': 'invalid player'}), 400
    games = waiver.player_games(espn_id)
    if games is None:
        return jsonify({'error': 'Could not load the game log.'}), 502
    return jsonify({'games': [{
        'date': g['date'],
        'opp': g['opp'],
        'result': g['result'],
        'min': g['MIN'],
        'pts': g['PTS'],
        'reb': g['REB'],
        'ast': g['AST'],
        'fp': round(fantasy_points(g), 1),
    } for g in games]})

if __name__ == '__main__':
    app.run(debug=True)
    
