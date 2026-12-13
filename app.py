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
    
    # Get the user's team from the draft simulation
    scoring = clean_scoring(data.get('scoring'))
    global_ranked = fetch_and_rank_players(categories, invert, min_gp, punt_categories=None, scoring=scoring).reset_index(drop=True)
    user_ranked = fetch_and_rank_players(categories, invert, min_gp, punt_categories=punt, scoring=scoring).reset_index(drop=True)
    
    # Load raw player data
    raw_df = pd.read_csv(PLAYER_DATA_FILE)
    columns_needed = ['PLAYER_NAME', 'PTS', 'REB', 'AST', 'STL', 'BLK', 'FGM', 'FGA', 'FTM', 'FTA', 'FG3M', 'TOV']
    if 'PLAYER_ID' in raw_df.columns:
        columns_needed = ['PLAYER_NAME', 'PLAYER_ID'] + columns_needed[1:]
    raw_df = raw_df[[col for col in columns_needed if col in raw_df.columns]]
    
    # Simulate draft to get user's team
    draft_order = []
    for rnd in range(num_rounds):
        order = list(range(num_teams))
        draft_order += order if rnd % 2 == 0 else order[::-1]
    
    team_rosters = {i: [] for i in range(num_teams)}
    drafted_players = set()
    
    for pick_num in range(num_rounds * num_teams):
        team_idx = draft_order[pick_num]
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
            'stats': {k: round(v, 1) for k, v in raw_stats.items() if k not in ['PLAYER_NAME', 'PLAYER_ID']}
        })
    
    user_team = team_rosters[user_pick - 1]
    
    # Calculate league averages for each stat category
    league_averages = {}
    stat_categories = ['PTS', 'REB', 'AST', 'STL', 'BLK', 'FG3M', 'TOV']
    
    for category in stat_categories:
        if category in raw_df.columns:
            league_averages[category] = round(raw_df[category].mean(), 2)
    
    # Calculate FG% and FT% averages
    if 'FGM' in raw_df.columns and 'FGA' in raw_df.columns:
        league_averages['FG_PCT'] = round((raw_df['FGM'].sum() / raw_df['FGA'].sum()) * 100, 1)
    if 'FTM' in raw_df.columns and 'FTA' in raw_df.columns:
        league_averages['FT_PCT'] = round((raw_df['FTM'].sum() / raw_df['FTA'].sum()) * 100, 1)
    
    # Prepare team data for charts
    team_data = []
    for player in user_team:
        player_stats = player['stats']
        player_data = {
            'name': player['name'],
            'player_id': player['player_id'],
            'stats': {}
        }
        
        # Add raw stats
        for category in stat_categories:
            if category in player_stats:
                player_data['stats'][category] = player_stats[category]
        
        # Add percentage stats
        if 'FGM' in player_stats and 'FGA' in player_stats and player_stats['FGA'] > 0:
            player_data['stats']['FG_PCT'] = round((player_stats['FGM'] / player_stats['FGA']) * 100, 1)
        if 'FTM' in player_stats and 'FTA' in player_stats and player_stats['FTA'] > 0:
            player_data['stats']['FT_PCT'] = round((player_stats['FTM'] / player_stats['FTA']) * 100, 1)
        
        team_data.append(player_data)
    
    return jsonify({
        'team_data': team_data,
        'league_averages': league_averages,
        'stat_categories': stat_categories + ['FG_PCT', 'FT_PCT']
    })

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
    
