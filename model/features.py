import math
import os
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

SESSION_COL = 'session_id'
LABEL_COL = 'label'

FEATURE_COLUMNS = [
    'total_events',
    'duration_ms',
    'total_distance',
    'net_displacement',
    'straightness',
    'mean_velocity',
    'std_velocity',
    'max_velocity',
    'mean_duration',
    'std_duration',
    'click_ratio',
    'keypress_ratio',
    'move_ratio',
    'scroll_ratio',
    'unique_targets',
    'entropy_targets',
]


def load_event_log(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ['timestamp_ms', 'action', 'page_x', 'page_y', 'label']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')

    if 'duration_ms' not in df.columns:
        df['duration_ms'] = 0
    if 'delta_x' not in df.columns:
        df['delta_x'] = df['page_x'].diff().fillna(0.0)
    if 'delta_y' not in df.columns:
        df['delta_y'] = df['page_y'].diff().fillna(0.0)
    if 'velocity' not in df.columns:
        df['velocity'] = np.hypot(df['delta_x'], df['delta_y']) / df['duration_ms'].replace(0, 1)

    if SESSION_COL not in df.columns:
        df[SESSION_COL] = os.path.splitext(os.path.basename(path))[0]

    return df


def load_event_directory(path: str) -> pd.DataFrame:
    if not os.path.isdir(path):
        raise ValueError(f'Path is not a directory: {path}')
    files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith('.csv')]
    if not files:
        raise ValueError(f'No CSV files found in directory: {path}')
    frames = [load_event_log(file_path) for file_path in sorted(files)]
    return pd.concat(frames, ignore_index=True)


def _entropy(values: Iterable) -> float:
    counts = pd.Series(values).value_counts(normalize=True)
    return float(-(counts * np.log2(counts + 1e-12)).sum())


def _group_event_stats(session: pd.DataFrame) -> Dict[str, float]:
    events = len(session)
    duration_ms = float(session['timestamp_ms'].max() - session['timestamp_ms'].min())
    if duration_ms < 1:
        duration_ms = float(session['duration_ms'].sum())

    deltas = np.hypot(session['delta_x'].astype(float), session['delta_y'].astype(float))
    total_distance = float(deltas.sum())
    first = session.iloc[0]
    last = session.iloc[-1]
    net_displacement = float(math.hypot(last['page_x'] - first['page_x'], last['page_y'] - first['page_y']))
    straightness = float(net_displacement / max(total_distance, 1.0))

    velocities = session['velocity'].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    durations = session['duration_ms'].astype(float).fillna(0.0)

    action_counts = session['action'].value_counts(normalize=True)
    click_ratio = float(action_counts.get('click', 0.0))
    keypress_ratio = float(action_counts.get('keypress', 0.0))
    move_ratio = float(action_counts.get('move', 0.0))
    scroll_ratio = float(action_counts.get('scroll', 0.0))

    return {
        'total_events': float(events),
        'duration_ms': duration_ms,
        'total_distance': total_distance,
        'net_displacement': net_displacement,
        'straightness': straightness,
        'mean_velocity': float(velocities.mean()),
        'std_velocity': float(velocities.std(ddof=0)),
        'max_velocity': float(velocities.max()),
        'mean_duration': float(durations.mean()),
        'std_duration': float(durations.std(ddof=0)),
        'click_ratio': click_ratio,
        'keypress_ratio': keypress_ratio,
        'move_ratio': move_ratio,
        'scroll_ratio': scroll_ratio,
        'unique_targets': float(session['target'].nunique() if 'target' in session.columns else 0.0),
        'entropy_targets': _entropy(session['target']) if 'target' in session.columns else 0.0,
    }


def extract_features(df: pd.DataFrame, session_col: str = SESSION_COL) -> pd.DataFrame:
    if session_col not in df.columns:
        raise ValueError(f'Session column is missing: {session_col}')

    records: List[Dict[str, float]] = []
    labels: List[str] = []
    session_ids: List[str] = []

    for session_id, group in df.groupby(session_col):
        if group.empty:
            continue
        stats = _group_event_stats(group.sort_values('timestamp_ms'))
        records.append(stats)
        labels.append(group[LABEL_COL].mode().iloc[0])
        session_ids.append(session_id)

    result = pd.DataFrame(records)
    result[SESSION_COL] = session_ids
    result[LABEL_COL] = labels
    result.set_index(SESSION_COL, inplace=True)
    return result[[LABEL_COL] + FEATURE_COLUMNS]


def build_feature_matrix(data_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    if os.path.isdir(data_path):
        df = load_event_directory(data_path)
    else:
        df = load_event_log(data_path)
    features = extract_features(df)
    features.set_index(SESSION_COL, inplace=True)
    X = features[FEATURE_COLUMNS].fillna(0.0)
    y = features[LABEL_COL].astype(str)
    return X, y
