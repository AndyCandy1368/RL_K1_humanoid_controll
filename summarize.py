#!/usr/bin/env python3
"""Aggregate official single-run CSVs without modifying official scoring."""
import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path


def summarize(folder):
    rows = []
    low = 0
    missing_logs = 0
    for path in sorted(folder.glob('run_*.csv')):
        with path.open(newline='') as f:
            batch = list(csv.DictReader(f))
        if len(batch) != 1:
            raise ValueError(f'Expected one row in {path}, got {len(batch)}')
        rows.extend(batch)
        log = path.with_suffix('.log')
        if log.exists():
            low += bool(re.search(r'\[LOW PASS[^\]]*\]\s*3/3', log.read_text(errors='replace')))
        else:
            missing_logs += 1
    if not rows:
        raise ValueError(f'No run_*.csv in {folder}')
    laps = [float(r['lap_time_s']) for r in rows if r['status'] in ('finished','bonus') and r['goal_scored']=='1' and r['lap_time_s']]
    bonuses = sum(r['bonus']=='1' for r in rows)
    n = len(rows)
    return dict(runs=n, laps=len(laps), lap_pct=100*len(laps)/n, bonuses=bonuses, bonus_pct=100*bonuses/n,
                mean_lap_s=st.mean(laps) if laps else None, std_lap_s=st.pstdev(laps) if laps else None,
                mean_wall_hits=st.mean(float(r['wall_hits']) for r in rows),
                mean_respawns=st.mean(float(r['respawns']) for r in rows),
                low_passes=None if missing_logs else low, missing_logs=missing_logs)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('folder',type=Path)
    args=p.parse_args(); result=summarize(args.folder)
    print(json.dumps(result,ensure_ascii=False,indent=2))
