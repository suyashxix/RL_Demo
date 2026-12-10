"""Estimate pedestrian speed / detection range from a static-robot TurtleBot3 LiDAR capture (.jsonl).

Each line: {"stamp_sec", "stamp_nanosec", "robot": {...}, "scan": {"angle_min", "angle_increment", "ranges": [...]}}.
Method: per 1-degree bin median background range; foreground = valid returns >= 0.3 m closer than background;
cluster adjacent foreground beams (gap < 0.3 m) of 0.1-0.8 m width; track centroids frame to frame
(nearest neighbour < 0.5 m); report speeds of tracks lasting >= 1 s, measured over >= 0.5 s baselines.

Usage: python scripts/unicycle/lidar_walkby.py path/to/tb3_people_walkby.jsonl [--out result.json]
"""
import argparse
import json
import math

import numpy as np


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    out = []
    for r in rows:
        s = r['scan']
        rng = np.array([np.nan if v is None else float(v) for v in s['ranges']])
        rng[~np.isfinite(rng) | (rng <= 0.05)] = np.nan
        ang = s['angle_min'] + s['angle_increment'] * np.arange(len(rng))
        out.append((r['stamp_sec'] + 1e-9 * r['stamp_nanosec'], ang, rng))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    scans = load(a.path)
    bins = np.arange(0, 361)
    per_bin = [[] for _ in range(360)]
    for _, ang, rng in scans:
        b = (np.degrees(ang) % 360).astype(int)
        for bi, r in zip(b, rng):
            if np.isfinite(r):
                per_bin[bi].append(r)
    bg = np.array([np.median(v) if len(v) else np.nan for v in per_bin])
    frames = []
    for t, ang, rng in scans:
        b = (np.degrees(ang) % 360).astype(int)
        fg = np.isfinite(rng) & np.isfinite(bg[b]) & (rng < bg[b] - 0.3) & (rng < 8.0)
        pts = np.stack([rng * np.cos(ang), rng * np.sin(ang)], 1)
        clusters, cur = [], []
        for i in range(len(rng)):
            if fg[i] and (not cur or np.linalg.norm(pts[i] - pts[cur[-1]]) < 0.3):
                cur.append(i)
            else:
                if len(cur) >= 2:
                    clusters.append(cur)
                cur = [i] if fg[i] else []
        if len(cur) >= 2:
            clusters.append(cur)
        cents = []
        for c in clusters:
            w = np.linalg.norm(pts[c[-1]] - pts[c[0]])
            if 0.1 <= w <= 0.8:
                cents.append(pts[c].mean(0))
        frames.append((t, np.array(cents).reshape(-1, 2)))
    tracks, active = [], []
    for t, cents in frames:
        used = set()
        nxt = []
        for tr in active:
            j = -1
            if len(cents):
                d = np.linalg.norm(cents - tr[-1][1], axis=1)
                j = int(np.argmin(d))
            if j >= 0 and d[j] < 0.5 and j not in used and t - tr[-1][0] < 0.5:
                tr.append((t, cents[j]))
                used.add(j)
                nxt.append(tr)
            elif t - tr[-1][0] < 0.5:
                nxt.append(tr)  # missed detection; keep the track alive briefly
            else:
                tracks.append(tr)
        for j, c in enumerate(cents):
            if j not in used:
                nxt.append([(t, c)])
        active = nxt
    tracks += active
    speeds, ranges, durations = [], [], []
    for tr in tracks:
        if tr[-1][0] - tr[0][0] < 1.0:
            continue
        ts = np.array([p[0] for p in tr])
        xy = np.array([p[1] for p in tr])
        net = np.linalg.norm(xy[-1] - xy[0])
        if net < 0.5:  # static clutter
            continue
        # speed over >= 0.5 s baselines to suppress centroid jitter
        k = max(1, int(round(0.5 / np.median(np.diff(ts)))))
        v = np.linalg.norm(xy[k:] - xy[:-k], axis=1) / (ts[k:] - ts[:-k])
        speeds.append(float(np.median(v)))
        ranges.append(float(np.linalg.norm(xy, axis=1).max()))
        durations.append(float(ts[-1] - ts[0]))
    res = dict(file=a.path, scans=len(scans), duration_s=float(scans[-1][0] - scans[0][0]),
               moving_tracks=len(speeds), track_speed_m_s=[round(s, 3) for s in speeds],
               track_max_range_m=[round(r, 2) for r in ranges], track_duration_s=[round(d, 1) for d in durations],
               median_speed_m_s=float(np.median(speeds)) if speeds else None)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
