"""Replay recorded shield failures with constant and multi-command counterfactuals."""

import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path

import numpy as np

from common import ROOT  # noqa: F401
from controllers import pedestrian_paths
from crowd_sim.envs.utils.waffle_actuator import UnicycleCommand, WaffleActuator, WaffleDriveParams, arc_step
from predictive import PredictiveShield, closest_approach


def audit(raw, horizon, lookback):
    stats = Counter()
    pose_errors, yaw_errors, ideal_errors, intervention_leads, last_interventions = [], [], [], [], []
    episodes = {e['seed']: e for e in raw['episodes']}
    evaluator = PredictiveShield(0.35, 0.25, horizon=horizon, uncertainty=0.)
    instant = WaffleActuator(WaffleDriveParams(delay_s=0., tau_s=0.001), 0.25)
    for failure in raw['failures']:
        stats['collisions'] += 1
        episode = episodes[failure['seed']]
        first = episode['first_intervention']
        if first is not None:
            intervention_leads.append((episode['steps'] - first) * 0.25)
        else:
            stats['never_intervened'] += 1
        states = failure['states']
        last_interventions.extend([(i + 1) * 0.25 for i, state in enumerate(reversed(states))
                                   if state['changed']][:1])
        selected = states[max(0, len(states) - lookback)]
        flags = set()
        for state in states:
            cmd = UnicycleCommand(v_cmd=state['command'][0], w_cmd=state['command'][1])
            model = WaffleActuator(WaffleDriveParams(), 0.25)
            model.wheels, model.queue = state['wheels'], state['queue'].copy()
            x, y, *_ = state['node'][0]
            yaw = state['node'][0][6]
            target = copy(cmd)(state['executed'])
            trace = model.rollout(yaw, np.asarray([[target]]))[0]
            predicted = trace[-1].copy()
            predicted[:2] += [x, y]
            actual = np.asarray(state['next_pose'])
            pose_errors.append(float(np.linalg.norm(predicted[:2] - actual[:2])))
            yaw_error = predicted[2] - actual[2]
            yaw_errors.append(float(abs(np.arctan2(np.sin(yaw_error), np.cos(yaw_error)))))
            ideal = arc_step(x, y, yaw, *target, 0.25)
            ideal_errors.append(float(np.linalg.norm(np.asarray(ideal[:2]) - actual[:2])))
            if state is states[-1]:
                tracks = pedestrian_paths(state['tracks'], model.h * np.arange(len(trace) + 1), 0.25)
                if len(tracks):
                    relative = tracks - np.vstack((np.zeros((1, 2)), trace[:, :2]))
                    _, distance = closest_approach(relative[:, :-1], np.diff(relative, axis=1), 1.)
                    stats['contact_tick_forecast_clear'] += bool(distance.min() >= state['node'][0][2] + 0.35)
                else:
                    stats['contact_tick_no_tracks'] += 1
            _, _, details = evaluator.select(state['proposed'], state['node'], state['tracks'], cmd, model,
                                              audit=True)
            if not details:
                continue
            if np.linalg.norm(actual[:2] - [x, y]) <= 0.03 * 0.25 and details['escape_while_moving']:
                flags.add('stop_with_moving_alternative_recently')
            if state is selected:
                stats['states_with_tracks'] += 1
                for key in ('proposal', 'hold', 'sequence'):
                    stats[f'{key}_clear'] += details[f'{key}_gap'] >= 0.
                stats['sequence_only_clear'] += details['sequence_gap'] >= 0. > details['hold_gap']
                stats['reach_disk_covered'] += details['reach_disk_covered']
                stats['reach_disk_covered_small_radius'] += details['reach_disk_covered_small_radius']
                _, _, optimistic = evaluator.select(state['proposed'], state['node'], state['tracks'],
                                                    cmd, instant, audit=True)
                stats['clear_only_without_lag'] += optimistic['sequence_gap'] >= 0. > details['sequence_gap']
        stats.update(flags)
    return {**stats, 'lookback_ticks': lookback,
            'position_error_p95_m': float(np.quantile(pose_errors, 0.95)) if pose_errors else None,
            'yaw_error_p95_rad': float(np.quantile(yaw_errors, 0.95)) if yaw_errors else None,
            'instant_twist_error_p95_m': float(np.quantile(ideal_errors, 0.95)) if ideal_errors else None,
            'intervention_lead_median_s': float(np.median(intervention_leads)) if intervention_leads else None,
            'last_intervention_median_s': float(np.median(last_interventions)) if last_interventions else None,
            'intervention_in_last_half_second': sum(t <= 0.5 for t in intervention_leads)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path)
    parser.add_argument('--horizon', type=float, default=2.5)
    args = parser.parse_args()
    raw = json.loads(args.record.read_text())
    print(json.dumps([audit(raw, args.horizon, tick) for tick in (1, 4, 8, 16)], indent=2))


if __name__ == '__main__':
    main()
