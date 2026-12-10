"""Selective DAgger pilot with PPO roll-ins and a frozen reference policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from common import ROOT
from next_phase import INCUMBENT
from predictive import PredictiveShield
from risk_student import RiskResidual
from rl.networks.model import Policy
import runcfg
from vec import make_envs


def collect(out, seed, ticks):
    rng = np.random.default_rng(seed)
    teacher = PredictiveShield(0.35, 0.25, horizon=2.5, sequences=False)
    records = []
    cases = [('mixed', {'robot.visible': True, 'unicycle.unaware_frac': 0.5}),
             ('oblivious', {'robot.visible': False}),
             ('static', {'robot.visible': True, 'unicycle.unaware_frac': 0.5, 'unicycle.static_human_frac': 0.4})]
    for mode, overrides in cases:
        cfg, args, name = runcfg.build('corrected', 'D', overrides, algo={'num_processes': 4}, cuda=False)
        envs, base = make_envs(name, cfg, 4, seed * 1000 + 500_000, 'train', 'cpu')
        try:
            policy = Policy(envs.observation_space.spaces, envs.action_space, base_kwargs=args, base=cfg.robot.policy)
            policy.load_state_dict(torch.load(f'{INCUMBENT}/checkpoints/best_val.pt', weights_only=True,
                                              map_location='cpu'))
            policy.eval()
            hidden = {'human_node_rnn': torch.zeros(4, 1, policy.base.human_node_rnn_size),
                      'human_human_edge_rnn': torch.zeros(4, 6, policy.base.human_human_edge_rnn_size)}
            mask = torch.zeros(4, 1)
            obs = envs.reset()
            for _ in range(ticks):
                with torch.no_grad():
                    _, proposal, _, hidden = policy.act(obs, hidden, mask, deterministic=True)
                controls = proposal.numpy().copy()
                for i, env in enumerate(base.envs):
                    target, changed = controls[i], False
                    if mode != 'static':
                        target, changed = teacher.select(
                            controls[i], obs['robot_node'][i], obs['spatial_edges'][i], env.unicycle_cmd, env.actuator)
                    keep = changed or rng.random() < 0.25
                    if changed and rng.random() < 0.25:
                        controls[i] = target
                    if keep:
                        records.append(({k: v[i].numpy().copy() for k, v in obs.items()},
                                        proposal[i].numpy().copy(), np.asarray(target).copy(), changed, mode,
                                        controls[i].copy()))
                obs, _, done, _ = envs.step(controls)
                mask = torch.as_tensor(~done, dtype=torch.float32).unsqueeze(1)
        finally:
            envs.close()
    data = {key: np.stack([record[0][key] for record in records]) for key in records[0][0]}
    data.update(proposed=np.stack([r[1] for r in records]), expert=np.stack([r[2] for r in records]),
                changed=np.array([r[3] for r in records]), scene=np.array([r[4] for r in records]),
                executed=np.stack([r[5] for r in records]))
    np.savez_compressed(out / 'dagger.npz', **data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--ticks', type=int, default=260)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    data = collect(args.out, args.seed, args.ticks)
    model = RiskResidual()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    obs = {k: torch.as_tensor(data[k]) for k in ('robot_node', 'temporal_edges', 'spatial_edges')}
    proposed = torch.as_tensor(data['proposed'])
    target = torch.as_tensor(data['expert'], dtype=torch.float32).clamp(-1., 1.)
    changed = torch.as_tensor(data['changed'])
    losses = []
    for _ in range(8):
        for ids in torch.randperm(len(proposed)).split(64):
            predicted = model({k: v[ids] for k, v in obs.items()}, proposed[ids]).clamp(-1., 1.)
            errors = smooth_l1_loss(predicted, target[ids], reduction='none').mean(dim=1)
            loss = (errors * torch.where(changed[ids], 1., 2.)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
    torch.save(model.state_dict(), args.out / 'risk_residual.pt')
    meta = dict(seed=args.seed, ticks=args.ticks, checkpoint=INCUMBENT, transitions=len(proposed),
                labels=int(changed.sum()), learn_loss=losses)
    (args.out / 'run.json').write_text(json.dumps(meta, indent=2))
    print({k: v for k, v in meta.items() if k != 'learn_loss'})


if __name__ == '__main__':
    main()
