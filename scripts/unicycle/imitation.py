"""Collect moving-crowd DWA demonstrations and warm-start the existing policy."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

import runcfg
from controllers import DWAPolicy
from vec import make_envs


def pretrain(policy, seed, steps, nenv, device, out):
    # Equal numbers of mixed and non-yielding lanes, no stationary-obstacle labels.
    groups = [
        make_envs(name, cfg, nenv // 2, seed * 1000 + offset, 'train', 'cpu')
        for offset, visible in [(100_000, True), (200_000, False)]
        for cfg, _, name in [runcfg.build('corrected', 'D', {
            'robot.visible': visible, 'unicycle.unaware_frac': 0.5}, cuda=False)]
    ]
    teacher = DWAPolicy()
    obs = [envs.reset() for envs, _ in groups]
    masks = np.zeros(nenv, dtype=np.float32)
    records = []
    try:
        for _ in range(steps):
            actions = []
            for (_, base), ob in zip(groups, obs):
                edges = ob['spatial_edges'].numpy()
                actions.append(np.asarray([teacher(env, {'spatial_edges': edges[i]})
                                           for i, env in enumerate(base.envs)], dtype=np.float32))
            records.append(({
                key: torch.cat([batch[key] for batch in obs]) for key in obs[0]
            }, np.concatenate(actions), masks.copy()))
            transitions = [envs.step(action) for (envs, _), action in zip(groups, actions)]
            obs = [transition[0] for transition in transitions]
            masks = (~np.concatenate([transition[2] for transition in transitions])).astype(np.float32)
    finally:
        for envs, _ in groups:
            envs.close()

    path = Path(out)
    np.savez_compressed(path / 'dwa_demonstrations.npz',
                        **{key: torch.stack([r[0][key] for r in records]).numpy() for key in obs[0]},
                        expert_action=np.stack([r[1] for r in records]), mask=np.stack([r[2] for r in records]))
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    hidden = {
        'human_node_rnn': torch.zeros(nenv, 1, policy.base.human_node_rnn_size, device=device),
        'human_human_edge_rnn': torch.zeros(nenv, obs[0]['spatial_edges'].shape[1] + 1,
                                            policy.base.human_human_edge_rnn_size, device=device),
    }
    with (path / 'imitation.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['demo_transitions_seen', 'loss', 'grad_norm'])
        for step, (batch, expert, mask) in enumerate(records, 1):
            _, action, _, hidden = policy.act(
                {k: v.to(device) for k, v in batch.items()}, hidden,
                torch.as_tensor(mask, device=device).unsqueeze(1), deterministic=True)
            hidden = {k: v.detach() for k, v in hidden.items()}
            expert = torch.as_tensor(expert, device=device)
            # Saturated expert actions accept policy means beyond the same command bound.
            error = action - expert
            error = torch.where((expert.abs() >= 1) & (error * expert > 0), 0, error)
            loss = smooth_l1_loss(error, torch.zeros_like(error))
            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            writer.writerow([step * nenv, loss.item(), norm.item()])
    torch.save(policy.state_dict(), path / 'checkpoints' / 'after_imitation.pt')
