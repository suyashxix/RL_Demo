"""Risk-conditioned, separately checkpointed residual over the frozen PPO policy."""

import torch
from torch import nn


class RiskResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.track = nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 16), nn.Tanh())
        self.control = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 2))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)

    def forward(self, obs, proposed):
        node = obs['robot_node'].squeeze(1)
        velocity = obs['temporal_edges'].squeeze(1)
        tracks = obs['spatial_edges']
        position = tracks[..., :2]
        ped_velocity = (tracks[..., -2:] - position) / (0.25 * (tracks.shape[-1] // 2 - 1))
        relative = ped_velocity - velocity[:, None]
        dot = (position * relative).sum(dim=-1)
        closing = -dot / torch.linalg.vector_norm(position, dim=-1).clamp_min(1e-6)
        tca = (-dot / relative.square().sum(dim=-1).clamp_min(1e-6)).clamp(0., 2.5)
        gap = torch.linalg.vector_norm(position + tca[..., None] * relative, dim=-1) - node[:, 2:3] - 0.35
        moving = torch.linalg.vector_norm(ped_velocity, dim=-1) > 0.08
        visible = ~(position == 15.).all(dim=-1)
        active = visible & moving & (closing > 0.) & (tca < 2.5) & (gap < 0.4)
        risk = torch.where(active, (1. - gap / 0.4).clamp(0., 1.) * (1. - tca / 2.5), 0.)
        cosine, sine = node[:, 6].cos(), node[:, 6].sin()

        def body(v):
            return torch.stack((v[..., 0] * cosine[:, None] + v[..., 1] * sine[:, None],
                                -v[..., 0] * sine[:, None] + v[..., 1] * cosine[:, None]), dim=-1)

        features = torch.cat((body(position), body(relative), closing[..., None], tca[..., None],
                              gap[..., None], (gap < 0.)[..., None]), dim=-1)
        weights = risk / risk.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (self.track(features) * weights[..., None]).sum(dim=1)
        goal = body((node[:, 3:5] - node[:, :2])[:, None]).squeeze(1)
        base = proposed.clamp(-1., 1.)
        command_features = torch.cat((goal, node[:, 7:10], base, risk.amax(dim=1, keepdim=True)), dim=-1)
        correction = 2. * torch.tanh(self.control(torch.cat((pooled, command_features), dim=-1)))
        action = (base + correction).clamp(-1., 1.)
        return torch.where(active.any(dim=1, keepdim=True), action, proposed)
