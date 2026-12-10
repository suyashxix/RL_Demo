"""GST forecasts for the planner alongside an unchanged constant-velocity policy observation.

The policy keeps the observation it was trained on. This side channel keeps its own per-pedestrian
history (the role a tracker's IDs play on the robot), runs the pretrained GST predictor, and returns a
copy of the observation's track rows with GST means in the forecast slots plus GST's 1-sigma spread.

History positions come from the (possibly perturbed) observation, so track noise and delay reach the
predictor as they would on a robot. Identities come from the simulator: each observed row is assigned to
the nearest true pedestrian, which stands in for a tracker with correct associations.
"""
import os

import numpy as np
import torch


class GSTSide:
    def __init__(self, config, num_envs, device='cpu', match_radius=0.6, identities=None):
        from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv
        from waffle_pi.checkpoints import load_gst_args
        load_path = os.path.join(os.getcwd(), config.pred.model_dir)
        if not os.path.isdir(load_path):
            raise RuntimeError(f'GST model directory not found: {load_path}')
        self.args = load_gst_args(os.path.join(load_path, 'checkpoint', 'args.pickle'))
        self.device = torch.device(device)
        self.num_envs = num_envs
        # With tracker identities, history slots are tracker slots instead of simulator pedestrians.
        self.humans = identities if identities else config.sim.human_num + config.sim.human_num_range
        self.predictor = CrowdNavPredInterfaceMultiEnv(load_path=load_path, device=self.device, config=self.args,
                                                       num_env=num_envs, adjacent_mask=False)
        ratio = config.data.pred_timestep / config.env.time_step
        self.pred_interval = int(round(ratio))
        if self.pred_interval < 1 or abs(ratio - self.pred_interval) > 1e-6:
            raise ValueError('GST timestep must be an integer multiple of the control timestep')
        self.steps = self.args.pred_seq_len
        if self.steps != config.sim.predict_steps:
            raise ValueError('GST horizon differs from the observation forecast slots')
        self.buffer_len = (self.args.obs_seq_len - 1) * self.pred_interval + 1
        self.match_radius = match_radius
        self.frames = [[] for _ in range(num_envs)]
        self.rows = [None] * num_envs

    def reset_lane(self, i):
        self.frames[i].clear()
        self.rows[i] = None

    def observe(self, envs, spatial_edges, robot_nodes, identities=None, reused=None):
        """Record this tick's observed positions per pedestrian identity, for every lane.

        identities: optional per-lane arrays giving each observation row's tracker slot (-1 = none).
        Without them, rows are matched to the nearest simulator pedestrian.
        """
        for i, env in enumerate(envs):
            edges = np.asarray(spatial_edges[i], dtype=float).reshape(len(spatial_edges[i]), -1, 2)
            robot = np.asarray(robot_nodes[i], dtype=float).reshape(-1)[:2]
            position = np.full((self.humans, 2), -999.)
            valid = np.zeros(self.humans, bool)
            rows = np.full(len(edges), -1)
            if identities is not None:
                if reused is not None and reused[i] is not None and np.any(reused[i]):
                    # A slot now tracking a new person must not inherit the previous person's history.
                    for _, past_valid in self.frames[i]:
                        past_valid[np.flatnonzero(reused[i])] = False
                for r, j in enumerate(identities[i]):
                    if j >= 0 and not np.all(edges[r, 0] == 15.):
                        position[j], valid[j], rows[r] = edges[r, 0] + robot, True, j
                self.frames[i].append((position, valid))
                del self.frames[i][:-self.buffer_len]
                self.rows[i] = rows
                continue
            truth = np.array([(h.px, h.py) for h in env.humans], dtype=float).reshape(-1, 2)
            order = sorted((np.linalg.norm(truth - (row[0] + robot), axis=1).min(), r)
                           for r, row in enumerate(edges) if not np.all(row[0] == 15.) and len(truth))
            for _, r in order:
                distance = np.linalg.norm(truth - (edges[r, 0] + robot), axis=1)
                distance[valid[:len(truth)]] = np.inf
                j = int(np.argmin(distance))
                if distance[j] <= self.match_radius:
                    position[j], valid[j], rows[r] = edges[r, 0] + robot, True, j
            self.frames[i].append((position, valid))
            del self.frames[i][:-self.buffer_len]
            self.rows[i] = rows

    def forecast(self, spatial_edges, robot_nodes):
        """Per lane: track rows with GST means in the forecast slots, and sigma [row, step] (NaN if none)."""
        length = self.args.obs_seq_len
        history = np.full((self.num_envs, self.humans, length, 2), -999., dtype=np.float32)
        mask = np.zeros((self.num_envs, self.humans, length, 1), dtype=np.float32)
        for i, frames in enumerate(self.frames):
            for k in range(length):
                back = (length - 1 - k) * self.pred_interval
                if back < len(frames):
                    position, valid = frames[-1 - back]
                    history[i, valid, k] = position[valid]
                    mask[i, valid, k, 0] = 1.
        with torch.no_grad():
            out, out_mask = self.predictor.forward(torch.as_tensor(history, device=self.device),
                                                   torch.as_tensor(mask, device=self.device))
        out, out_mask = out.cpu().numpy(), out_mask.cpu().numpy()[..., 0].astype(bool)
        edges_out, sigma_out = [], []
        for i in range(self.num_envs):
            edges = np.array(spatial_edges[i], dtype=np.float32, copy=True)
            sigma = np.full((len(edges), self.steps), np.nan, dtype=np.float32)
            robot = np.asarray(robot_nodes[i], dtype=float).reshape(-1)[:2]
            for r, j in enumerate(self.rows[i] if self.rows[i] is not None else []):
                if j >= 0 and out_mask[i, j]:
                    edges[r, 2:] = (out[i, j, :, :2] - robot).reshape(-1)
                    sigma[r] = np.maximum(out[i, j, :, 2], out[i, j, :, 3])
            edges_out.append(edges)
            sigma_out.append(sigma)
        return edges_out, sigma_out
