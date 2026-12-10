"""Instrumented recurrent PPO training for the native-unicycle crowd_sim (corrected or legacy path).

Uses the repository's own Policy (selfAttn_merge_srnn attention graph), RolloutStorage and PPO classes
with the same update as train.py; only the vectorised environment is in-process (no baselines/TF).

Example (curriculum stage A, corrected Waffle Pi model, constant-velocity predictor):
  python scripts/unicycle/train.py --variant corrected --stage A --seed 1 --steps 300000 --out unicycle_runs/A_s1
Previous configuration under the same protocol:
  python scripts/unicycle/train.py --variant legacy --stage D --seed 1 --steps 300000 --out unicycle_runs/legacyD_s1
"""
import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter

import numpy as np
import torch

from common import ROOT  # noqa: F401
import runcfg
from vec import make_envs
from rl.networks.model import Policy
from rl.networks.storage import RolloutStorage
from rl.ppo.ppo import PPO


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['corrected', 'legacy'], default='corrected')
    ap.add_argument('--stage', choices=list('ABCDE'), default='A')
    ap.add_argument('--set', action='append', default=[], help='config override, e.g. unicycle.w_max=0.24')
    ap.add_argument('--pred', choices=['const_vel', 'gst'], default='const_vel')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--steps', type=float, default=3e5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--num-processes', type=int, default=16)
    ap.add_argument('--num-steps', type=int, default=30)
    ap.add_argument('--num-mini-batch', type=int, default=2)
    ap.add_argument('--ppo-epoch', type=int, default=5)
    ap.add_argument('--lr', type=float, default=4e-5)
    ap.add_argument('--entropy-coef', type=float, default=0.0)
    ap.add_argument('--clip-param', type=float, default=0.2)
    ap.add_argument('--robot-frame', choices=['auto', 'on', 'off'], default='auto')
    ap.add_argument('--time-limit-bootstrap', choices=['auto', 'on', 'off'], default='auto',
                    help='treat timeouts as truncation (corrected default) instead of terminal (legacy)')
    ap.add_argument('--init', default=None, help='load policy weights with fresh optimizer and return statistics')
    ap.add_argument('--init-logstd', type=float, default=None,
                    help='overwrite the Gaussian log-std after initialisation (exploration-noise ablation)')
    ap.add_argument('--normalize-returns', action='store_true',
                    help='scale rewards by the running std of the discounted return (baselines VecNormalize ret=True)')
    ap.add_argument('--log-interval', type=int, default=5)
    ap.add_argument('--eval-interval', type=int, default=50)
    ap.add_argument('--eval-episodes', type=int, default=48)
    ap.add_argument('--paired-val', action='store_true',
                    help='select by mean success on fixed moving-only and two-standing mixed-awareness Stage D')
    ap.add_argument('--four-way-val', action='store_true', help='validate and select across all four scenarios')
    ap.add_argument('--imitation-steps', type=int, default=0,
                    help='DWA demonstration steps per lane before PPO on the corrected constant-velocity model')
    ap.add_argument('--save-interval', type=int, default=100)
    ap.add_argument('--stop-success', type=float, default=0.0,
                    help='stop once validation success >= this value in two consecutive evaluations')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()
    if args.variant == 'legacy' and (args.stage == 'E' or args.paired_val or args.four_way_val):
        ap.error('Stage E and paired validation require the corrected simulator')
    if args.imitation_steps < 0 or (args.imitation_steps and (
            args.variant != 'corrected' or args.pred != 'const_vel' or args.num_processes % 2)):
        ap.error('Imitation requires corrected constant-velocity PPO and an even lane count')
    return args


def explained_variance(pred, target):
    var = target.var()
    return float('nan') if var < 1e-8 else float(1 - (target - pred).var() / var)


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=False)
    os.mkdir(os.path.join(a.out, 'checkpoints'))
    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    algo = dict(num_processes=a.num_processes, num_steps=a.num_steps, num_mini_batch=a.num_mini_batch,
                ppo_epoch=a.ppo_epoch, lr=a.lr, entropy_coef=a.entropy_coef, clip_param=a.clip_param)
    rf = None if a.robot_frame == 'auto' else a.robot_frame == 'on'
    overrides = runcfg.parse_sets(a.set)
    cfg, args, env_name = runcfg.build(a.variant, a.stage, overrides, a.pred, algo, rf, cuda=not a.cpu)
    device = torch.device(cfg.training.device)
    proper = (a.variant == 'corrected') if a.time_limit_bootstrap == 'auto' else a.time_limit_bootstrap == 'on'
    meta = dict(cli=vars(a), env_name=env_name, robot_frame_obs=args.robot_frame_obs, proper_time_limits=proper,
                algo={k: getattr(args, k) for k in runcfg.ALGO_DEFAULTS}, config=runcfg.describe(cfg),
                overrides=overrides, torch=torch.__version__, device=str(device))
    with open(os.path.join(a.out, 'run.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)

    # training seeds: crowd_sim uses 2000 + seed + rank + nenv*k (disjoint from val 0.. and test 1000..)
    envs, base = make_envs(env_name, cfg, a.num_processes, a.seed * 1000, 'train', device)
    actor_critic = Policy(envs.observation_space.spaces, envs.action_space, base_kwargs=args,
                          base=cfg.robot.policy).to(device)
    if a.init:
        state = torch.load(a.init, map_location=device, weights_only=True)
        actor_critic.load_state_dict(state, strict=True)
    if a.init_logstd is not None:
        with torch.no_grad():
            actor_critic.dist.logstd._bias.fill_(a.init_logstd)
    if a.imitation_steps:
        from imitation import pretrain
        pretrain(actor_critic, a.seed, a.imitation_steps, a.num_processes, device, a.out)
    rollouts = RolloutStorage(a.num_steps, a.num_processes, envs.observation_space.spaces, envs.action_space,
                              args.human_node_rnn_size, args.human_human_edge_rnn_size)
    rollouts.to(device)
    agent = PPO(actor_critic, args.clip_param, args.ppo_epoch, args.num_mini_batch, args.value_loss_coef,
                args.entropy_coef, lr=args.lr, eps=args.eps, max_grad_norm=args.max_grad_norm)

    obs = envs.reset()
    for key in rollouts.obs:
        rollouts.obs[key][0].copy_(obs[key])
    from rl.vec_env.running_mean_std import RunningMeanStd
    ret_rms = RunningMeanStd(shape=()) if a.normalize_returns else None
    disc_ret = np.zeros(a.num_processes)

    num_updates = int(a.steps) // (a.num_steps * a.num_processes)
    fields = ['update', 'env_steps', 'wall_s', 'cpu_s', 'episodes', 'ep_return', 'ep_len', 'success', 'collision',
              'timeout', 'value_loss', 'policy_loss', 'entropy', 'approx_kl', 'clip_frac', 'grad_norm',
              'explained_var', 'adv_std', 'act_mean_0', 'act_mean_1', 'act_std_0', 'act_std_1', 'act_sat_0',
              'act_sat_1', 'logstd_0', 'logstd_1', 'exec_v_mean', 'exec_w_abs_mean', 'lr', 'ret_std']
    prog = open(os.path.join(a.out, 'progress.csv'), 'w', newline='')
    writer = csv.DictWriter(prog, fieldnames=fields)
    writer.writeheader()
    evf = open(os.path.join(a.out, 'eval.csv'), 'w', newline='')
    ev_writer = None
    eps_window, outcome = [], Counter()
    exec_v, exec_w = [], []
    t0, c0 = time.time(), time.process_time()
    best_val, good_evals = -1.0, 0

    from evaluate import evaluate_nn, summarise
    val_configs = {'nominal': cfg}
    if a.paired_val or a.four_way_val:
        from crowd_nav.configs.config_unicycle import STAGE_D_MIXED
        val_configs = {
            name: runcfg.build('corrected', 'D', dict(STAGE_D_MIXED, **{
                'unicycle.static_human_frac': fraction}), a.pred, algo, rf, cuda=not a.cpu)[0]
            for name, fraction in [('moving', 0.0), ('static', 0.4)]
        }
        if a.four_way_val:
            for name, flags in [('empty', {'unicycle.parked_humans': True}),
                                ('oblivious', {'robot.visible': False})]:
                val_configs[name] = runcfg.build('corrected', 'D', flags, a.pred, algo, rf, cuda=not a.cpu)[0]
    for j in range(num_updates):
        acts = []
        for step in range(a.num_steps):
            with torch.no_grad():
                o = {k: rollouts.obs[k][step] for k in rollouts.obs}
                h = {k: rollouts.recurrent_hidden_states[k][step] for k in rollouts.recurrent_hidden_states}
                value, action, logp, hxs = actor_critic.act(o, h, rollouts.masks[step])
            obs, reward, done, infos = envs.step(action)
            acts.append(action.cpu())
            for env in base.envs:
                ex = getattr(env, 'last_executed', None)
                if ex is not None:
                    exec_v.append(ex.v)
                    exec_w.append(abs(ex.r) / env.time_step)
            for info in infos:
                if 'episode' in info:
                    eps_window.append(info['episode'])
                    outcome[info['episode']['outcome']] += 1
            if ret_rms is not None:
                # reward scaling only (no mean shift): r / std(discounted return), clipped to +-10
                disc_ret = disc_ret * args.gamma + reward.numpy().reshape(-1)
                ret_rms.update(disc_ret)
                reward = torch.clamp(reward / float(np.sqrt(ret_rms.var + 1e-8)), -10., 10.)
                disc_ret[np.asarray(done, dtype=bool)] = 0.0
            masks = torch.tensor([[0.0] if d else [1.0] for d in done], dtype=torch.float32)
            bad = torch.tensor([[0.0] if ('bad_transition' in info and proper) else [1.0] for info in infos],
                               dtype=torch.float32)
            rollouts.insert(obs, hxs, action, logp, value, reward, masks, bad)
        with torch.no_grad():
            o = {k: rollouts.obs[k][-1] for k in rollouts.obs}
            h = {k: rollouts.recurrent_hidden_states[k][-1] for k in rollouts.recurrent_hidden_states}
            next_value = actor_critic.get_value(o, h, rollouts.masks[-1]).detach()
        rollouts.compute_returns(next_value, True, args.gamma, args.gae_lambda, proper)
        ev = explained_variance(rollouts.value_preds[:-1].flatten(), rollouts.returns[:-1].flatten())
        adv_std = float((rollouts.returns[:-1] - rollouts.value_preds[:-1]).std())
        value_loss, action_loss, entropy = agent.update(rollouts)
        rollouts.after_update()

        if j % a.log_interval == 0 or j == num_updates - 1:
            A = torch.cat(acts).numpy()
            n = max(1, len(eps_window))
            row = dict(update=j, env_steps=(j + 1) * a.num_steps * a.num_processes, wall_s=round(time.time() - t0, 1),
                       cpu_s=round(time.process_time() - c0, 1), episodes=len(eps_window),
                       ep_return=np.mean([e['r'] for e in eps_window]) if eps_window else float('nan'),
                       ep_len=np.mean([e['l'] for e in eps_window]) if eps_window else float('nan'),
                       success=sum(e['outcome'] == 'ReachGoal' for e in eps_window) / n,
                       collision=sum(e['outcome'] == 'Collision' for e in eps_window) / n,
                       timeout=sum(e['outcome'] == 'Timeout' for e in eps_window) / n,
                       value_loss=value_loss, policy_loss=action_loss, entropy=entropy, approx_kl=agent.last_kl,
                       clip_frac=agent.last_clipfrac, grad_norm=agent.last_grad_norm, explained_var=ev, adv_std=adv_std,
                       act_mean_0=A[:, 0].mean(), act_mean_1=A[:, 1].mean(), act_std_0=A[:, 0].std(),
                       act_std_1=A[:, 1].std(),
                       act_sat_0=float(np.mean(np.abs(A[:, 0]) > (1 if a.variant == 'corrected' else 0.087))),
                       act_sat_1=float(np.mean(np.abs(A[:, 1]) > (1 if a.variant == 'corrected' else 0.06))),
                       logstd_0=float(actor_critic.dist.logstd._bias[0]), logstd_1=float(actor_critic.dist.logstd._bias[1]),
                       exec_v_mean=float(np.mean(exec_v)) if exec_v else float('nan'),
                       exec_w_abs_mean=float(np.mean(exec_w)) if exec_w else float('nan'),
                       lr=agent.optimizer.param_groups[0]['lr'],
                       ret_std=float(np.sqrt(ret_rms.var)) if ret_rms is not None else 1.0)
            writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
            prog.flush()
            print('u%5d st%8d  ep%4d R%7.2f len%6.1f S%.2f C%.2f T%.2f  vl%.3f ent%.3f kl%.4f cf%.3f gn%.2f ev%.2f v%.3f w%.2f'
                  % (j, row['env_steps'], row['episodes'], row['ep_return'], row['ep_len'], row['success'],
                     row['collision'], row['timeout'], value_loss, entropy, agent.last_kl, agent.last_clipfrac,
                     agent.last_grad_norm, ev, row['exec_v_mean'], row['exec_w_abs_mean']), flush=True)
            eps_window, exec_v, exec_w = [], [], []

        last = j == num_updates - 1
        if (a.eval_interval and j % a.eval_interval == 0 and j > 0) or last:
            results = {
                name: evaluate_nn(actor_critic, val_cfg, env_name, a.eval_episodes, phase='val',
                                  num_envs=a.num_processes, device=device)
                for name, val_cfg in val_configs.items()
            }
            actor_critic.base.nenv = a.num_processes
            metrics = {name: result['summary'] for name, result in results.items()}
            summary = (summarise([episode for result in results.values() for episode in result['episodes']],
                                 cfg.env.time_limit) if a.paired_val or a.four_way_val else metrics['nominal'])
            summ = dict(update=j, env_steps=(j + 1) * a.num_steps * a.num_processes,
                        **summary)
            if a.paired_val or a.four_way_val:
                summ.update({f'{name}_{key}': scores[key] for name, scores in metrics.items()
                             for key in ('success', 'collision', 'timeout')})
            if ev_writer is None:
                ev_writer = csv.DictWriter(evf, fieldnames=list(summ.keys()))
                ev_writer.writeheader()
            ev_writer.writerow(summ)
            evf.flush()
            print('  [val] success %.3f collision %.3f timeout %.3f nav_time %.1f' %
                  (summ['success'], summ['collision'], summ['timeout'], summ['nav_time']), flush=True)
            if summ['success'] > best_val:
                best_val = summ['success']
                torch.save(actor_critic.state_dict(), os.path.join(a.out, 'checkpoints', 'best_val.pt'))
            good_evals = good_evals + 1 if (a.stop_success and summ['success'] >= a.stop_success) else 0
        if j % a.save_interval == 0 or last or good_evals >= 2:
            torch.save(actor_critic.state_dict(), os.path.join(a.out, 'checkpoints', '%05d.pt' % j))
        if good_evals >= 2:
            print('validation success criterion met; stopping at update', j)
            break
    torch.save(actor_critic.state_dict(), os.path.join(a.out, 'checkpoints', 'final.pt'))
    with open(os.path.join(a.out, 'done.json'), 'w') as f:
        json.dump(dict(updates=j + 1, env_steps=(j + 1) * a.num_steps * a.num_processes, wall_s=time.time() - t0,
                       cpu_s=time.process_time() - c0, best_val_success=best_val,
                       outcomes=dict(outcome)), f, indent=1)
    prog.close()
    evf.close()
    envs.close()


if __name__ == '__main__':
    main()
