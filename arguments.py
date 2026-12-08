import argparse

import torch


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='RL')

    # the saving directory for train.py
    parser.add_argument(
        '--output_dir', type=str, default='trained_models/my_model')

    # resume training from an existing checkpoint or not
    parser.add_argument(
        '--resume', default=False, action='store_true')
    # if resume = True, load from the following checkpoint
    parser.add_argument(
        '--load-path', default='trained_models/GST_predictor_non_rand/checkpoints/41200.pt',
        help='path of weights for resume training')
    parser.add_argument(
        '--overwrite',
        default=True,
        action='store_true',
        help = "whether to overwrite the output directory in training")
    parser.add_argument(
        '--num_threads',
        type=int,
        default=1,
        help="number of threads used for intraop parallelism on CPU")
    # only implement in testing
    parser.add_argument(
        '--phase', type=str, default='test')

    parser.add_argument(
        '--cuda-deterministic',
        action='store_true',
        default=False,
        help="sets flags for determinism when using CUDA (potentially slow!)")

    # only works for gpu only (although you can make it work on cpu after some minor fixes)
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        default=False,
        help='disables CUDA training')
    parser.add_argument(
        '--seed', type=int, default=425, help='random seed (default: 1)')

    parser.add_argument(
        '--num-processes',
        type=int,
        default=16,
        help='how many training processes to use (default: 16)')

    parser.add_argument(
        '--num-mini-batch',
        type=int,
        default=2,
        help='number of batches for ppo (default: 32)')
    parser.add_argument(
        '--num-steps',
        type=int,
        default=30,
        help='number of forward steps in A2C (default: 5)')
    parser.add_argument(
        '--recurrent-policy',
        action='store_true',
        default=True,
        help='use a recurrent policy')

    parser.add_argument(
        '--ppo-epoch',
        type=int,
        default=5,
        help='number of ppo epochs (default: 4)')
    parser.add_argument(
        '--clip-param',
        type=float,
        default=0.2,
        help='ppo clip parameter (default: 0.2)')
    parser.add_argument(
        '--value-loss-coef',
        type=float,
        default=0.5,
        help='value loss coefficient (default: 0.5)')
    parser.add_argument(
        '--entropy-coef',
        type=float,
        default=0.0,
        help='entropy term coefficient (default: 0.01)')
    parser.add_argument(
        '--lr', type=float, default=4e-5, help='learning rate (default: 7e-4)')
    parser.add_argument(
        '--eps',
        type=float,
        default=1e-5,
        help='RMSprop optimizer epsilon (default: 1e-5)')
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.99,
        help='RMSprop optimizer apha (default: 0.99)')
    parser.add_argument(
        '--gamma',
        type=float,
        default=0.99,
        help='discount factor for rewards (default: 0.99)')
    parser.add_argument(
        '--max-grad-norm',
        type=float,
        default=0.5,
        help='max norm of gradients (default: 0.5)')
    # 10e6 for holonomic, 20e6 for unicycle
    parser.add_argument(
        '--num-env-steps',
        type=int,
        default=20e6,
        help='number of environment steps to train (default: 10e6)')
    # True for unicycle, False for holonomic
    parser.add_argument(
        '--use-linear-lr-decay',
        action='store_true',
        default=False,
        help='use a linear schedule on the learning rate')
    parser.add_argument(
        '--algo', default='ppo', help='algorithm to use: a2c | ppo | acktr')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=200,
        help='save interval, one save per n updates (default: 100)')
    parser.add_argument(
        '--use-gae',
        action='store_true',
        default=True,
        help='use generalized advantage estimation')
    parser.add_argument(
        '--gae-lambda',
        type=float,
        default=0.95,
        help='gae lambda parameter (default: 0.95)')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=20,
        help='log interval, one log per n updates (default: 10)')
    parser.add_argument(
        '--use-proper-time-limits',
        action='store_true',
        default=False,
        help='compute returns taking into account time limits')

    # for srnn only
    # RNN size
    parser.add_argument('--human_node_rnn_size', type=int, default=128,
                        help='Size of Human Node RNN hidden state')
    parser.add_argument('--human_human_edge_rnn_size', type=int, default=256,
                        help='Size of Human Human Edge RNN hidden state')
    parser.add_argument(
        '--aux-loss',
        action='store_true',
        default=False,
        help='auxiliary loss on human nodes outputs')


    # Input and output size
    parser.add_argument('--human_node_input_size', type=int, default=3,
                        help='Dimension of the node features')
    parser.add_argument('--human_human_edge_input_size', type=int, default=2,
                        help='Dimension of the edge features')
    parser.add_argument('--human_node_output_size', type=int, default=256,
                        help='Dimension of the node output')

    # Embedding size
    parser.add_argument('--human_node_embedding_size', type=int, default=64,
                        help='Embedding size of node features')
    parser.add_argument('--human_human_edge_embedding_size', type=int, default=64,
                        help='Embedding size of edge features')

    # Attention vector dimension
    parser.add_argument('--attention_size', type=int, default=64,
                        help='Attention size')

    # Sequence length
    parser.add_argument('--seq_length', type=int, default=30,
                        help='Sequence length')

    # use self attn in human states or not
    parser.add_argument('--use_self_attn', type=bool, default=True,
                        help='Attention size')

    # use attn between humans and robots or not (todo: implment this in network models)
    parser.add_argument('--use_hr_attn', type=bool, default=True,
                        help='Attention size')

    # No prediction: for orca, sf, old_srnn, selfAttn_srnn_noPred ablation: 'CrowdSimVarNum-v0',
    # for constant velocity Pred, ground truth Pred: 'CrowdSimPred-v0'
    # gst pred: 'CrowdSimPredRealGST-v0'
    parser.add_argument(
        '--env-name',
        default='CrowdSimPredRealGST-v0',
        help='name of the environment')


    # sort all humans and squeeze them to the front or not
    parser.add_argument('--sort_humans', type=bool, default=True)


    parser.add_argument('--waffle-pi', action='store_true')
    parser.add_argument('--waffle-speed', type=float, default=0.26)
    parser.add_argument('--waffle-radius', type=float, default=0.25)
    parser.add_argument('--waffle-sensor-range', type=float, default=3.)
    parser.add_argument('--waffle-arena', type=float, default=2.5)
    parser.add_argument('--waffle-humans', type=int, default=4)
    parser.add_argument('--waffle-timeout', type=float, default=90.)
    parser.add_argument('--waffle-motor-tau', type=float, default=0.15)
    parser.add_argument('--waffle-wheel-accel', type=float, default=12.)
    parser.add_argument('--freeze-human-attention', action='store_true')
    parser.add_argument('--fast-training', action='store_true')
    parser.add_argument('--waffle-eval-episodes', type=int, default=0)
    parser.add_argument('--waffle-replay', default=None, help='Precomputed crowd trajectory .npz pool')
    parser.add_argument('--waffle-build-pool', default=None, help='Generate a crowd trajectory pool at this .npz path')
    parser.add_argument('--waffle-pool-count', type=int, default=1024)
    parser.add_argument('--waffle-compile-dynamics', action='store_true')
    parser.add_argument('--compile-policy', action='store_true')
    parser.add_argument('--compile-gst', action='store_true')
    parser.add_argument('--compile-mode', choices=['default','reduce-overhead','max-autotune'], default='default')
    parser.add_argument('--masked-gru', action='store_true')
    parser.add_argument('--amp-bf16', action='store_true')
    parser.add_argument('--fused-adam', action='store_true')
    parser.add_argument('--gae-backend', choices=['reference','scan','triton'], default='reference')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--waffle-live-orca', action='store_true')
    parser.add_argument('--waffle-reactive-humans', action='store_true')
    parser.add_argument('--waffle-occlusion', action='store_true')
    parser.add_argument('--waffle-noise', type=float, default=0., help='Synthetic detection error scale, metres')
    parser.add_argument('--waffle-dropout', type=float, default=0.)
    parser.add_argument('--waffle-pose-drift', type=float, default=0., help='Per-tick odometry drift scale, metres')
    parser.add_argument('--waffle-detection-delay', type=int, default=0, help='Fixed number of policy ticks')
    parser.add_argument('--waffle-calibration', default=None, help='Offline motor-fit JSON')
    parser.add_argument('--waffle-actuation-delay', type=int, default=0, help='Tensor simulator command delay in policy ticks')
    parser.add_argument('--waffle-dynamics-randomization', type=float, default=0., help='Fractional tau/acceleration variation')
    parser.add_argument('--waffle-eval-json', default=None)
    parser.add_argument('--benchmark-updates', type=int, default=0)
    parser.add_argument('--benchmark-warmup', type=int, default=2)
    parser.add_argument('--cuda-graph-actor', action='store_true')
    parser.add_argument('--cuda-graph-gst', action='store_true')
    parser.add_argument('--gst-adjacent-mask', action='store_true',
                        help='Use training-consistent adjacent visibility masks for GST displacements')
    parser.add_argument('--cuda-graph-ppo', action='store_true')
    parser.add_argument('--waffle-native-action', action='store_true',
                        help='Train latent forward speed and yaw rate instead of Cartesian velocity')
    parser.add_argument('--waffle-init-cartesian', action='store_true',
                        help='Transfer compatible checkpoint layers and reset native action head')
    parser.add_argument('--waffle-angular-speed', type=float, default=1.82)
    parser.add_argument('--waffle-safety-calibration', default=None,
                        help='Measured safety gate JSON; simulation uses its clearance parameters')
    parser.add_argument('--save-training-state', action='store_true')
    parser.add_argument('--continue-state', default=None,
                        help='Restore full learner state; num-env-steps is an additional budget')
    parser.add_argument('--retune-optimizer', action='store_true',
                        help='On continuation explicitly use CLI lr, entropy and clip settings')
    parser.add_argument('--curriculum-transition', action='store_true',
                        help='Permit changed crowd capacity and scenario settings at a fresh rollout boundary')
    parser.add_argument('--fresh-continuation-rng', action='store_true',
                        help='Use a fresh random stream instead of restored learner RNG')
    parser.add_argument('--adaptive-kl', type=float, default=0.,
                        help='Target approximate KL for bounded learning-rate adaptation; zero disables')
    parser.add_argument('--lr-min', type=float, default=1e-6)
    parser.add_argument('--lr-max', type=float, default=3e-4)
    parser.add_argument('--waffle-fidelity-profile', default=None)
    parser.add_argument('--waffle-require-measured', action='store_true')
    parser.add_argument('--waffle-fidelity-sha', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--waffle-scene-split', choices=['train','validation','test'],default='train')
    parser.add_argument('--waffle-detector-weights',default=None,help='Actual DR-SPAAM inference on simulated scans')
    parser.add_argument('--waffle-detector-sha',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--waffle-gazebo',action='store_true',help='Actual Gazebo Harmonic Waffle Pi, no tensor fallback')
    parser.add_argument('--waffle-gazebo-model',default=None,help='Installed official Jazzy Waffle Pi model.sdf')
    parser.add_argument('--waffle-gazebo-worker',default='build/gazebo/waffle_gazebo_worker')
    parser.add_argument('--waffle-gazebo-logs',default='gazebo_runs/workers')
    parser.add_argument('--waffle-gazebo-timeout',type=float,default=120.)
    parser.add_argument('--waffle-gazebo-detector-device',default='cpu',help='cpu, cuda:N, or learner (rank-local device)')
    parser.add_argument('--waffle-gazebo-model-sha',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--waffle-gazebo-worker-sha',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--waffle-safety-sha',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--ddp-bucket-view',action='store_true')
    parser.add_argument('--ddp-bucket-mb',type=float,default=25.)
    parser.add_argument('--robot-frame-obs', action='store_true',
                        help='Unicycle: feed goal, velocity and human positions in the robot heading frame')
    parser.add_argument('--ppo-stop-kl',type=float,default=0.,help='Optional global approximate KL early termination after each PPO epoch')
    args = parser.parse_args(argv)
    if not 0<args.ddp_bucket_mb<=1024 or not 0<=args.ppo_stop_kl<1:
        parser.error('Invalid DDP bucket or PPO KL stop limit')
    if args.waffle_gazebo:
        if not args.waffle_pi or not args.waffle_native_action:
            parser.error('Gazebo requires --waffle-pi --waffle-native-action')
        if args.waffle_live_orca or args.waffle_replay or args.waffle_build_pool:
            parser.error('Choose exactly one simulator backend')
        if not args.waffle_gazebo_model or not args.waffle_fidelity_profile or not args.waffle_detector_weights:
            parser.error('Gazebo requires official model, explicit fidelity profile and detector weights')
        if args.use_proper_time_limits:
            parser.error('Gazebo uses finite task-horizon termination, not truncation bootstrap')

    args.cuda = not args.no_cuda and torch.cuda.is_available()

    assert args.algo in ['a2c', 'ppo', 'acktr']
    if args.recurrent_policy:
        assert args.algo in ['a2c', 'ppo'], \
            'Recurrent policy is not implemented for ACKTR'

    return args