"""Ground-truth pedestrian forecasts for headroom measurement (simulation only).

When pedestrians ignore the robot (``robot.visible`` is False, e.g. the non-yielding scenario) their
future motion does not depend on what the robot does, so it can be computed exactly by stepping a copy
of the crowd. The only robot dependence left is goal resampling, which rejects new goals near the robot's
*current* position. Because goal changes draw from the global NumPy stream, exact forecasts also need a
single simulator lane (``--num-envs 1``); with several lanes the draws interleave between environments.

A planner given these forecasts is an upper reference for forecast quality, not for planning: its
success is a lower bound on what any controller could achieve with perfect perception and prediction.
"""

import copy

import numpy as np
from numpy.linalg import norm

if __package__:
    from .predictive import PredictiveShield
else:
    from predictive import PredictiveShield


def clone_rvo(sim):
    """Copy an RVO2 simulator agent by agent.

    ORCA.predict reuses its simulator and only refreshes positions and velocities, so each agent keeps
    the radius and maximum speed from when the simulator was built. A fresh simulator would use current
    values and diverge from the real dynamics, so those stored parameters are copied explicitly.
    """
    import rvo2
    if sim.getNumObstacleVertices():
        raise ValueError('Cloning RVO2 obstacles is not supported')
    first = 0
    clone = rvo2.PyRVOSimulator(sim.getTimeStep(), sim.getAgentNeighborDist(first),
                                sim.getAgentMaxNeighbors(first), sim.getAgentTimeHorizon(first),
                                sim.getAgentTimeHorizonObst(first), sim.getAgentRadius(first),
                                sim.getAgentMaxSpeed(first))
    for i in range(sim.getNumAgents()):
        clone.addAgent(sim.getAgentPosition(i), sim.getAgentNeighborDist(i), sim.getAgentMaxNeighbors(i),
                       sim.getAgentTimeHorizon(i), sim.getAgentTimeHorizonObst(i), sim.getAgentRadius(i),
                       sim.getAgentMaxSpeed(i), sim.getAgentVelocity(i))
        clone.setAgentPrefVelocity(i, sim.getAgentPrefVelocity(i))
    return clone


def copy_crowd(humans):
    """Deep-copy pedestrians, including faithful copies of their persistent RVO2 simulators."""
    memo = {}
    for human in humans:
        sim = getattr(human.policy, 'sim', None)
        if sim is not None:
            memo[id(sim)] = clone_rvo(sim)
    return copy.deepcopy(humans, memo)


def true_human_futures(env, ticks):
    """World positions [human, tick, xy] for ticks 0..ticks, replaying the simulator's own human update."""
    if env.robot.visible:
        raise ValueError('Ground-truth forecasts require pedestrians that ignore the robot')
    state = np.random.get_state()
    crowd = copy.copy(env)
    crowd.humans = copy_crowd(env.humans)
    out = np.empty((len(crowd.humans), ticks + 1, 2))
    out[:, 0] = [(h.px, h.py) for h in crowd.humans]
    try:
        for tick in range(1, ticks + 1):
            # Same order as CrowdSimVarNum.step_waffle_unicycle: act, move, advance time, change goals.
            actions = crowd.get_human_actions()
            for human, action in zip(crowd.humans, actions):
                human.step(action)
            crowd.global_time += env.time_step
            if crowd.random_goal_changing and crowd.global_time % 5 == 0:
                crowd.update_human_goals_randomly()
            if crowd.end_goal_changing:
                for human in crowd.humans:
                    if human.v_pref != 0 and norm((human.gx - human.px, human.gy - human.py)) < human.radius:
                        crowd.update_human_goal(human)
            out[:, tick] = [(h.px, h.py) for h in crowd.humans]
    finally:
        np.random.set_state(state)
    return out


class OraclePlanner(PredictiveShield):
    """Goal-led predictive planner that sees every pedestrian's true future path and radius."""

    def __init__(self, radius, prediction_dt, **options):
        options.setdefault('uncertainty', 0.)
        super().__init__(radius, prediction_dt, planner_only=True, **options)
        self.paths = self.radii = None

    def prepare(self, env):
        ticks = int(np.ceil(self.horizon / env.time_step)) + 1
        self.dt = env.time_step
        self.paths = true_human_futures(env, ticks) - [env.robot.px, env.robot.py]
        self.radii = np.array([h.radius for h in env.humans], dtype=float)

    def forecast(self, spatial_edges, times):
        if self.paths is None:
            raise RuntimeError('OraclePlanner.prepare(env) must run before select')
        return self._interpolate(times), self.radii

    def _interpolate(self, times):
        if self.paths is None:
            raise RuntimeError('OraclePlanner.prepare(env) must run before select')
        # Pedestrians move linearly within a tick, so interpolation between ticks is exact.
        samples = np.asarray(times) / self.dt
        start = np.minimum(samples.astype(int), self.paths.shape[1] - 2)
        frac = (samples - start)[None, :, None]
        return self.paths[:, start] + frac * (self.paths[:, start + 1] - self.paths[:, start])


class IntentPlanner(OraclePlanner):
    """Diagnostic forecast that knows each pedestrian's current goal and preferred speed only.

    Pedestrians are assumed to walk straight to their current goal at their preferred speed and stop
    there: no avoidance between pedestrians and no goal changes. Comparing it with OraclePlanner splits
    forecast error into intent (where people are heading) and interaction (how they avoid each other).
    """

    def prepare(self, env):
        ticks = int(np.ceil(self.horizon / env.time_step)) + 1
        self.dt = env.time_step
        position = np.array([(h.px, h.py) for h in env.humans], dtype=float)
        goal = np.array([(h.gx, h.gy) for h in env.humans], dtype=float)
        speed = np.array([h.v_pref for h in env.humans], dtype=float)
        offset = goal - position
        distance = np.linalg.norm(offset, axis=1)
        direction = offset / np.maximum(distance, 1e-9)[:, None]
        travelled = np.minimum(speed[:, None] * env.time_step * np.arange(ticks + 1), distance[:, None])
        self.paths = position[:, None] + travelled[..., None] * direction[:, None] - [env.robot.px, env.robot.py]
        self.radii = np.array([h.radius for h in env.humans], dtype=float)
