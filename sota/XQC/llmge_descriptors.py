"""MAP-Elites behaviour descriptors for a trained XQC agent (LLM-GE).

Matches sota/MujocoRL/eval.py so XQC, PPO and TD3 genes land in the same archive:
  mean_distance      x-position at episode end minus at reset
  mean_control_cost  sum over steps of -info["reward_ctrl"], divided by episode length
Per-episode sums of the two reward terms (column names as in Alex's eval.py on
Mujoco-ME-Base, so the multi-objective archive and his baselines read the same thing):
  mean_return_forward  sum of the forward-speed reward (v4 "reward_run", v5 "reward_forward")
  mean_return_ctrl     sum of info["reward_ctrl"] (<= 0; effort = -mean_return_ctrl)
Foot contact (Alex's eval.py: get_foot_geom_ids / _feet_in_contact): the share of
steps in which each foot geom touches anything. Feet are the geoms with "foot" in
their name, in geom-id order; on HalfCheetah foot_contact_0 = bfoot (back),
foot_contact_1 = ffoot (front). With action_repeat > 1 contact is read once per
policy step, after the repeated actions.
Each seed's actor is rolled out deterministically (temperature 0) for
`num_episodes` episodes, all seeds stepped together through one batched call.
Aux components: when LLMGE_AUX_LIBRARY names a component library (multi_aux.py),
every component is also evaluated on these unshaped rollouts and reported as
aux_<name> (mean value per step) and aux_component_per_seed; the rollouts and the
returns themselves are unchanged.
Behaviour measures (Walker2d only, behavior_axes.py): every episode of every seed
is also recorded step by step as an ``ep`` dict with the keys and semantics of
capture_xqc_rollout.py's states (obs = the observation returned by the step,
the action taken, x position / velocity, torso height and pitch from the rootz /
rooty qpos slots, foot contact in the same foot order), and the four archive
axes of scripts/multiaux/axes_selected.json plus the 12 held-out panel measures
(panel_<name>) are computed on it. Each is reported as its mean over all seeds
and episodes, like foot_contact_<i>, skipping episodes where it is not finite
(counted in behavior_measure_failures); a measure finite on no episode is null
here and nan in the results CSV, and the gene then stays out of any archive
that uses it as an axis. A failure never fails the gene.
"""
import collections
import os


import numpy as np

from xqc.envs.envs import make_env


def _x_position(env, info=None):
    if isinstance(info, dict) and info.get("x_position") is not None:
        return float(info["x_position"])
    return float(env.unwrapped.data.qpos[0])


def get_foot_geom_ids(env):
    """Ids and names of the geoms with "foot" in their name, in geom-id order."""
    import mujoco
    model = env.unwrapped.model
    ids, names = [], []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name and "foot" in name.lower():
            ids.append(geom_id)
            names.append(name)
    return ids, names


def feet_in_contact(env, foot_geom_ids):
    """Bool per foot: is that foot geom touching anything this step?"""
    data = env.unwrapped.data
    touching = [False] * len(foot_geom_ids)
    for c in range(data.ncon):
        g1, g2 = data.contact[c].geom1, data.contact[c].geom2
        for i, geom_id in enumerate(foot_geom_ids):
            if g1 == geom_id or g2 == geom_id:
                touching[i] = True
    return touching


def _forward_reward(info):
    for key in ("reward_forward", "reward_run"):
        if info.get(key) is not None:
            return float(info[key])
    return 0.0


def _aux_components():
    """Components of the run's aux library (LLMGE_AUX_LIBRARY), or [] without one."""
    path = os.environ.get("LLMGE_AUX_LIBRARY", "").strip()
    if not path:
        return []
    from xqc.envs.multi_aux import load_library
    # Probing only: action-reading components are fine here.
    return load_library(path, state_only=False)[1]


def rollout_descriptors(agent, env_name, num_seeds, num_episodes=10, seed=0, action_repeat=1):
    # Plain reward, never the VLM aux bonus: this rollout is the gene's fitness.
    envs = [make_env(env_name, seed=seed, action_repeat=action_repeat, aux_reward=False)
            for _ in range(num_seeds)]
    returns = np.zeros((num_seeds, num_episodes))
    distances = np.zeros((num_seeds, num_episodes))
    ctrl_costs = np.zeros((num_seeds, num_episodes))
    ret_forward = np.zeros((num_seeds, num_episodes))
    ret_ctrl = np.zeros((num_seeds, num_episodes))
    foot_ids, foot_names = get_foot_geom_ids(envs[0])
    contact = np.zeros((num_seeds, num_episodes, len(foot_ids)))
    components = _aux_components()
    comp_sum = np.zeros((num_seeds, len(components)))
    comp_n = np.zeros((num_seeds, len(components)))
    import behavior_axes
    record = behavior_axes.supported(env_name)
    measured = []   # one {measure: value} per (seed, episode)
    if record:
        from capture_xqc_rollout import torso_qpos_indices
        z_idx, pitch_idx = torso_qpos_indices(envs[0], env_name)
        # Seconds per policy step, as the captures record it (they use action_repeat 1).
        dt = float(envs[0].unwrapped.dt) * action_repeat

    for ep in range(num_episodes):
        obs, start_x = [], []
        for s, env in enumerate(envs):
            o, info = env.reset(seed=seed + 1000 * s + ep)
            obs.append(o)
            start_x.append(_x_position(env, info))
        obs = np.stack(obs).astype(np.float32)
        end_x = list(start_x)
        rows = [collections.defaultdict(list) for _ in range(num_seeds)]
        done = np.zeros(num_seeds, dtype=bool)
        steps = np.zeros(num_seeds)
        ep_ctrl = np.zeros(num_seeds)
        while not done.all():
            actions = np.asarray(agent.sample_actions(obs, temperature=0.0))
            for s, env in enumerate(envs):
                if done[s]:
                    continue
                o, r, term, trunc, info = env.step(actions[s])
                obs[s] = o
                returns[s, ep] += r
                steps[s] += 1
                end_x[s] = _x_position(env, info)
                if info.get("reward_ctrl") is not None:
                    ep_ctrl[s] += float(-info["reward_ctrl"])
                    ret_ctrl[s, ep] += float(info["reward_ctrl"])
                ret_forward[s, ep] += _forward_reward(info)
                touching = feet_in_contact(env, foot_ids)
                contact[s, ep] += touching
                if record:
                    # Same fields, sources and fallbacks as capture_xqc_rollout.rollout_single_seed.
                    row, qpos = rows[s], env.unwrapped.data.qpos
                    x_vel = info.get("x_velocity")
                    prev_x = row["x_position"][-1] if row["x_position"] else start_x[s]
                    survive = info.get("reward_survive", info.get("reward_healthy"))
                    row["obs"].append(np.asarray(o, dtype=np.float32))
                    row["action"].append(np.asarray(actions[s], dtype=np.float32))
                    row["step"].append(int(steps[s]))
                    row["x_position"].append(end_x[s])
                    row["x_velocity"].append(float(x_vel) if x_vel is not None else (end_x[s] - prev_x) / dt)
                    row["reward"].append(float(r))
                    row["reward_forward"].append(_forward_reward(info))
                    row["reward_ctrl"].append(float(info.get("reward_ctrl", 0.0)))
                    row["reward_survive"].append(float(survive) if survive is not None else 0.0)
                    row["torso_z"].append(float(qpos[z_idx]))
                    row["pitch"].append(float(qpos[pitch_idx]))
                    row["terminated"].append(int(bool(term)))
                    row["foot_contact"].append(touching)
                if components:
                    from xqc.envs.multi_aux import component_values_over
                    vals = component_values_over(components, o, actions[s], info)
                    ok = np.isfinite(vals)
                    comp_sum[s] += np.where(ok, vals, 0.0)
                    comp_n[s] += ok
                done[s] = term or trunc
        distances[:, ep] = np.array(end_x) - np.array(start_x)
        ctrl_costs[:, ep] = ep_ctrl / np.maximum(steps, 1)
        contact[:, ep] /= np.maximum(steps, 1)[:, None]
        if record:
            measured += [behavior_axes.measure_rows(row, dt) for row in rows]

    for env in envs:
        env.close()
    aux = {}
    if components:
        per_seed = comp_sum / np.maximum(comp_n, 1)
        aux["aux_component_names"] = [c.name for c in components]
        aux["aux_component_per_seed"] = {c.name: per_seed[:, k].tolist() for k, c in enumerate(components)}
        aux.update({f"aux_{c.name}": float(per_seed[:, k].mean()) for k, c in enumerate(components)})
    behavior = {}
    if record:
        means, failures = behavior_axes.aggregate(measured)
        if failures:
            print(f"[descriptors] behaviour measures not finite on some of {len(measured)} episodes "
                  f"(skipped in the mean; nan = no finite episode): {failures}", flush=True)
        behavior["behavior_measure_names"] = list(means)
        behavior["behavior_measure_failures"] = failures
        behavior.update({name: behavior_axes.json_number(value) for name, value in means.items()})
    return {
        **aux,
        **behavior,
        "returns": returns.tolist(),
        "distances": distances.tolist(),
        "control_costs": ctrl_costs.tolist(),
        "mean_return_per_seed": returns.mean(axis=1).tolist(),
        "mean_distance": float(distances.mean()),
        "mean_control_cost": float(ctrl_costs.mean()),
        "returns_forward": ret_forward.tolist(),
        "returns_ctrl": ret_ctrl.tolist(),
        "mean_return_forward": float(ret_forward.mean()),
        "mean_return_ctrl": float(ret_ctrl.mean()),
        "foot_geom_names": foot_names,
        "foot_contact": contact.tolist(),
        **{f"foot_contact_{i}": float(contact[:, :, i].mean()) for i in range(len(foot_ids))},
    }


def record_videos(agent, env_name, num_seeds, out_dir, steps=300, seed=0, action_repeat=1, fps=20, scale=2):
    """Roll out each seed's actor deterministically for `steps` steps and save
    out_dir/seed<s>.gif (frames downsampled by `scale`) plus returns.json with
    each seed's return over the recorded steps."""
    import os
    import json
    import imageio

    os.makedirs(out_dir, exist_ok=True)
    # Plain reward, never the VLM aux bonus: this rollout is the gene's fitness.
    envs = [make_env(env_name, seed=seed, action_repeat=action_repeat, aux_reward=False)
            for _ in range(num_seeds)]
    obs = np.stack([env.reset(seed=seed + 1000 * s)[0] for s, env in enumerate(envs)]).astype(np.float32)
    frames = [[] for _ in range(num_seeds)]
    returns = np.zeros(num_seeds)
    done = np.zeros(num_seeds, dtype=bool)
    for _ in range(steps):
        actions = np.asarray(agent.sample_actions(obs, temperature=0.0))
        for s, env in enumerate(envs):
            if done[s]:
                continue
            frames[s].append(env.render()[::scale, ::scale])
            o, r, term, trunc, _ = env.step(actions[s])
            obs[s] = o
            returns[s] += r
            done[s] = term or trunc
    for s, env in enumerate(envs):
        imageio.mimsave(os.path.join(out_dir, f"seed{s}.gif"), frames[s], duration=1000 / fps, loop=0)
        env.close()
    with open(os.path.join(out_dir, "returns.json"), "w") as f:
        json.dump({"steps": steps, "return_per_seed": returns.tolist()}, f, indent=2)
    return returns
