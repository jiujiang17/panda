"""来自 B 组的完整仿真、随机数和模型状态保存逻辑。"""
import torch
import numpy as np
import mujoco


def capture(model):
    """Capture training state at an update boundary, with no partial rollout."""
    snapshots = []
    for wrapped in model.env.envs:
        e = wrapped.unwrapped
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(e.model, spec))
        mujoco.mj_getState(e.model, e.data, state, spec)
        snapshots.append(dict(state=state, rng=e.np_random.bit_generator.state,
                              goal=e.goal, start=e.start, steps=e.steps,
                              last=e.prev_action, minimum=e.min_error,
                              rewards=wrapped.rewards.copy()))
    return snapshots, np.random.get_state(), torch.get_rng_state()


def restore(model):
    snapshots, numpy_rng, torch_rng = model.study_state
    model.env.reset()
    for wrapped, snap in zip(model.env.envs, snapshots, strict=True):
        e = wrapped.unwrapped
        mujoco.mj_setState(e.model, e.data, snap["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(e.model, e.data)
        # Preserve the saved solver warm start, which mj_forward can modify.
        mujoco.mj_setState(e.model, e.data, snap["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        e.np_random.bit_generator.state = snap["rng"]
        e.goal, e.start, e.steps = snap["goal"], snap["start"], snap["steps"]
        e.prev_action, e.min_error = snap["last"], snap["minimum"]
        if hasattr(e, "previous_position"):
            e.previous_position = e.ee.xpos.copy()
            e.previous_distance = e._info()["distance_to_goal"]
        wrapped.rewards = snap["rewards"].copy()
    model._last_obs = np.stack([w.unwrapped._obs() for w in model.env.envs])
    np.random.set_state(numpy_rng)
    torch.set_rng_state(torch_rng)


def save_model(model, path):
    model.study_state = capture(model)
    tmp = path.with_suffix(".partial.zip")
    model.save(tmp)
    tmp.replace(path)


