"""RL LAB 3 — Exercise: implement SAC with TorchRL, following the pipeline of the DDPG in torchrl_pipeline.ipynb.

"Soft Actor-Critic" (Haarnoja et al., 2018): an off-policy actor-critic like DDPG, with a STOCHASTIC actor trained to
maximize reward and entropy, two Q-networks (twin critics) and an automatically tuned temperature alpha.

In the notebook you built DDPG piece by piece with TorchRL. SAC has the same pipeline: environment -> actor and critic
(TensorDictModules) -> collector -> replay buffer -> loss module -> target updater -> training loop -> evaluation.
Your job is to write the pieces, adapting the DDPG of the notebook (§6 of the notebook lists what changes):
    1. `make_env`:           the TorchRL environment with its transforms                         (notebook §1)
    2. `make_actor`:         the stochastic actor: MLP -> loc, scale -> TanhNormal -> action      (notebook §4.2, §6)
    3. `make_qvalue`:        the critic Q(s, a)                                                  (notebook §4.3)
    4. `make_loss`:          SACLoss, its value estimator and the soft updater of the targets    (notebook §4.7, §6)
    5. `make_collector`:     the collector (no exploration module: the actor explores by itself)  (notebook §4.5)
    6. `make_replay_buffer`: the replay buffer                                                   (notebook §4.6)
The update step, the evaluation and the training loop that puts the pieces together are ready (`update`, `evaluate`,
`train`): they are the same as the DDPG of the notebook (§5), read them!
Before training, the script checks each of them.

Requirements (once):
    pip install "gymnasium[classic-control]" torchrl

Run it with:
    python sac_torchrl.py                  # train SAC on Pendulum-v1 (15k frames, a few minutes)
    python sac_torchrl.py --utd 2          # two gradient steps per collected frame
    python sac_torchrl.py --plot           # compare the runs saved in results/ (also the DDPG of the notebook)

and follow the training with TensorBoard, from another terminal:
    tensorboard --logdir runs
"""
import argparse
import glob
import logging
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from tensordict.nn import NormalParamExtractor, TensorDictModule
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.envs import Compose, DoubleToFloat, GymEnv, RewardSum, StepCounter, TransformedEnv, check_env_specs
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import MLP, ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import SACLoss, SoftUpdate, ValueEstimators

HERE = os.path.dirname(os.path.abspath(__file__))
logging.getLogger("torchrl").setLevel(logging.WARNING)          # hide TorchRL's info messages


# =============================================================================
# TODO 1: the environment                                         (notebook §1)
# =============================================================================
def make_env(env_id, device="cpu"):
    """GymEnv(env_id) with the transforms DoubleToFloat, StepCounter and RewardSum, as in the notebook."""
    base_env = GymEnv(env_id, device=device)
    return TransformedEnv(
        base_env,
        Compose(DoubleToFloat(), StepCounter(), RewardSum()),
    )


# =============================================================================
# TODO 2: the stochastic actor                                    (notebook §4.2, §6)
# =============================================================================
def make_actor(env, hidden=256):
    """The SAC actor: "observation" -> MLP -> "loc", "scale" -> TanhNormal -> "action" (+ "action_log_prob").

    - the MLP has 2 * act_dim outputs; NormalParamExtractor() splits them into loc and a positive scale;
    - a TensorDictModule reads "observation" and writes ["loc", "scale"];
    - a ProbabilisticActor reads ["loc", "scale"], builds a TanhNormal within the bounds of the action spec of ONE
      environment (env.action_spec_unbatched low/high) and samples the action; with
      return_log_prob=True it also writes the log-probability.
    Use ReLU activations in the MLP (activation_class=nn.ReLU), as for the DDPG of the notebook.
    """
    obs_dim = env.observation_spec["observation"].shape[-1]
    act_dim = env.action_spec.shape[-1]
    policy_module = TensorDictModule(
        nn.Sequential(
            MLP(
                in_features=obs_dim,
                out_features=2 * act_dim,
                num_cells=[hidden, hidden],
                activation_class=nn.ReLU,
            ),
            NormalParamExtractor(),
        ),
        in_keys=["observation"],
        out_keys=["loc", "scale"],
    )
    return ProbabilisticActor(
        module=policy_module,
        spec=env.action_spec_unbatched,
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": env.action_spec_unbatched.low,
            "high": env.action_spec_unbatched.high,
        },
        return_log_prob=True,
    )


# =============================================================================
# TODO 3: the critic                                              (notebook §4.3)
# =============================================================================
def make_qvalue(env, hidden=256):
    """Q(s, a): a ValueOperator that reads ["observation", "action"] and writes "state_action_value" (..., 1).

    One network is enough: SACLoss makes the copies for the twin critics (num_qvalue_nets).
    """
    obs_dim = env.observation_spec["observation"].shape[-1]
    act_dim = env.action_spec.shape[-1]
    qvalue_module = ValueOperator(
        module=MLP(
            in_features=obs_dim + act_dim,
            out_features=1,
            num_cells=[hidden, hidden],
            activation_class=nn.ReLU,
        ),
        in_keys=["observation", "action"],
        out_keys=["state_action_value"],
    )
    return qvalue_module


# =============================================================================
# TODO 4: the loss module and the target updater                  (notebook §4.7, §6)
# =============================================================================
def make_loss(actor, qvalue, gamma, tau):
    """Returns (loss_module, target_updater):
    - SACLoss with the actor, the Q-network, num_qvalue_nets=2 and loss_function="l2";
    - its value estimator: the 1-step TD target (ValueEstimators.TD0) with discount factor gamma;
    - a SoftUpdate of the target Q-networks with coefficient tau.
    """
    loss_module = SACLoss(
        actor_network=actor,
        qvalue_network=qvalue,
        num_qvalue_nets=2,
        loss_function="l2",
    )
    loss_module.make_value_estimator(ValueEstimators.TD0, gamma=gamma)
    target_updater = SoftUpdate(loss_module, eps=1.0 - tau)
    return loss_module, target_updater


# =============================================================================
# TODO 5: the collector                                           (notebook §4.5)
# =============================================================================
def make_collector(env, actor, frames_per_batch, total_frames, init_random_frames, device):
    """A Collector that runs the actor in env and yields batches of frames_per_batch transitions, until total_frames;
    the first init_random_frames with uniformly random actions. The policy runs on `device`, the environment on the
    CPU (env_device="cpu"). SAC needs no exploration module: the actor samples its actions.
    Pass auto_register_policy_transforms=False (it only silences a warning of this TorchRL version).
    """
    return Collector(
        env,
        policy=actor,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        init_random_frames=init_random_frames,
        device=device,
        env_device="cpu",
        auto_register_policy_transforms=False,
    )


# =============================================================================
# TODO 6: the replay buffer                                       (notebook §4.6)
# =============================================================================
def make_replay_buffer(size, batch_size, device):
    """A TensorDictReplayBuffer with a LazyTensorStorage of `size` transitions on `device`, sampling batch_size."""
    storage = LazyTensorStorage(max_size=size, device=device)
    return TensorDictReplayBuffer(storage=storage, batch_size=batch_size)


# =============================================================================
# From here on everything is ready: you don't need to modify anything
# =============================================================================

# ----------------------------------------------------------------------------- update, evaluation, training loop
def update(loss_module, target_updater, optimizer, batch):
    """One update on a mini-batch: loss terms -> ONE backward on their sum -> optimizer step -> soft update of the
    targets (notebook §4.7, §5). Returns the TensorDict of the loss terms, detached."""
    loss_td = loss_module(batch)
    loss = sum_losses(loss_td)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    target_updater.step()
    return loss_td.detach()


@torch.no_grad()
def evaluate(actor, env, n_episodes, max_steps=1000):
    """Mean return of the actor over n_episodes, with the DETERMINISTIC action (no sampling), always from the same
    initial states (notebook §4.4, §5)."""
    env.set_seed(10_000)
    returns = []
    with set_exploration_type(ExplorationType.DETERMINISTIC):
        for _ in range(n_episodes):
            rollout = env.rollout(max_steps, actor, break_when_any_done=True)
            returns.append(rollout["next", "episode_reward"][-1].item())
    return float(np.mean(returns))


def train(args, device, writer):
    """The training loop of SAC: the same recipe as the DDPG of the notebook (§5), without the exploration module.
    Uses the pieces of TODO 1-6. Returns (actor, eval_frames, eval_returns)."""
    # build
    env = make_env(args.env)
    actor = make_actor(env, args.hidden).to(device)
    qvalue = make_qvalue(env, args.hidden).to(device)
    loss_module, target_updater = make_loss(actor, qvalue, args.gamma, args.tau)
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=args.lr)
    collector = make_collector(env, actor, args.frames_per_batch, args.frames, args.init_random_frames, device)
    buffer = make_replay_buffer(args.buffer_size, args.batch_size, device)
    eval_env = make_env(args.env, device)

    # loop
    eval_frames, eval_returns = [], []
    frames, next_eval, start = 0, args.eval_every, time.time()
    for data in collector:
        frames += data.numel()
        buffer.extend(data.reshape(-1))                     # off-policy: everything goes into the replay buffer
        log_training_episodes(writer, data, frames)
        if frames >= args.init_random_frames:
            for _ in range(int(args.utd * data.numel())):    # "update-to-data ratio": gradient steps per new frame
                loss_td = update(loss_module, target_updater, optimizer, buffer.sample())
            log_losses(writer, loss_td, frames)
        if frames >= next_eval:
            next_eval += args.eval_every
            ret = evaluate(actor, eval_env, args.eval_episodes)
            eval_frames.append(frames)
            eval_returns.append(ret)
            writer.add_scalar("eval/return", ret, frames)
            print(f"frames {frames:6d}  eval return {ret:8.1f}  ({time.time() - start:.0f}s)")
    collector.shutdown()
    return actor, eval_frames, eval_returns


# ----------------------------------------------------------------------------- helpers
def sum_losses(loss_td):
    """The total loss: the sum of the "loss_*" entries of the TensorDict returned by a loss module."""
    return sum(value for key, value in loss_td.items() if key.startswith("loss_"))


def log_training_episodes(writer, data, frames):
    """Log the mean return of the training episodes that ended in this batch of data."""
    done = data["next", "done"].squeeze(-1)
    returns = data["next", "episode_reward"][done]
    if returns.numel():
        writer.add_scalar("train/episode_return", returns.mean().item(), frames)


def log_losses(writer, loss_td, frames):
    for key in ["loss_qvalue", "loss_actor", "loss_alpha", "alpha", "entropy"]:
        if key in loss_td.keys():
            writer.add_scalar(f"train/{key}", loss_td[key].item(), frames)


# ----------------------------------------------------------------------------- checks of the TODOs
ENV_ID = "Pendulum-v1"


def check_make_env():
    env = make_env(ENV_ID)
    if not isinstance(env, TransformedEnv):
        raise ValueError(f"make_env must return a TransformedEnv, got {type(env).__name__}")
    transforms = [type(t).__name__ for t in env.transform]
    for name in ["DoubleToFloat", "StepCounter", "RewardSum"]:
        if name not in transforms:
            raise ValueError(f"make_env: the transforms must include {name}(), got {transforms}")
    check_env_specs(env)
    env.close()
    print("TODO 1 make_env: OK")


def check_make_actor():
    env = make_env(ENV_ID)
    actor = make_actor(env, hidden=16)
    if not isinstance(actor, ProbabilisticActor):
        raise ValueError(f"make_actor must return a ProbabilisticActor, got {type(actor).__name__}")
    obs = env.reset()
    td = actor(obs.clone())
    for key in ["loc", "scale", "action", "action_log_prob"]:
        if key not in td.keys():
            raise ValueError(f"make_actor: the actor must write {key!r} (keys of the modules, return_log_prob=True)")
    with set_exploration_type(ExplorationType.RANDOM):
        actions = torch.stack([actor(obs.clone())["action"] for _ in range(200)])
    if actions.min() < -2 or actions.max() > 2:
        raise ValueError("make_actor: the actions must stay in the bounds of the action spec (TanhNormal low/high)")
    if actions.std() < 1e-3:
        raise ValueError("make_actor: in RANDOM mode the actions must be sampled (a stochastic policy)")
    with set_exploration_type(ExplorationType.DETERMINISTIC):
        if not torch.equal(actor(obs.clone())["action"], actor(obs.clone())["action"]):
            raise ValueError("make_actor: in DETERMINISTIC mode the same state must give the same action")
    env.close()
    print("TODO 2 make_actor: OK")


def check_make_qvalue():
    env = make_env(ENV_ID)
    qvalue = make_qvalue(env, hidden=16)
    td = qvalue(env.rollout(4))
    if "state_action_value" not in td.keys() or td["state_action_value"].shape != (4, 1):
        raise ValueError("make_qvalue: the critic must write 'state_action_value' with shape (..., 1)")
    if list(qvalue.in_keys) != ["observation", "action"]:
        raise ValueError(f"make_qvalue: in_keys must be ['observation', 'action'], got {list(qvalue.in_keys)}")
    env.close()
    print("TODO 3 make_qvalue: OK")


def check_make_loss():
    env = make_env(ENV_ID)
    loss_module, target_updater = make_loss(make_actor(env, 16), make_qvalue(env, 16), gamma=0.9, tau=0.01)
    if not isinstance(loss_module, SACLoss) or not isinstance(target_updater, SoftUpdate):
        raise ValueError("make_loss must return (SACLoss, SoftUpdate)")
    if loss_module.num_qvalue_nets != 2:
        raise ValueError("make_loss: SAC uses two Q-networks (num_qvalue_nets=2)")
    estimator = loss_module.value_estimator
    if type(estimator).__name__ != "TD0Estimator" or abs(estimator.gamma.item() - 0.9) > 1e-6:
        raise ValueError("make_loss: call loss_module.make_value_estimator(ValueEstimators.TD0, gamma=gamma)")
    with torch.no_grad():
        batch = env.rollout(8, make_actor(env, 16))
    loss_td = loss_module(batch)
    for key in ["loss_actor", "loss_qvalue", "loss_alpha"]:
        if key not in loss_td.keys():
            raise ValueError(f"make_loss: the loss module does not return {key!r}")
    env.close()
    print("TODO 4 make_loss: OK")


def check_make_collector():
    env = make_env(ENV_ID)
    actor = make_actor(env, 16)
    collector = make_collector(env, actor, frames_per_batch=50, total_frames=100, init_random_frames=50, device="cpu")
    if not isinstance(collector, Collector):
        raise ValueError(f"make_collector must return a Collector, got {type(collector).__name__}")
    batches = [data for data in collector]
    collector.shutdown()
    if len(batches) != 2 or batches[0].numel() != 50:
        raise ValueError(f"make_collector: with frames_per_batch=50 and total_frames=100 there must be 2 batches of "
                         f"50 frames, got {len(batches)} batches of {batches[0].numel() if batches else 0}")
    if ("next", "episode_reward") not in batches[0].keys(include_nested=True):
        raise ValueError("make_collector: the collected data have no ('next', 'episode_reward'): use the env you got")
    print("TODO 5 make_collector: OK")


def check_make_replay_buffer():
    buffer = make_replay_buffer(size=10, batch_size=4, device="cpu")
    if not isinstance(buffer, TensorDictReplayBuffer):
        raise ValueError(f"make_replay_buffer must return a TensorDictReplayBuffer, got {type(buffer).__name__}")
    env = make_env(ENV_ID)
    buffer.extend(env.rollout(15))
    env.close()
    if len(buffer) != 10:
        raise ValueError(f"make_replay_buffer: the capacity must be `size` (10): after 15 transitions len = {len(buffer)}")
    if buffer.sample().batch_size != torch.Size([4]):
        raise ValueError("make_replay_buffer: sample() must return batch_size transitions")
    print("TODO 6 make_replay_buffer: OK")


# ----------------------------------------------------------------------------- comparison plot
def plot_results(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files:
        print(f"No results in {folder}")
        return
    plt.figure(figsize=(8, 4))
    for f in files:
        r = np.load(f)
        plt.plot(r["frames"], r["returns"], "o-", ms=3, label=os.path.basename(f)[:-4])
    plt.xlabel("environment frames")
    plt.ylabel("evaluation return")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title("Pendulum: SAC (this script) vs DDPG (the notebook)")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default=ENV_ID)
    parser.add_argument("--frames", type=int, default=15_000, help="environment frames")
    parser.add_argument("--frames_per_batch", type=int, default=200)
    parser.add_argument("--init_random_frames", type=int, default=1_000)
    parser.add_argument("--utd", type=float, default=1.0, help="gradient steps per collected frame")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--buffer_size", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_every", type=int, default=1_000)
    parser.add_argument("--eval_episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: cuda if available, else cpu)")
    parser.add_argument("--plot", action="store_true", help="only plot the runs saved in results/")
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()

    results_dir = os.path.join(HERE, "results")
    if args.plot:
        plot_results(results_dir)
        return
    """
    check_make_env()
    check_make_actor()
    check_make_qvalue()
    check_make_loss()
    check_make_collector()
    check_make_replay_buffer()
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    run_name = time.strftime(f"sac_{args.env}_s{args.seed}_%Y%m%d-%H%M%S")
    writer = SummaryWriter(os.path.join(HERE, "runs", run_name))
    print(f"TensorBoard logs in runs/{run_name}  ->  run:  tensorboard --logdir runs\n")
    actor, eval_frames, eval_returns = train(args, device, writer)
    writer.close()

    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"sac_{args.env}_s{args.seed}.npz")
    np.savez(path, frames=eval_frames, returns=eval_returns)
    torch.save(actor.state_dict(), os.path.join(HERE, f"sac_{args.env}_s{args.seed}.pth"))
    print(f"\nFinal evaluation return: {eval_returns[-1]:.1f}. Results saved to {path}")
    if not args.no_plot:
        plot_results(results_dir)


if __name__ == "__main__":
    main()
