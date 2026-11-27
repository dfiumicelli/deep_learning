"""RL LAB 2 — Exercise: DDPG, an actor-critic that learns to swing up and balance a pendulum.

"Continuous control with deep reinforcement learning" (Lillicrap et al., 2016): DQN cannot take the max over
infinitely many actions, so DDPG adds an ACTOR network mu(s) that outputs the action directly, and trains it to
maximize the CRITIC Q(s, a). Replay buffer and target networks work as in the DQN of Lab 1.

Everything is ready: the environment, the layers of the networks (created in the __init__ methods), the TorchRL replay
buffer, the target networks and their soft update, the training loop, the evaluation and the TensorBoard logging (see
ddpg_tools.ipynb for an explanation of each component). Your job is to complete the TODOs:
    1. `make_transition`: pack one transition into a TensorDict, with TorchRL's ("next", ...) convention
    2. `Actor.forward`:   observation -> action inside the bounds of the action space (tanh + rescaling)
    3. `Critic.forward`:  (observation, action) -> Q-value
    4. `select_action`:   the actor's action plus Gaussian exploration noise, clipped to the bounds
    5. `critic_loss`:     the TD target with the target actor and the target critic, and the MSE loss
    6. `actor_loss`:      maximize Q(s, mu(s)), i.e. minimize its opposite
Before training, the script checks each of them.

Requirements (once):
    pip install "gymnasium[classic-control]" moviepy torchrl

Run it with:
    python ddpg_pendulum.py                     # train on Pendulum-v1 (CPU is fine, a few minutes)
    python ddpg_pendulum.py --noise_std 0.0     # no exploration noise: what happens?
    python ddpg_pendulum.py --tau 1             # no target networks (the "target" is the network itself)
    python ddpg_pendulum.py --watch             # at the end, watch the trained agent in a window
    python ddpg_pendulum.py --video             # at the end, save a video of the trained agent in videos/

and follow the training with TensorBoard, from another terminal:
    tensorboard --logdir runs
"""
import argparse
import copy
import logging
import os
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchrl.data import LazyTensorStorage, ReplayBuffer

HERE = os.path.dirname(os.path.abspath(__file__))
logging.getLogger("torchrl").setLevel(logging.WARNING)          # hide TorchRL's info messages


# =============================================================================
# TODO 1: one transition as a TensorDict
# =============================================================================
def make_transition(obs, action, reward, next_obs, terminated):
    """Pack one transition into a TensorDict (batch_size=[]), with the key convention of TorchRL:

        "observation"               float32 (obs_dim,)   what the agent saw
        "action"                    float32 (act_dim,)   what it did
        ("next", "observation")     float32 (obs_dim,)   what happened after the action...
        ("next", "reward")          float32 (1,)
        ("next", "terminated")      bool    (1,)

    obs, next_obs and action are numpy arrays, reward a float, terminated a bool (see ddpg_tools.ipynb §7).
    """
    return TensorDict(
        {
            "observation": torch.as_tensor(obs, dtype=torch.float32),
            "action": torch.as_tensor(action, dtype=torch.float32),
            "next": {
                "observation": torch.as_tensor(next_obs, dtype=torch.float32),
                "reward": torch.tensor([reward], dtype=torch.float32),
                "terminated": torch.tensor([terminated], dtype=torch.bool),
            },
        },
        batch_size=[],
    )


# =============================================================================
# TODO 2: the actor
# =============================================================================
class Actor(nn.Module):
    """The deterministic policy mu(s): (B, obs_dim) -> (B, act_dim), every action inside [action_low, action_high].

    The MLP outputs unbounded numbers; tanh squashes them into [-1, 1], then a rescaling maps [-1, 1] onto
    [low, high]:  action = tanh(x) * action_scale + action_bias,  with scale = (high - low) / 2, bias = (high + low) / 2.
    """

    def __init__(self, obs_dim, act_dim, action_low, action_high, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, act_dim))
        low = torch.as_tensor(action_low, dtype=torch.float32)
        high = torch.as_tensor(action_high, dtype=torch.float32)
        # buffers: tensors that belong to the module (they follow .to(device) and the state_dict) but are not trained
        self.register_buffer("action_scale", (high - low) / 2)          # (act_dim,)
        self.register_buffer("action_bias", (high + low) / 2)           # (act_dim,)

    def forward(self, obs):
        return torch.tanh(self.net(obs)) * self.action_scale + self.action_bias


# =============================================================================
# TODO 3: the critic
# =============================================================================
class Critic(nn.Module):
    """The action-value function Q(s, a): (B, obs_dim), (B, act_dim) -> (B, 1).

    Unlike the Q-network of DQN (one output per action), the action is an INPUT: the MLP reads the observation and
    the action concatenated.
    """

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class TwinCritic(nn.Module):
    """Two independent critics used by the twin-delayed (TD3) algorithm."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.q1 = Critic(obs_dim, act_dim, hidden)
        self.q2 = Critic(obs_dim, act_dim, hidden)

    def forward(self, obs, action):
        # TD3 optimizes the actor against Q1; the minimum of Q1/Q2 is used for target values in critic_loss.
        return self.q1(obs, action)

    def both(self, obs, action):
        return self.q1(obs, action), self.q2(obs, action)


# =============================================================================
# TODO 4: exploration
# =============================================================================
def select_action(actor, obs, noise_std, action_space, device="cpu"):
    """The action of the actor for ONE observation, plus Gaussian noise, clipped to the bounds of the action space.

    obs is a numpy array (obs_dim,); the noise has standard deviation noise_std * actor.action_scale (so noise_std is
    a fraction of the half-range of the actions: 0.1 on Pendulum, with torques in [-2, 2], means 0.2 N*m).
    Returns a numpy float32 array (act_dim,).
    """
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        action = actor(obs_tensor)[0].cpu().numpy()

    std = noise_std * actor.action_scale.cpu().numpy()
    action = action + np.random.normal(0, std, size=action.shape)
    return np.clip(action, action_space.low, action_space.high).astype(np.float32)


# =============================================================================
# TODO 5: the critic loss
# =============================================================================
def critic_loss(critic, target_actor, target_critic, batch, gamma, target_noise=0.0, noise_clip=0.0):
    """The loss of the critic on a mini-batch (a TensorDict sampled from the replay buffer).

    prediction: Q(s, a)                                                      from critic
    target:     r + gamma * (1 - terminated) * Q_target(s', mu_target(s'))   from the TARGET networks, WITHOUT gradients
    loss:       MSE between prediction and target

    Everything has shape (B, 1): rewards and terminated are stored with shape (1,) exactly for this reason.
    """
    obs = batch["observation"]
    action = batch["action"]
    next_obs = batch["next", "observation"]
    reward = batch["next", "reward"]
    terminated = batch["next", "terminated"].float()

    prediction = critic(obs, action)
    with torch.no_grad():
        next_action = target_actor(next_obs)
        if target_noise > 0:
            scale = target_actor.action_scale
            noise = torch.randn_like(next_action) * (target_noise * scale)
            noise = torch.maximum(torch.minimum(noise, noise_clip * scale), -noise_clip * scale)
            next_action = next_action + noise
            next_action = torch.maximum(torch.minimum(next_action, target_actor.action_bias + scale),
                                        target_actor.action_bias - scale)
        if isinstance(target_critic, TwinCritic):
            target_q = torch.minimum(*target_critic.both(next_obs, next_action))
        else:
            target_q = target_critic(next_obs, next_action)
        target = reward + gamma * (1 - terminated) * target_q

    if isinstance(critic, TwinCritic):
        q1, q2 = critic.both(obs, action)
        return F.mse_loss(q1, target) + F.mse_loss(q2, target)
    return F.mse_loss(prediction, target)


# =============================================================================
# TODO 6: the actor loss
# =============================================================================
def actor_loss(actor, critic, batch):
    """The loss of the actor: the actor must choose actions with a HIGH Q-value, so we MINIMIZE -Q(s, mu(s)).

    The gradient flows from Q back through the critic into the actor (deterministic policy gradient); only the actor's
    optimizer will use it.
    """
    obs = batch["observation"]
    return -critic(obs, actor(obs)).mean()


# =============================================================================
# From here on everything is ready: you don't need to modify anything
# =============================================================================

def soft_update(target_net, online_net, tau):
    """theta_target <- (1 - tau) * theta_target + tau * theta_online (TODO 4 of Lab 1)."""
    with torch.no_grad():
        for target_param, online_param in zip(target_net.parameters(), online_net.parameters()):
            target_param.lerp_(online_param, tau)


# ----------------------------------------------------------------------------- checks of the TODOs
def check_make_transition():
    obs, next_obs = np.array([0.1, 0.2, 0.3], dtype=np.float32), np.array([0.4, 0.5, 0.6], dtype=np.float32)
    td = make_transition(obs, np.array([1.5], dtype=np.float32), -2.5, next_obs, False)
    if not isinstance(td, TensorDict):
        raise ValueError(f"make_transition must return a TensorDict, got {type(td).__name__}")
    if td.batch_size != torch.Size([]):
        raise ValueError(f"make_transition: a single transition has batch_size=[], got {list(td.batch_size)}")
    expected = {"observation": ((3,), torch.float32, obs), "action": ((1,), torch.float32, [1.5]),
                ("next", "observation"): ((3,), torch.float32, next_obs), ("next", "reward"): ((1,), torch.float32, [-2.5]),
                ("next", "terminated"): ((1,), torch.bool, [False])}
    keys = td.keys(include_nested=True, leaves_only=True)
    for key, (shape, dtype, value) in expected.items():
        if key not in keys:
            raise ValueError(f"make_transition: missing key {key!r} (the 'next' fields go in a nested dictionary)")
        t = td[key]
        if t.shape != shape or t.dtype != dtype:
            raise ValueError(f"make_transition: {key!r} must be {dtype} with shape {shape}, got {t.dtype} {tuple(t.shape)}")
        if not torch.equal(t, torch.as_tensor(np.array(value), dtype=dtype)):
            raise ValueError(f"make_transition: wrong value for {key!r}")
    print("TODO 1 make_transition: OK")


def check_actor():
    torch.manual_seed(0)
    actor = Actor(3, 1, [-2.0], [2.0], hidden=16)
    obs = torch.randn(5, 3)
    out = actor(obs)
    if out.shape != (5, 1):
        raise ValueError(f"Actor.forward must return (B, act_dim) = (5, 1), got {tuple(out.shape)}")
    if not torch.allclose(out, 2.0 * torch.tanh(actor.net(obs)), atol=1e-6):
        raise ValueError("Actor.forward: the action must be tanh(self.net(obs)) * action_scale + action_bias")
    actor = Actor(3, 2, [0.0, -1.0], [1.0, 3.0], hidden=16)     # asymmetric bounds: the bias matters
    with torch.no_grad():
        actor.net[-1].bias.fill_(100.0)                        # huge pre-activations -> tanh = 1 -> action = high
        high = actor(torch.randn(4, 3))
        actor.net[-1].bias.fill_(-100.0)
        low = actor(torch.randn(4, 3))
    if not (torch.allclose(high, torch.tensor([1.0, 3.0])) and torch.allclose(low, torch.tensor([0.0, -1.0]))):
        raise ValueError("Actor.forward: with bounds low=[0, -1], high=[1, 3] the actions must cover exactly [low, high]: "
                         "did you add self.action_bias?")
    print("TODO 2 Actor.forward: OK")


def check_critic():
    torch.manual_seed(0)
    critic = Critic(3, 1, hidden=16)
    obs, action = torch.randn(5, 3), torch.randn(5, 1)
    out = critic(obs, action)
    if out.shape != (5, 1):
        raise ValueError(f"Critic.forward must return (B, 1) = (5, 1), got {tuple(out.shape)}")
    if not torch.allclose(out, critic.net(torch.cat([obs, action], dim=-1)), atol=1e-6):
        raise ValueError("Critic.forward: the input of self.net must be torch.cat([obs, action], dim=-1), in this order")
    print("TODO 3 Critic.forward: OK")


def check_select_action():
    torch.manual_seed(0)
    np.random.seed(0)
    actor = Actor(3, 1, [-2.0], [2.0], hidden=16)
    space = gym.spaces.Box(-2.0, 2.0, (1,), np.float32)
    obs = np.array([0.5, -0.3, 1.0], dtype=np.float32)
    action = select_action(actor, obs, 0.0, space)
    if not isinstance(action, np.ndarray) or action.shape != (1,) or action.dtype != np.float32:
        got = (action.shape, action.dtype) if isinstance(action, np.ndarray) else type(action).__name__
        raise ValueError(f"select_action must return a numpy float32 array of shape (act_dim,) = (1,), got {got}")
    with torch.no_grad():
        mu = actor(torch.as_tensor(obs)[None])[0].numpy()
    if not np.allclose(action, mu, atol=1e-6):
        raise ValueError("select_action: with noise_std = 0 it must return exactly the actor's action")
    noisy = np.array([select_action(actor, obs, 0.1, space) for _ in range(2000)])[:, 0]
    if not 0.17 < noisy.std() < 0.23 or abs(noisy.mean() - mu[0]) > 0.02:
        raise ValueError(f"select_action: with noise_std = 0.1 and torques in [-2, 2] the noise must have mean 0 and "
                         f"std 0.1 * 2 = 0.2, got mean {noisy.mean() - mu[0]:+.3f} and std {noisy.std():.3f}")
    wild = np.array([select_action(actor, obs, 10.0, space) for _ in range(200)])
    if wild.min() < -2.0 or wild.max() > 2.0:
        raise ValueError("select_action: the noisy action must be clipped to [action_space.low, action_space.high]")
    print("TODO 4 select_action: OK")


def _fake_batch(B=8, obs_dim=3, act_dim=1):
    return TensorDict({"observation": torch.randn(B, obs_dim), "action": torch.rand(B, act_dim) * 4 - 2,
                       "next": {"observation": torch.randn(B, obs_dim), "reward": torch.randn(B, 1),
                                "terminated": torch.tensor([[False], [True]] * (B // 2))}}, batch_size=[B])


def check_critic_loss():
    torch.manual_seed(0)
    actor, critic = Actor(3, 1, [-2.0], [2.0], hidden=16), Critic(3, 1, hidden=16)
    target_actor, target_critic = Actor(3, 1, [-2.0], [2.0], hidden=16), Critic(3, 1, hidden=16)
    batch, gamma = _fake_batch(), 0.9
    loss = critic_loss(critic, target_actor, target_critic, batch, gamma)
    if not torch.is_tensor(loss) or loss.dim() != 0:
        raise ValueError("critic_loss must return a scalar tensor (the mean loss over the batch)")
    obs, action, next_obs = batch["observation"], batch["action"], batch["next", "observation"]
    reward, done = batch["next", "reward"], batch["next", "terminated"].float()
    q = critic(obs, action)

    def mse(q_next, mask=True):
        target = reward + gamma * ((1 - done) if mask else 1) * q_next
        return F.mse_loss(q, target.detach())

    if not torch.allclose(loss, mse(target_critic(next_obs, target_actor(next_obs))), atol=1e-6):
        wrong = {"when terminated there is no future: multiply by (1 - terminated)":
                     mse(target_critic(next_obs, target_actor(next_obs)), mask=False),
                 "the next Q-value must come from target_critic, not from critic":
                     mse(critic(next_obs, target_actor(next_obs))),
                 "the next action must come from target_actor, not from actor":
                     mse(target_critic(next_obs, actor(next_obs))),
                 "the next action must be target_actor(next_obs), not the action stored in the batch":
                     mse(target_critic(next_obs, action))}
        for message, value in wrong.items():
            if torch.allclose(loss, value, atol=1e-6):
                raise ValueError(f"critic_loss: {message}")
        squeezed = reward.squeeze(-1) + gamma * (1 - done.squeeze(-1)) * target_critic(next_obs, target_actor(next_obs)).squeeze(-1)
        if torch.allclose(loss, F.mse_loss(q.expand(-1, len(q)), squeezed.detach().expand(len(q), -1)), atol=1e-5):
            raise ValueError("critic_loss: prediction and target have different shapes, (B, 1) and (B,), and "
                             "broadcasting turned them into a (B, B) matrix! Keep everything (B, 1)")
        raise ValueError("critic_loss: wrong value. target = r + gamma * (1 - terminated) * "
                         "Q_target(s', mu_target(s')), loss = F.mse_loss(critic(s, a), target)")
    loss.backward()
    for name, net in [("target_actor", target_actor), ("target_critic", target_critic), ("actor", actor)]:
        if any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()):
            raise ValueError(f"critic_loss: {name} must not receive any gradient (compute the target in torch.no_grad())")
    if all(p.grad is None for p in critic.parameters()):
        raise ValueError("critic_loss: the critic does not receive any gradient: is the prediction critic(obs, action)?")
    print("TODO 5 critic_loss: OK")


def check_actor_loss():
    torch.manual_seed(0)
    actor, critic = Actor(3, 1, [-2.0], [2.0], hidden=16), Critic(3, 1, hidden=16)
    batch = _fake_batch()
    loss = actor_loss(actor, critic, batch)
    if not torch.is_tensor(loss) or loss.dim() != 0:
        raise ValueError("actor_loss must return a scalar tensor (the mean over the batch)")
    q = critic(batch["observation"], actor(batch["observation"])).mean()
    if torch.allclose(loss, q, atol=1e-6):
        raise ValueError("actor_loss: the optimizer MINIMIZES the loss, and we want to MAXIMIZE Q: return -Q")
    if torch.allclose(loss, -critic(batch["observation"], batch["action"]).mean(), atol=1e-6):
        raise ValueError("actor_loss: evaluate the critic on the actor's actions, actor(obs), not on the stored actions")
    if not torch.allclose(loss, -q, atol=1e-6):
        raise ValueError("actor_loss: wrong value, it must be -critic(obs, actor(obs)).mean()")
    loss.backward()
    if all(p.grad is None or p.grad.abs().sum() == 0 for p in actor.parameters()):
        raise ValueError("actor_loss: the actor does not receive any gradient: don't use torch.no_grad() or .detach() here")
    print("TODO 6 actor_loss: OK\n")


# ----------------------------------------------------------------------------- evaluation and plots
def evaluate(actor, env_id, n_episodes, device, seed=10_000, render_mode=None):
    """Average return of the actor WITHOUT exploration noise over n_episodes, on a separate environment."""
    env = gym.make(env_id, render_mode=render_mode)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(select_action(actor, obs, 0.0, env.action_space, device))
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))


def record_video(actor, env_id, device, folder):
    env = gym.wrappers.RecordVideo(gym.make(env_id, render_mode="rgb_array"), folder, name_prefix="ddpg",
                                   episode_trigger=lambda i: True)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(select_action(actor, obs, 0.0, env.action_space, device))
        done = terminated or truncated
    env.close()
    print(f"Video saved in {folder}")


def plot_returns(episode_returns, eval_steps, eval_returns, env_id):
    fig, ax = plt.subplots(figsize=(9, 4))
    steps, returns = zip(*episode_returns)
    ax.plot(steps, returns, ".", ms=4, alpha=0.5, label="training episodes (with noise)")
    ax.plot(eval_steps, eval_returns, "o-", label="evaluation (no noise)")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("return")
    ax.set_title(f"DDPG on {env_id}")
    ax.legend()
    plt.tight_layout()
    return fig


@torch.no_grad()
def plot_pendulum_policy(actor, critic, device, n=101):
    """Pendulum only: the torque chosen by the actor and the value Q(s, mu(s)) for every angle and angular velocity."""
    theta, theta_dot = torch.meshgrid(torch.linspace(-np.pi, np.pi, n), torch.linspace(-8, 8, n), indexing="xy")
    obs = torch.stack([torch.cos(theta), torch.sin(theta), theta_dot], dim=-1).reshape(-1, 3).to(device)
    action = actor(obs)
    value = critic(obs, action)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    extent = [-np.pi, np.pi, -8, 8]
    for ax, data, title, cmap in [(axes[0], action, "torque chosen by the actor, mu(s)", "coolwarm"),
                                  (axes[1], value, "value of the state, Q(s, mu(s))", "viridis")]:
        im = ax.imshow(data.reshape(n, n).cpu(), origin="lower", extent=extent, aspect="auto", cmap=cmap)   # rows = velocity
        ax.set_xlabel("angle theta (0 = upright)")
        ax.set_ylabel("angular velocity")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------- training
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="Pendulum-v1")
    parser.add_argument("--total_steps", type=int, default=20_000, help="environment steps (Pendulum: 200 per episode)")
    parser.add_argument("--actor_lr", type=float, default=1e-3)
    parser.add_argument("--critic_lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--buffer_size", type=int, default=100_000)
    parser.add_argument("--learning_starts", type=int, default=1_000, help="steps with random actions before learning")
    parser.add_argument("--tau", type=float, default=0.005, help="soft update coefficient of the target networks")
    parser.add_argument("--policy_delay", type=int, default=2, help="actor and target update period (TD3)")
    parser.add_argument("--target_noise", type=float, default=0.2, help="target policy smoothing noise, fraction of action scale")
    parser.add_argument("--noise_clip", type=float, default=0.5, help="clip for target smoothing noise, fraction of action scale")
    parser.add_argument("--noise_std", type=float, default=0.1, help="exploration noise, fraction of the action range")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--eval_every", type=int, default=2_000)
    parser.add_argument("--eval_episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: cuda if available, else cpu)")
    parser.add_argument("--watch", action="store_true", help="at the end, watch the trained agent")
    parser.add_argument("--video", action="store_true", help="at the end, save a video of the trained agent")
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()

    check_make_transition()
    check_actor()
    check_critic()
    check_select_action()
    check_critic_loss()
    check_actor_loss()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    env = gym.wrappers.RecordEpisodeStatistics(gym.make(args.env))
    env.action_space.seed(args.seed)
    if not isinstance(env.action_space, gym.spaces.Box):
        raise ValueError(f"DDPG needs a continuous (Box) action space, {args.env} has {env.action_space}")
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    low, high = env.action_space.low, env.action_space.high
    print(f"Environment: {args.env}, observations: {obs_dim} numbers, actions: {act_dim} numbers, low {low}, high {high}")

    actor = Actor(obs_dim, act_dim, low, high, args.hidden).to(device)
    critic = TwinCritic(obs_dim, act_dim, args.hidden).to(device)
    target_actor, target_critic = copy.deepcopy(actor), copy.deepcopy(critic)
    target_actor.requires_grad_(False)
    target_critic.requires_grad_(False)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    # The replay buffer of TorchRL: the transitions are stored in preallocated tensors (created at the first add),
    # and sample() returns a TensorDict with batch_size=[batch_size]
    buffer = ReplayBuffer(storage=LazyTensorStorage(args.buffer_size), batch_size=args.batch_size)

    run_name = time.strftime(f"ddpg_{args.env}_%Y%m%d-%H%M%S")
    writer = SummaryWriter(os.path.join(HERE, "runs", run_name))
    print(f"TensorBoard logs in runs/{run_name}  ->  run:  tensorboard --logdir runs\n")

    ckpt_path = os.path.join(HERE, f"ddpg_{args.env}.pth")
    episode_returns, eval_steps, eval_returns = [], [], []
    best_eval = -np.inf
    obs, _ = env.reset(seed=args.seed)
    start = time.time()
    for step in range(1, args.total_steps + 1):
        # 1. act: uniformly random actions at the beginning, then the actor plus exploration noise
        if step <= args.learning_starts:
            action = env.action_space.sample()
        else:
            action = select_action(actor, obs, args.noise_std, env.action_space, device)
        next_obs, reward, terminated, truncated, info = env.step(action)
        buffer.add(make_transition(obs, action, reward, next_obs, terminated))   # terminated, NOT truncated (Lab 1)
        obs = next_obs
        if terminated or truncated:
            ep_return = float(info["episode"]["r"])
            episode_returns.append((step, ep_return))
            writer.add_scalar("train/episode_return", ep_return, step)
            obs, _ = env.reset()

        # 2. learn: one update of the critic, one of the actor, and the soft update of both targets
        if step > args.learning_starts:
            batch = buffer.sample().to(device)

            loss_c = critic_loss(critic, target_actor, target_critic, batch, args.gamma,
                                 args.target_noise, args.noise_clip)
            critic_optimizer.zero_grad()
            loss_c.backward()
            critic_optimizer.step()

            loss_a = None
            if step % args.policy_delay == 0:
                loss_a = actor_loss(actor, critic, batch)
                actor_optimizer.zero_grad()
                loss_a.backward()         # it also leaves gradients in the critic: critic_optimizer.zero_grad() clears them
                actor_optimizer.step()

                soft_update(target_critic, critic, args.tau)
                soft_update(target_actor, actor, args.tau)
            if step % 100 == 0:
                writer.add_scalar("train/critic_loss", loss_c.item(), step)
                if loss_a is not None:
                    writer.add_scalar("train/actor_loss", loss_a.item(), step)
                    writer.add_scalar("train/mean_q", -loss_a.item(), step)

        # 3. every now and then, measure how good the actor is without noise
        if step % args.eval_every == 0:
            eval_return = evaluate(actor, args.env, args.eval_episodes, device)
            eval_steps.append(step)
            eval_returns.append(eval_return)
            writer.add_scalar("eval/return", eval_return, step)
            last = [r for _, r in episode_returns[-10:]]
            print(f"step {step:6d}  train return (last 10 ep.) {np.mean(last):8.1f}  eval return {eval_return:8.1f}  "
                  f"({time.time() - start:.0f}s)")
            if eval_return >= best_eval:
                best_eval = eval_return
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, ckpt_path)
    env.close()

    print(f"\nBest evaluation return: {best_eval:.1f}  (model saved to {ckpt_path})")
    checkpoint = torch.load(ckpt_path, map_location=device)
    actor.load_state_dict(checkpoint["actor"])
    critic.load_state_dict(checkpoint["critic"])
    if episode_returns:
        writer.add_figure("returns", plot_returns(episode_returns, eval_steps, eval_returns, args.env))
    if args.env.startswith("Pendulum"):
        writer.add_figure("policy_and_value", plot_pendulum_policy(actor, critic, device))
    writer.close()
    if args.video:
        record_video(actor, args.env, device, os.path.join(HERE, "videos"))
    if args.watch:
        print("Watching the trained agent (close the window to stop) ...")
        print(f"return: {evaluate(actor, args.env, 3, device, render_mode='human'):.1f}")
    if not args.no_plot:
        plt.show()


if __name__ == "__main__":
    main()
