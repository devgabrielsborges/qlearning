# %%
import numpy as np
import gymnasium as gym
import random
import imageio
from tqdm.auto import trange  # falls back to console bar if widgets missing

# %%
env_id = "FrozenLake-v1"
env_kwargs = {"map_name": "4x4", "is_slippery": False}
env = gym.make(env_id, **env_kwargs)

print("Observation Space", env.observation_space)
print(
    "Sample observation", env.observation_space.sample()
)  # display a random observation
# %%
print("Action Space Shape", env.action_space.n)
print("Action Space Sample", env.action_space.sample())
# %%
state_space = env.observation_space.n
print("There are ", state_space, " possible states")

action_space = env.action_space.n
print("There are ", action_space, " possible actions")


# %%
def initialize_q_table(state_space, action_space):
    Qtable = np.zeros((state_space, action_space))
    return Qtable


Qtable_frozenlake = initialize_q_table(state_space, action_space)


# %%
def epsilon_greedy_policy(Qtable, state, epsilon):
    random_int = random.uniform(0, 1)
    if random_int > epsilon:
        action = np.argmax(Qtable[state])
    else:
        action = env.action_space.sample()
    return action


# %%
def greedy_policy(Qtable, state):
    action = np.argmax(Qtable[state])
    return action


# %%
# Training parameters
n_training_episodes = 10000
learning_rate = 0.7

# Evaluation parameters
n_eval_episodes = 100

# Environment parameters
max_steps = 99
gamma = 0.95
eval_seed = []

# Exploration parameters
max_epsilon = 1.0
min_epsilon = 0.05
decay_rate = 0.0005


# %%
def train(
    n_training_episodes, min_epsilon, max_epsilon, decay_rate, env, max_steps, Qtable
):
    for episode in trange(n_training_episodes):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(
            -decay_rate * episode
        )
        # Reset the environment (Gymnasium returns observation and info)
        state, _ = env.reset()
        step = 0
        done = False

        # repeat
        for step in range(max_steps):
            action = epsilon_greedy_policy(Qtable, state, epsilon)

            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            Qtable[state][action] = Qtable[state][action] + learning_rate * (
                reward + gamma * np.max(Qtable[new_state]) - Qtable[state][action]
            )

            # If done, finish the episode
            if done:
                break

            # Our state is the new state
            state = new_state
    return Qtable


# %%
Qtable_frozenlake = train(
    n_training_episodes,
    min_epsilon,
    max_epsilon,
    decay_rate,
    env,
    max_steps,
    Qtable_frozenlake,
)
# %%
Qtable_frozenlake


# %%
def evaluate_agent(env, max_steps, n_eval_episodes, Q, seed):
    episode_rewards = []
    for episode in range(n_eval_episodes):
        if seed:
            state, _ = env.reset(seed=seed[episode])
        else:
            state, _ = env.reset()
        done = False
        total_rewards_ep = 0

        for step in range(max_steps):
            # Take the action (index) that has the maximum reward
            action = np.argmax(Q[state][:])
            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_rewards_ep += reward

            if done:
                break
            state = new_state
        episode_rewards.append(total_rewards_ep)
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    return mean_reward, std_reward


# %%
# Evaluate our Agent
mean_reward, std_reward = evaluate_agent(
    env,
    max_steps,
    n_eval_episodes,
    Qtable_frozenlake,
    eval_seed,
)
print(f"Mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")


# %%
def record_video(env, Qtable, out_directory, fps=1):
    render_env = gym.make(env_id, render_mode="rgb_array", **env_kwargs)
    images = []
    done = False
    state, _ = render_env.reset(seed=random.randint(0, 500))
    frame = render_env.render()
    if frame is None:
        render_env.close()
        raise RuntimeError(
            "Environment returned no frame; set render_mode='rgb_array'."
        )
    images.append(frame)
    while not done:
        # Take the action (index) that has the maximum expected future reward
        action = np.argmax(Qtable[state][:])
        state, reward, terminated, truncated, info = render_env.step(action)
        done = terminated or truncated
        frame = render_env.render()
        if frame is None:
            render_env.close()
            raise RuntimeError("Environment returned no frame during rollout.")
        images.append(frame)
    render_env.close()
    imageio.mimsave(
        out_directory,
        [np.array(frame) for frame in images],
        fps=fps,
    )


# %%
video_path = "./replay.gif"
video_fps = 1
record_video(env, Qtable_frozenlake, video_path, video_fps)

# %%
