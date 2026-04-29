import time
import numpy as np
import gymnasium as gym


# =========================
# Settings
# =========================
ENV_NAME = "Taxi-v3"   

TRAIN_EPISODES = 8000
MAX_STEPS = 100

ALPHA = 0.1            # learning rate
GAMMA = 0.95           # discount factor

EPSILON = 1.0          # exploration rate
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9995

RENDER_EPISODES = 5
RENDER_DELAY = 0.35


# =========================
# Training environment
# toggle human mode to see the agent learning in real-time (not recommended for long training)
# =========================
env = gym.make(ENV_NAME, render_mode="human")

n_states = env.observation_space.n
n_actions = env.action_space.n

q_table = np.zeros((n_states, n_actions))

episode_rewards = []


# =========================
# Q-learning training
# =========================
for episode in range(TRAIN_EPISODES):
    state, info = env.reset()
    total_reward = 0

    for step in range(MAX_STEPS):
        # Epsilon-greedy action selection
        if np.random.random() < EPSILON:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        # Q-learning update
        best_next_action = np.max(q_table[next_state])

        q_table[state, action] = q_table[state, action] + ALPHA * (
            reward + GAMMA * best_next_action - q_table[state, action]
        )

        state = next_state
        total_reward += reward

        if done:
            break

    # Reduce exploration over time
    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)

    episode_rewards.append(total_reward)

    if (episode + 1) % 500 == 0:
        avg_reward = np.mean(episode_rewards[-500:])
        print(
            f"Episode {episode + 1}/{TRAIN_EPISODES} | "
            f"Average reward: {avg_reward:.2f} | "
            f"Epsilon: {EPSILON:.3f}"
        )

env.close()


# =========================
# Watch trained agent
# =========================
print("\nTraining finished.")
print("Now showing trained agent in human render mode...\n")

render_env = gym.make(ENV_NAME, render_mode="human")

for episode in range(RENDER_EPISODES):
    state, info = render_env.reset()
    total_reward = 0

    print(f"Render episode {episode + 1}")

    for step in range(MAX_STEPS):
        action = np.argmax(q_table[state])

        state, reward, terminated, truncated, info = render_env.step(action)
        total_reward += reward

        time.sleep(RENDER_DELAY)

        if terminated or truncated:
            break

    print(f"Episode reward: {total_reward}\n")
    time.sleep(1)

render_env.close()