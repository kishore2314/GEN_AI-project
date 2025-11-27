import torch
import numpy as np
from actor_critic_agent import A2CAgent
from student_simulator import StudentSimulatorEnv

# Define discrete bins for content difficulty
DIFFICULTY_BINS = [0.2, 0.4, 0.6, 0.8]

def decode_action(action_idx):
    """Map integer action to actual action dict for StudentSimulatorEnv."""
    num_interactions = 4
    num_feedbacks = 3
    num_difficulties = len(DIFFICULTY_BINS)

    # Decode
    idx = action_idx
    interaction_type_idx = idx % num_interactions
    idx //= num_interactions
    feedback_type_idx = idx % num_feedbacks
    idx //= num_feedbacks
    difficulty_idx = idx % num_difficulties

    return {
        'content_difficulty': DIFFICULTY_BINS[difficulty_idx],
        'interaction_type': interaction_type_idx,
        'feedback_type': feedback_type_idx
    }

def run_training(episodes=200, max_steps_per_episode=50, lr=1e-3, gamma=0.99):
    env = StudentSimulatorEnv(student_profile="average")
    state_dim = env.observation_space.shape[0]

    # Total discrete actions = difficulties * interactions * feedbacks
    action_dim = len(DIFFICULTY_BINS) * 4 * 3
    agent = A2CAgent(state_dim=state_dim, action_dim=action_dim, lr=lr, gamma=gamma)

    all_rewards = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        ep_reward = 0

        for step in range(max_steps_per_episode):
            action_idx, log_prob = agent.select_action(state)
            action = decode_action(action_idx)

            next_state, reward, done, info = env.step(action)
            agent.store_transition((state, action_idx, log_prob, reward, next_state, float(done)))

            state = next_state
            ep_reward += reward
            if done:
                break

        agent.train_step()
        all_rewards.append(ep_reward)

        if ep % 10 == 0:
            print(f"Episode {ep}/{episodes} | Total Reward: {ep_reward:.2f}")

    agent.save("a2c_student_simulator.pt")
    print("Training complete!")

    return agent, all_rewards

if __name__ == "__main__":
    agent, rewards = run_training()
