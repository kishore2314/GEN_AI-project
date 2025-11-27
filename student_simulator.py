# Enhanced Student Simulator with Skill and Engagement States for DRL-based Education AI
# Updated version with improved confusion modeling

import numpy as np
import random
import json
import gymnasium
from gymnasium import spaces
from typing import Dict, Tuple, List

class StudentSimulator:
    """
    A student simulator environment for training reinforcement learning agents.
    Models student skill levels, engagement, and learning dynamics.
    """
    def __init__(self, student_profile: str = "average"):
        """
        Initialize student simulator with configurable profile.
        Args:
            student_profile: Type of student ("struggling", "average", "advanced")
        """
        self.student_profile = student_profile
        self.trajectory = []
        self.metrics = {
            'total_learning_events': 0,
            'successful_learning_events': 0,
            'total_reward': 0.0,
            'peak_engagement': 0.0,
            'peak_skill': 0.0,
            'peak_confusion': 0.0
        }
        self.reset()
        
    def reset(self) -> Dict[str, float]:
        """
        Reset the student state for a new learning session.
        Returns:
            Initial state dictionary
        """
        # Initialize based on student profile
        if self.student_profile == "struggling":
            self.skill_level = np.random.uniform(0.1, 0.3)
            self.engagement = np.random.uniform(0.3, 0.5)
            self.motivation = np.random.uniform(0.2, 0.4)
            self.learning_rate = 0.05
        elif self.student_profile == "advanced":
            self.skill_level = np.random.uniform(0.7, 0.9)
            self.engagement = np.random.uniform(0.7, 0.9)
            self.motivation = np.random.uniform(0.7, 0.9)
            self.learning_rate = 0.15
        else:  # average
            self.skill_level = np.random.uniform(0.4, 0.6)
            self.engagement = np.random.uniform(0.5, 0.7)
            self.motivation = np.random.uniform(0.5, 0.7)
            self.learning_rate = 0.10

        # Additional state variables
        self.self_efficacy = np.random.uniform(0.4, 0.8)
        self.fatigue = 0.0
        self.confusion_level = 0.0
        self.time_spent = 0
        self.consecutive_failures = 0
        self.consecutive_successes = 0
        
        # Reset metrics
        self.trajectory = []
        self.metrics = {
            'total_learning_events': 0,
            'successful_learning_events': 0,
            'total_reward': 0.0,
            'peak_engagement': 0.0,
            'peak_skill': 0.0,
            'peak_confusion': 0.0
        }

        return self.get_state()
    
    def get_state(self) -> Dict[str, float]:
        """
        Get current student state.
        Returns:
            Dictionary containing all state variables
        """
        return {
            'skill_level': self.skill_level,
            'engagement': self.engagement,
            'motivation': self.motivation,
            'self_efficacy': self.self_efficacy,
            'fatigue': self.fatigue,
            'confusion_level': self.confusion_level,
            'time_spent': self.time_spent,
            'consecutive_failures': self.consecutive_failures,
            'consecutive_successes': self.consecutive_successes
        }
    
    def get_state_vector(self) -> np.ndarray:
        """
        Return state as normalized numpy array for RL agents.
        Returns:
            9-dimensional numpy array with normalized state values
        """
        return np.array([
            self.skill_level,           # Already 0-1
            self.engagement,            # Already 0-1
            self.motivation,            # Already 0-1
            self.self_efficacy,         # Already 0-1
            self.fatigue,               # Already 0-1
            self.confusion_level,       # Already 0-1
            self.time_spent / 50.0,     # Normalize by max time
            min(self.consecutive_failures / 10.0, 1.0),  # Normalize by reasonable max
            min(self.consecutive_successes / 10.0, 1.0)  # Normalize by reasonable max
        ], dtype=np.float32)
    
    def step(self, action: Dict[str, any]) -> Tuple[Dict[str, float], float, bool, Dict]:
        """
        Execute one step in the learning environment.
        Args:
            action: Dictionary containing:
                - 'content_difficulty': float (0-1) - difficulty of presented content
                - 'interaction_type': str ('question', 'explanation', 'hint', 'practice')
                - 'feedback_type': str ('immediate', 'delayed', 'detailed')
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        content_difficulty = action.get('content_difficulty', 0.5)
        interaction_type = action.get('interaction_type', 'explanation')
        feedback_type = action.get('feedback_type', 'immediate')
        
        # Increment time
        self.time_spent += 1
        
        # Calculate difficulty match (optimal when content matches skill level)
        difficulty_match = 1.0 - abs(content_difficulty - self.skill_level)
        
        # Simulate learning outcome based on multiple factors
        learning_probability = self._calculate_learning_probability(
            difficulty_match, interaction_type, feedback_type
        )
        learned = np.random.random() < learning_probability
        
        # Update skill level
        if learned:
            skill_gain = self.learning_rate * difficulty_match * self.engagement
            self.skill_level = min(1.0, self.skill_level + skill_gain)
            self.consecutive_successes += 1
            self.consecutive_failures = 0
            self.self_efficacy = min(1.0, self.self_efficacy + 0.02)
        else:
            self.consecutive_failures += 1
            self.consecutive_successes = 0
            self.self_efficacy = max(0.0, self.self_efficacy - 0.03)
        
        # Update confusion (new improved logic)
        self._update_confusion(learned, content_difficulty, interaction_type)
        
        # Update engagement based on multiple factors
        self._update_engagement(difficulty_match, interaction_type, learned)
        
        # Update motivation
        self._update_motivation(learned)
        
        # Update fatigue
        self.fatigue = min(1.0, self.fatigue + 0.05)
        if interaction_type == 'practice' and learned:
            self.fatigue = max(0.0, self.fatigue - 0.02)  # Practice success reduces fatigue
        
        # Calculate reward
        reward = self._calculate_reward(learned, difficulty_match, content_difficulty)
        
        # Update metrics
        self.metrics['total_learning_events'] += 1
        if learned:
            self.metrics['successful_learning_events'] += 1
        self.metrics['total_reward'] += reward
        self.metrics['peak_engagement'] = max(self.metrics['peak_engagement'], self.engagement)
        self.metrics['peak_skill'] = max(self.metrics['peak_skill'], self.skill_level)
        self.metrics['peak_confusion'] = max(self.metrics['peak_confusion'], self.confusion_level)
        
        # Store trajectory
        self.trajectory.append({
            'step': self.time_spent,
            'action': action.copy(),
            'state_before': self.get_state(),
            'learned': learned,
            'reward': reward
        })
        
        # Check if session should end
        done = self._check_termination()
        
        # Additional info
        info = {
            'learned': learned,
            'difficulty_match': difficulty_match,
            'learning_probability': learning_probability
        }
        
        return self.get_state(), reward, done, info
    
    def _calculate_learning_probability(self, difficulty_match: float, 
                                       interaction_type: str, 
                                       feedback_type: str) -> float:
        """Calculate probability of successful learning."""
        # Base probability from difficulty match and engagement
        base_prob = 0.3 + (0.4 * difficulty_match * self.engagement)
        
        # Modifiers based on interaction type
        interaction_modifiers = {
            'question': 0.15,
            'explanation': 0.10,
            'hint': 0.12,
            'practice': 0.20
        }
        base_prob += interaction_modifiers.get(interaction_type, 0.10)
        
        # Feedback modifier
        if feedback_type == 'detailed':
            base_prob += 0.08
        elif feedback_type == 'immediate':
            base_prob += 0.05
        
        # Adjust for motivation and self-efficacy
        base_prob *= (0.7 + 0.3 * self.motivation)
        base_prob *= (0.7 + 0.3 * self.self_efficacy)
        
        # Penalize for fatigue and confusion
        base_prob *= (1.0 - 0.3 * self.fatigue)
        base_prob *= (1.0 - 0.4 * self.confusion_level)
        
        return np.clip(base_prob, 0.05, 0.95)
    
    def _update_confusion(self, learned: bool, content_difficulty: float, 
                         interaction_type: str):
        """Update student confusion level based on learning outcomes."""
        
        if learned:
            # Successful learning reduces confusion
            if self.confusion_level > 0:
                self.confusion_level = max(0.0, self.confusion_level - 0.10)
        else:
            # Failed learning with difficult content increases confusion
            difficulty_gap = content_difficulty - self.skill_level
            
            if difficulty_gap > 0.3:
                # Very difficult content causes significant confusion
                self.confusion_level = min(1.0, self.confusion_level + 0.20)
            elif difficulty_gap > 0.2:
                # Moderately difficult content causes some confusion
                self.confusion_level = min(1.0, self.confusion_level + 0.15)
            elif difficulty_gap > 0.1:
                # Slightly difficult content causes minor confusion
                self.confusion_level = min(1.0, self.confusion_level + 0.08)
        
        # Supportive interaction types help reduce confusion
        # (applied after learning outcome to provide remediation)
        if interaction_type == 'explanation' and self.confusion_level > 0.1:
            self.confusion_level = max(0.0, self.confusion_level - 0.12)
        elif interaction_type == 'hint' and self.confusion_level > 0.1:
            self.confusion_level = max(0.0, self.confusion_level - 0.08)
        
        # Consecutive failures compound confusion
        if self.consecutive_failures > 3:
            self.confusion_level = min(1.0, self.confusion_level + 0.10)
    
    def _update_engagement(self, difficulty_match: float, 
                          interaction_type: str, 
                          learned: bool):
        """Update student engagement level."""
        # Engagement increases with optimal difficulty
        if difficulty_match > 0.7:
            self.engagement = min(1.0, self.engagement + 0.05)
        elif difficulty_match < 0.3:
            self.engagement = max(0.0, self.engagement - 0.08)
        
        # Interactive types increase engagement
        if interaction_type in ['question', 'practice']:
            self.engagement = min(1.0, self.engagement + 0.03)
        
        # Success increases engagement
        if learned:
            self.engagement = min(1.0, self.engagement + 0.02)
        
        # Too many consecutive failures decrease engagement
        if self.consecutive_failures > 3:
            self.engagement = max(0.0, self.engagement - 0.10)
        
        # Fatigue decreases engagement
        self.engagement = max(0.0, self.engagement - 0.02 * self.fatigue)
        
        # Confusion decreases engagement
        self.engagement = max(0.0, self.engagement - 0.03 * self.confusion_level)
        
        # Motivation influences engagement
        self.engagement = 0.7 * self.engagement + 0.3 * self.motivation
    
    def _update_motivation(self, learned: bool):
        """Update student motivation."""
        if learned:
            self.motivation = min(1.0, self.motivation + 0.03)
        else:
            self.motivation = max(0.0, self.motivation - 0.02)
        
        # Consecutive successes boost motivation
        if self.consecutive_successes > 2:
            self.motivation = min(1.0, self.motivation + 0.05)
        
        # Too much fatigue reduces motivation
        if self.fatigue > 0.7:
            self.motivation = max(0.0, self.motivation - 0.05)
        
        # High confusion demotivates
        if self.confusion_level > 0.6:
            self.motivation = max(0.0, self.motivation - 0.03)
    
    def _calculate_reward(self, learned: bool, difficulty_match: float, 
                         content_difficulty: float) -> float:
        """Calculate reward with curriculum learning considerations."""
        reward = 0.0
        
        # Base learning reward scaled by difficulty
        if learned:
            # Reward harder content more (curriculum progression)
            difficulty_bonus = 0.5 + (0.5 * self.skill_level)
            reward += 1.0 * difficulty_bonus
        else:
            # Smaller penalty to encourage exploration
            reward -= 0.2
        
        # Engagement maintenance (crucial for long-term learning)
        reward += 0.4 * self.engagement
        
        # Zone of Proximal Development (ZPD) reward
        # Optimal difficulty is slightly above skill level
        optimal_difficulty = self.skill_level + 0.1
        zpd_distance = abs(content_difficulty - optimal_difficulty)
        zpd_reward = max(0, 1.0 - zpd_distance * 2)
        reward += 0.3 * zpd_reward
        
        # Penalties for poor states
        reward -= 0.5 * self.fatigue
        reward -= 0.4 * self.confusion_level
        
        # Bonus for sustained mastery progress
        if self.consecutive_successes > 2:
            reward += 0.6
        
        # Penalty for disengagement patterns
        if self.consecutive_failures > 3:
            reward -= 0.4
        
        return reward
    
    def _check_termination(self) -> bool:
        """Check if learning session should terminate."""
        # End if student is too fatigued
        if self.fatigue > 0.9:
            return True

        # End if engagement drops too low
        if self.engagement < 0.1:
            return True

        # End if skill level mastered
        if self.skill_level > 0.95:
            return True

        # End if time limit reached
        if self.time_spent >= 50:
            return True

        return False
    
    def get_metrics(self) -> Dict[str, float]:
        """Return accumulated performance metrics."""
        success_rate = (self.metrics['successful_learning_events'] / 
                       max(1, self.metrics['total_learning_events']))
        return {
            **self.metrics,
            'success_rate': success_rate,
            'avg_reward': self.metrics['total_reward'] / max(1, self.time_spent)
        }
    
    def save_episode_data(self, filename: str):
        """Save episode trajectory for analysis."""
        episode_data = {
            'profile': self.student_profile,
            'trajectory': self.trajectory,
            'final_metrics': self.get_metrics(),
            'final_state': self.get_state()
        }
        with open(filename, 'w') as f:
            json.dump(episode_data, f, indent=2)


class StudentSimulatorEnv(gymnasium.Env):
    """OpenAI Gym compatible wrapper for student simulator."""
    
    def __init__(self, student_profile="average"):
        super(StudentSimulatorEnv, self).__init__()
        
        self.simulator = StudentSimulator(student_profile)
        
        # Define action space - using Box for continuous difficulty and Discrete for types
        self.action_space = spaces.Dict({
            'content_difficulty': spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            'interaction_type': spaces.Discrete(4),  # 0=question, 1=explanation, 2=hint, 3=practice
            'feedback_type': spaces.Discrete(3)      # 0=immediate, 1=delayed, 2=detailed
        })
        
        # Define observation space (9-dimensional normalized state)
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(9,), dtype=np.float32
        )
        
        self.interaction_types = ['question', 'explanation', 'hint', 'practice']
        self.feedback_types = ['immediate', 'delayed', 'detailed']
    
    def reset(self):
        """Reset the environment."""
        state_dict = self.simulator.reset()
        return self.simulator.get_state_vector()
    
    def step(self, action):
        """Execute one step."""
        # Convert action format
        if isinstance(action, dict):
            action_dict = {
                'content_difficulty': float(action['content_difficulty'][0]),
                'interaction_type': self.interaction_types[action['interaction_type']],
                'feedback_type': self.feedback_types[action['feedback_type']]
            }
        else:
            # Handle simple action format (for compatibility)
            action_dict = action
        
        state_dict, reward, done, info = self.simulator.step(action_dict)
        state_vector = self.simulator.get_state_vector()
        
        return state_vector, reward, done, info
    
    def render(self, mode='human'):
        """Render the environment state."""
        state = self.simulator.get_state()
        print(f"Step {state['time_spent']}: Skill={state['skill_level']:.3f}, "
              f"Engagement={state['engagement']:.3f}, Confusion={state['confusion_level']:.3f}, "
              f"Fatigue={state['fatigue']:.3f}")


# Example usage and demonstration
if __name__ == "__main__":
    print("=" * 70)
    print("ENHANCED STUDENT SIMULATOR WITH IMPROVED CONFUSION MODELING")
    print("=" * 70)
    print()

    # Create different student profiles
    profiles = ["struggling", "average", "advanced"]

    for profile in profiles:
        print(f"\n{'=' * 70}")
        print(f"SIMULATING {profile.upper()} STUDENT")
        print(f"{'=' * 70}\n")
        
        student = StudentSimulator(student_profile=profile)
        initial_state = student.reset()
        
        print("Initial State:")
        for key, value in initial_state.items():
            print(f"  {key:25s}: {value:.3f}")
        
        # Simulate learning interactions
        print(f"\n{'-' * 70}")
        print("SIMULATION OF 5 LEARNING STEPS")
        print(f"{'-' * 70}\n")
        
        actions = [
            {'content_difficulty': 0.3, 'interaction_type': 'explanation', 'feedback_type': 'detailed'},
            {'content_difficulty': 0.5, 'interaction_type': 'question', 'feedback_type': 'immediate'},
            {'content_difficulty': 0.5, 'interaction_type': 'practice', 'feedback_type': 'immediate'},
            {'content_difficulty': 0.6, 'interaction_type': 'hint', 'feedback_type': 'delayed'},
            {'content_difficulty': 0.7, 'interaction_type': 'practice', 'feedback_type': 'detailed'}
        ]
        
        for i, action in enumerate(actions, 1):
            state, reward, done, info = student.step(action)
            
            print(f"Step {i}:")
            print(f"  Action: difficulty={action['content_difficulty']:.1f}, " 
                  f"type={action['interaction_type']}, feedback={action['feedback_type']}")
            print(f"  Learned: {info['learned']}")
            print(f"  Reward: {reward:.3f}")
            print(f"  Skill Level: {state['skill_level']:.3f}")
            print(f"  Engagement: {state['engagement']:.3f}")
            print(f"  Confusion: {state['confusion_level']:.3f}")
            print(f"  Fatigue: {state['fatigue']:.3f}")
            print()
            
            if done:
                print("  Session terminated!")
                break
        
        # Display metrics
        print(f"\n{'-' * 70}")
        print("EPISODE METRICS")
        print(f"{'-' * 70}")
        metrics = student.get_metrics()
        for key, value in metrics.items():
            print(f"  {key:30s}: {value:.3f}")

    print(f"\n{'=' * 70}")
    print("DEMONSTRATION: USING GYM ENVIRONMENT WRAPPER")
    print(f"{'=' * 70}\n")
    
    # Demonstrate Gym wrapper
    env = StudentSimulatorEnv(student_profile="struggling")
    obs = env.reset()
    print(f"Initial observation vector shape: {obs.shape}")
    print(f"Initial observation: {obs}")
    print()
    
    # Take several sample actions to show confusion dynamics
    print("Testing confusion dynamics with struggling student:")
    print("-" * 70)
    
    actions_test = [
        {'content_difficulty': np.array([0.7]), 'interaction_type': 3, 'feedback_type': 0},  # hard practice
        {'content_difficulty': np.array([0.8]), 'interaction_type': 0, 'feedback_type': 0},  # harder question
        {'content_difficulty': np.array([0.3]), 'interaction_type': 1, 'feedback_type': 2},  # easy explanation
    ]
    
    for i, sample_action in enumerate(actions_test, 1):
        obs, reward, done, info = env.step(sample_action)
        interaction = ['question', 'explanation', 'hint', 'practice'][sample_action['interaction_type']]
        print(f"\nStep {i}: difficulty={sample_action['content_difficulty'][0]:.1f}, type={interaction}")
        print(f"  Confusion: {obs[5]:.3f}, Engagement: {obs[1]:.3f}, Skill: {obs[0]:.3f}")
        print(f"  Learned: {info['learned']}, Reward: {reward:.3f}")
        
        if done:
            print("  Session ended!")
            break
    
    print(f"\n{'=' * 70}")
    print("SIMULATION COMPLETE - Confusion now properly tracked!")
    print(f"{'=' * 70}")
