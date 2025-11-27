# visualization_dashboard.py
# Visualization of student learning curves and progress reports

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict
import json
from datetime import datetime

class LearningDashboard:
    """
    Visualize student learning progress and generate reports.
    """
    def __init__(self, style: str = "seaborn-v0_8-darkgrid"):
        """Initialize dashboard with plotting style."""
        plt.style.use(style)
        sns.set_palette("husl")
        self.colors = sns.color_palette("husl", 8)
    
    def plot_learning_curve(self, episode_data: List[Dict], 
                           save_path: str = "learning_curve.png"):
        """
        Plot student skill level progression over time.
        
        Args:
            episode_data: List of episode trajectories
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Student Learning Progress', fontsize=16, fontweight='bold')
        
        # Extract data
        steps = []
        skills = []
        engagements = []
        confusions = []
        rewards = []
        
        for episode in episode_data:
            for step_data in episode['trajectory']:
                steps.append(step_data['step'])
                state = step_data['state_before']
                skills.append(state['skill_level'])
                engagements.append(state['engagement'])
                confusions.append(state['confusion_level'])
                rewards.append(step_data['reward'])
        
        # Plot 1: Skill Level Over Time
        axes[0, 0].plot(steps, skills, color=self.colors[0], linewidth=2, alpha=0.7)
        axes[0, 0].set_xlabel('Learning Step')
        axes[0, 0].set_ylabel('Skill Level')
        axes[0, 0].set_title('Skill Progression')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0.95, color='green', linestyle='--', 
                          label='Mastery Threshold', alpha=0.5)
        axes[0, 0].legend()
        
        # Plot 2: Engagement Over Time
        axes[0, 1].plot(steps, engagements, color=self.colors[1], linewidth=2, alpha=0.7)
        axes[0, 1].set_xlabel('Learning Step')
        axes[0, 1].set_ylabel('Engagement Level')
        axes[0, 1].set_title('Engagement Dynamics')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0.5, color='orange', linestyle='--', 
                          label='Target Engagement', alpha=0.5)
        axes[0, 1].legend()
        
        # Plot 3: Confusion Level
        axes[1, 0].plot(steps, confusions, color=self.colors[2], linewidth=2, alpha=0.7)
        axes[1, 0].fill_between(steps, confusions, alpha=0.3, color=self.colors[2])
        axes[1, 0].set_xlabel('Learning Step')
        axes[1, 0].set_ylabel('Confusion Level')
        axes[1, 0].set_title('Confusion Tracking')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].axhline(y=0.6, color='red', linestyle='--', 
                          label='High Confusion', alpha=0.5)
        axes[1, 0].legend()
        
        # Plot 4: Cumulative Reward
        cumulative_rewards = np.cumsum(rewards)
        axes[1, 1].plot(steps, cumulative_rewards, color=self.colors[3], 
                       linewidth=2, alpha=0.7)
        axes[1, 1].set_xlabel('Learning Step')
        axes[1, 1].set_ylabel('Cumulative Reward')
        axes[1, 1].set_title('Learning Progress (Reward)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Learning curve saved to {save_path}")
        plt.close()
    
    def plot_state_heatmap(self, episode_data: List[Dict], 
                          save_path: str = "state_heatmap.png"):
        """
        Create heatmap of student states over episodes.
        
        Args:
            episode_data: List of episode trajectories
            save_path: Path to save figure
        """
        # Aggregate states
        states_matrix = []
        state_names = ['skill', 'engagement', 'motivation', 'self_efficacy', 
                      'fatigue', 'confusion']
        
        for episode in episode_data:
            if episode['trajectory']:
                # Get final state of episode
                final_state = episode['trajectory'][-1]['state_before']
                states_matrix.append([
                    final_state['skill_level'],
                    final_state['engagement'],
                    final_state['motivation'],
                    final_state['self_efficacy'],
                    final_state['fatigue'],
                    final_state['confusion_level']
                ])
        
        states_df = pd.DataFrame(states_matrix, columns=state_names)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(states_df.T, cmap='RdYlGn', center=0.5, 
                   cbar_kws={'label': 'State Value'}, 
                   xticklabels=[f"Ep{i+1}" for i in range(len(states_df))],
                   yticklabels=state_names, ax=ax)
        ax.set_title('Student State Evolution Across Episodes', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Episode Number')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"State heatmap saved to {save_path}")
        plt.close()
    
    def plot_action_distribution(self, episode_data: List[Dict], 
                                save_path: str = "action_distribution.png"):
        """
        Visualize distribution of teaching actions taken.
        
        Args:
            episode_data: List of episode trajectories
            save_path: Path to save figure
        """
        difficulties = []
        interaction_types = []
        feedback_types = []
        
        for episode in episode_data:
            for step_data in episode['trajectory']:
                action = step_data['action']
                difficulties.append(action['content_difficulty'])
                interaction_types.append(action['interaction_type'])
                feedback_types.append(action['feedback_type'])
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Teaching Action Distribution', fontsize=16, fontweight='bold')
        
        # Plot 1: Difficulty distribution
        axes[0].hist(difficulties, bins=20, color=self.colors[4], 
                    alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Content Difficulty')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Difficulty Levels')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Interaction type distribution
        interaction_counts = pd.Series(interaction_types).value_counts()
        axes[1].bar(interaction_counts.index, interaction_counts.values, 
                   color=self.colors[5], alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Interaction Type')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Interaction Types Used')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Feedback type distribution
        feedback_counts = pd.Series(feedback_types).value_counts()
        axes[2].bar(feedback_counts.index, feedback_counts.values, 
                   color=self.colors[6], alpha=0.7, edgecolor='black')
        axes[2].set_xlabel('Feedback Type')
        axes[2].set_ylabel('Frequency')
        axes[2].set_title('Feedback Types Used')
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Action distribution saved to {save_path}")
        plt.close()
    
    def generate_progress_report(self, episode_data: List[Dict], 
                                student_profile: str,
                                save_path: str = "progress_report.txt"):
        """
        Generate text-based progress report.
        
        Args:
            episode_data: List of episode trajectories
            student_profile: Student profile type
            save_path: Path to save report
        """
        report = []
        report.append("=" * 70)
        report.append("STUDENT LEARNING PROGRESS REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Student Profile: {student_profile.upper()}")
        report.append("")
        
        # Calculate statistics
        total_episodes = len(episode_data)
        total_steps = sum(len(ep['trajectory']) for ep in episode_data)
        
        # Initial and final states
        if episode_data:
            initial_skill = episode_data[0]['trajectory'][0]['state_before']['skill_level']
            final_skill = episode_data[-1]['final_state']['skill_level']
            skill_improvement = final_skill - initial_skill
            
            avg_engagement = np.mean([
                step['state_before']['engagement'] 
                for ep in episode_data 
                for step in ep['trajectory']
            ])
            
            avg_confusion = np.mean([
                step['state_before']['confusion_level'] 
                for ep in episode_data 
                for step in ep['trajectory']
            ])
            
            success_rates = [ep['final_metrics']['success_rate'] for ep in episode_data]
            avg_success_rate = np.mean(success_rates)
            
            total_rewards = [ep['final_metrics']['total_reward'] for ep in episode_data]
            avg_reward = np.mean(total_rewards)
        
        report.append("OVERVIEW")
        report.append("-" * 70)
        report.append(f"Total Episodes: {total_episodes}")
        report.append(f"Total Learning Steps: {total_steps}")
        report.append("")
        
        report.append("SKILL DEVELOPMENT")
        report.append("-" * 70)
        report.append(f"Initial Skill Level: {initial_skill:.3f}")
        report.append(f"Final Skill Level: {final_skill:.3f}")
        report.append(f"Skill Improvement: {skill_improvement:+.3f} ({skill_improvement/initial_skill*100:+.1f}%)")
        report.append("")
        
        report.append("ENGAGEMENT & MOTIVATION")
        report.append("-" * 70)
        report.append(f"Average Engagement: {avg_engagement:.3f}")
        report.append(f"Average Confusion: {avg_confusion:.3f}")
        report.append(f"Success Rate: {avg_success_rate:.1%}")
        report.append("")
        
        report.append("LEARNING OUTCOMES")
        report.append("-" * 70)
        report.append(f"Average Reward per Episode: {avg_reward:.2f}")
        report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 70)
        if final_skill < 0.5:
            report.append("• Focus on foundational concepts")
            report.append("• Increase scaffolding and hints")
        elif final_skill < 0.8:
            report.append("• Continue with current difficulty progression")
            report.append("• Introduce more challenging problems gradually")
        else:
            report.append("• Student approaching mastery")
            report.append("• Introduce advanced topics and applications")
        
        if avg_confusion > 0.4:
            report.append("• High confusion detected - provide more explanations")
        
        if avg_engagement < 0.5:
            report.append("• Engagement below target - vary interaction types")
        
        report.append("")
        report.append("=" * 70)
        
        # Save report
        report_text = '\n'.join(report)
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        print(f"Progress report saved to {save_path}")
        print("\n" + report_text)
        
        return report_text


# Example usage
if __name__ == "__main__":
    from student_simulator import StudentSimulator
    
    print("=" * 70)
    print("GENERATING VISUALIZATION AND PROGRESS REPORT")
    print("=" * 70)
    
    # Simulate some episodes
    episodes = []
    student = StudentSimulator(student_profile="average")
    
    for ep in range(5):
        student.reset()
        done = False
        
        actions = [
            {'content_difficulty': 0.3, 'interaction_type': 'explanation', 'feedback_type': 'detailed'},
            {'content_difficulty': 0.5, 'interaction_type': 'question', 'feedback_type': 'immediate'},
            {'content_difficulty': 0.5, 'interaction_type': 'practice', 'feedback_type': 'immediate'},
            {'content_difficulty': 0.6, 'interaction_type': 'hint', 'feedback_type': 'delayed'},
            {'content_difficulty': 0.7, 'interaction_type': 'practice', 'feedback_type': 'detailed'}
        ]
        
        for action in actions:
            if not done:
                state, reward, done, info = student.step(action)
        
        episodes.append({
            'trajectory': student.trajectory,
            'final_metrics': student.get_metrics(),
            'final_state': student.get_state()
        })
    
    # Create dashboard
    dashboard = LearningDashboard()
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    dashboard.plot_learning_curve(episodes)
    dashboard.plot_state_heatmap(episodes)
    dashboard.plot_action_distribution(episodes)
    
    # Generate progress report
    print("\nGenerating progress report...")
    dashboard.generate_progress_report(episodes, "average")
    
    print("\n" + "=" * 70)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("=" * 70)
