# Install mesa if needed
# !pip install mesa matplotlib

import numpy as np
import matplotlib.pyplot as plt
from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector

import pandas as pd

# --- Developer Agent ---
class Developer(Agent):
    def __init__(self, unique_id, model, skill, ai_usage):
        super().__init__(unique_id, model)
        self.skill = skill
        self.ai_usage = ai_usage
        self.learning_ability = np.random.uniform(0.7, 1.3)

    def step(self):
        alpha = self.model.alpha
        beta = self.model.beta
        gamma = self.model.gamma

        # Random learning noise
        noise = np.random.normal(0, gamma)

        # Pick a task from Excel DB
        task = self.model.assign_task()
        difficulty = task["difficulty"]

        # Difficulty scaling
        diff_map = {"easy": 1.2, "medium": 1.0, "hard": 0.8}
        diff_factor = diff_map.get(difficulty, 1.0)

        # Update skill based on AI usage
        delta = diff_factor * self.learning_ability *(alpha * (1 - self.ai_usage) - beta * (self.ai_usage ** 2)) + noise
        self.skill += delta
        self.skill = np.clip(self.skill, 0, 100)


# --- Simulation Model ---
class DeveloperSkillModel(Model):
    def __init__(self, ai_usage=0.5, num_devs=50, alpha=0.5, beta=0.7, gamma=0.3):
        self.num_devs = num_devs
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        tasks_df = pd.read_csv("leetcode_problems.csv")
        tasks_df["difficulty"] = tasks_df["difficulty"].str.lower()
        # Choose only the important columns
        important_cols = ["difficulty", "title", "stats"]
        df_filtered = tasks_df[important_cols]

        self.tasks_db = df_filtered.to_dict("records")

        self.schedule = RandomActivation(self)
        self.datacollector = DataCollector(
            model_reporters={
                "AverageSkill": lambda m: np.mean([a.skill for a in m.schedule.agents]),
                "LowAI": lambda m: np.mean([a.skill for a in m.schedule.agents if a.ai_usage < 0.3]),
                "MediumAI": lambda m: np.mean([a.skill for a in m.schedule.agents if 0.3 <= a.ai_usage < 0.7]),
                "HighAI": lambda m: np.mean([a.skill for a in m.schedule.agents if a.ai_usage >= 0.7])
            }
        )

        # Create agents
        for i in range(self.num_devs):
            skill = 50
            dev = Developer(i, self, skill, ai_usage)
            self.schedule.add(dev)

        self.running = True
        self.datacollector.collect(self)

    def assign_task(self):
        return self.tasks_db[np.random.randint(len(self.tasks_db))]

    def step(self):
        self.schedule.step()
        self.datacollector.collect(self)


# --- Run the simulation ---
tasks_df = pd.read_csv("leetcode_problems.csv")
tasks_df["difficulty"] = tasks_df["difficulty"].str.lower()
# Choose only the important columns
important_cols = ["difficulty", "title", "stats"]
df_filtered = tasks_df[important_cols]

tasks_db = tasks_df.to_dict("records")



model = DeveloperSkillModel(num_devs=50)
steps = 100
for i in range(steps):
    model.step()

results = model.datacollector.get_model_vars_dataframe()


# --- Visualization with Matplotlib ---
plt.figure(figsize=(10, 6))
plt.plot(results["AverageSkill"], label="Average Skill", linewidth=2)
plt.title("Average Skill of 50 Developers Over Time")
plt.xlabel("Step")
plt.ylabel("Skill Level")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(results["LowAI"], label="Low AI Usage")
plt.plot(results["MediumAI"], label="Medium AI Usage")
plt.plot(results["HighAI"], label="High AI Usage")
plt.axhline(y=50, color='gray', linestyle='--', label="Initial Skill")  # optional baseline
plt.title("Skill Trajectories by AI Tool Usage Level")
plt.xlabel("Step")
plt.ylabel("Average Skill")
plt.legend()
plt.grid(True)
plt.show()


# Use your model's alpha and beta
alpha = model.alpha
beta = model.beta

# AI usage range from 0 to 1
u = np.linspace(0, 1, 200)

# Expected skill variation (ignoring noise + difficulty)
# Δskill = α(1 - u) – βu²
delta_skill = alpha * (1 - u) - beta * (u**2)

# Compute threshold analytically
u_threshold = (-alpha + np.sqrt(alpha**2 + 4*alpha*beta)) / (2*beta)

# Plot
plt.figure(figsize=(10, 6))
plt.plot(u, delta_skill, linewidth=2, label="Skill Variation Δ(u)")

# Zero-skill-change line
plt.axhline(0, color='gray', linestyle='--', label="Δ = 0")

# Threshold line
plt.axvline(u_threshold, color='red', linestyle='--',
            label=f"Threshold u* = {u_threshold:.2f}")

plt.title("Skill Variation vs AI Usage")
plt.xlabel("AI Usage (u)")
plt.ylabel("Skill Change per Step Δ(u)")
plt.grid(True)
plt.legend()
plt.show()

