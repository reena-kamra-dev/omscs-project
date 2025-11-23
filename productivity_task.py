from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector
import matplotlib.pyplot as plt
import numpy as np


# Developer Agent
class DeveloperAgent(Agent):
    def __init__(self, unique_id, model, ai_reliance):
        super().__init__(unique_id, model)
        self.ai_reliance = ai_reliance
        self.productivity = 50
        self.max_prod = 100
        shock = np.random.normal(0, 0.01)
        self.productivity += shock

    def step(self):
        # Base productivity growth (depends on task complexity)
        complexity = self.model.task_complexity

        if complexity == "easy":
            base_growth = 0.04
            ai_multiplier = 0.8
        elif complexity == "moderate":
            base_growth = 0.03
            ai_multiplier = 1.0
        else:  # complex
            base_growth = 0.02
            ai_multiplier = 1.2

        # AI reliance boost
        if self.ai_reliance == "none":
            ai_boost = 0.0
        elif self.ai_reliance == "medium":
            ai_boost = 0.05 * ai_multiplier
        else:  # high AI reliance
            ai_boost = 0.10 * ai_multiplier

        # Total growth factor
        alpha = base_growth + ai_boost

        # Apply diminishing returns
        delta = alpha * (1 - self.productivity / self.max_prod)
        self.productivity += delta

        if self.productivity > self.max_prod:
            self.productivity = self.max_prod


# Productivity Model
class ProductivityModel(Model):
    def __init__(self, N=60, task_complexity="moderate", seed=None):
        super().__init__()
        if seed is not None:
            np.random.seed(seed)

        self.num_agents = N
        self.task_complexity = task_complexity
        self.schedule = RandomActivation(self)

        self.datacollector = DataCollector(
            model_reporters={
                "Avg Productivity (No AI)": lambda m: self.group_mean("none"),
                "Avg Productivity (Medium AI)": lambda m: self.group_mean("medium"),
                "Avg Productivity (High AI)": lambda m: self.group_mean("high"),
            }
        )

        reliance_levels = ["none", "medium", "high"]
        for i in range(self.num_agents):
            ai_reliance = reliance_levels[i % 3]
            agent = DeveloperAgent(i, self, ai_reliance)
            self.schedule.add(agent)

    def group_mean(self, level):
        agents = [a.productivity for a in self.schedule.agents if a.ai_reliance == level]
        return np.mean(agents) if agents else 0

    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()



# Run Simulation (Easy / Moderate / Complex)
def run_simulation(task_complexity):
    model = ProductivityModel(N=60, task_complexity=task_complexity)
    steps = 50
    for i in range(steps):
        model.step()
    results = model.datacollector.get_model_vars_dataframe()
    return results


# Run 3 Scenarios
easy_results = run_simulation("easy")
moderate_results = run_simulation("moderate")
complex_results = run_simulation("complex")


# Plot Results
plt.figure(figsize=(12, 8))

# Easy
plt.subplot(3, 1, 1)
plt.plot(easy_results)
plt.title("Task Complexity: Easy")
plt.ylabel("Productivity")

# Moderate
plt.subplot(3, 1, 2)
plt.plot(moderate_results)
plt.title("Task Complexity: Moderate")
plt.ylabel("Productivity")

# Complex
plt.subplot(3, 1, 3)
plt.plot(complex_results)
plt.title("Task Complexity: Complex")
plt.xlabel("Steps (Time)")
plt.ylabel("Productivity")

plt.tight_layout()
plt.show()
