# developer_trust_model.py
from mesa import Model, Agent
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class DeveloperAgent(Agent):
    def __init__(self, unique_id, model, expertise, prior_trust, risk_aversion, social_influence):
        super().__init__(unique_id, model)
        self.expertise = expertise                # 0–1
        self.trust = prior_trust                  # 0–1
        self.risk_aversion = risk_aversion        # 0–1
        self.social_influence = social_influence  # 0–1
        self.last_outcome = None                  # success/fail
        self.consulted = False

    def step(self):
        # Get environment settings
        complexity = self.model.task_complexity
        transparency = self.model.transparency
        base_acc = self.model.ai_accuracy
        alpha = self.model.learning_rate

        # Decide whether to use AI
        expected_utility = self.trust * (1 - self.risk_aversion)
        use_ai = np.random.rand() < expected_utility

        self.consulted = use_ai
        if use_ai:
            # AI correctness decreases with complexity
            prob_correct = base_acc * (1 - 0.6 * complexity)
            ai_correct = np.random.rand() < prob_correct

            # Developer acceptance decision depends on expertise and transparency
            # Higher expertise -> better detection of wrong answers
            detection_prob = self.expertise * (0.5 + 0.5 * transparency)

            if not ai_correct and np.random.rand() < detection_prob:
                accepted = False
            else:
                accepted = ai_correct

            success = accepted
        else:
            # Manual completion success depends on expertise
            success = np.random.rand() < (0.6 + 0.4 * self.expertise)

        self.last_outcome = success

        # Update trust based on outcome (reinforcement rule)
        outcome_score = 1 if success else 0
        self.trust = (1 - alpha) * self.trust + alpha * outcome_score

        # Social influence: adjust toward mean trust
        if np.random.rand() < self.social_influence:
            mean_trust = np.mean([a.trust for a in self.model.schedule.agents])
            self.trust += 0.1 * (mean_trust - self.trust)

class DeveloperTrustModel(Model):
    def __init__(self, N=50, task_complexity=0.3, ai_accuracy=0.9, transparency=0.5,
                 learning_rate=0.2, steps=100):
        self.num_agents = N
        self.task_complexity = task_complexity
        self.ai_accuracy = ai_accuracy
        self.transparency = transparency
        self.learning_rate = learning_rate
        self.schedule = RandomActivation(self)
        self.running = True
        self.steps = steps

        # Create agents
        for i in range(self.num_agents):
            expertise = np.random.beta(2, 2)             # mix of novices & experts
            prior_trust = np.random.uniform(0.4, 0.7)
            risk_aversion = np.random.uniform(0, 0.8)
            social_influence = np.random.uniform(0, 0.5)
            agent = DeveloperAgent(i, self, expertise, prior_trust, risk_aversion, social_influence)
            self.schedule.add(agent)

        # Data collector
        self.datacollector = DataCollector(
            model_reporters={
                "AvgTrust": lambda m: np.mean([a.trust for a in m.schedule.agents]),
                "AdoptionRate": lambda m: np.mean([a.consulted for a in m.schedule.agents]),
                "SuccessRate": lambda m: np.mean([a.last_outcome for a in m.schedule.agents if a.last_outcome is not None]),
            }
        )

    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()

    def run_model(self):
        for i in range(self.steps):
            self.step()


# RUN EXPERIMENT
if __name__ == "__main__":
    complexities = [0.1, 0.3, 0.6, 0.9]
    results = []

    for c in complexities:
        print(f"Running complexity={c}")
        model = DeveloperTrustModel(task_complexity=c, ai_accuracy=0.9, transparency=0.6, steps=100)
        model.run_model()
        df = model.datacollector.get_model_vars_dataframe()
        df["Complexity"] = c
        results.append(df)

    all_results = pd.concat(results)

    # Plot trust over time
    plt.figure(figsize=(10, 5))
    for c in complexities:
        subset = all_results[all_results["Complexity"] == c]
        plt.plot(subset["AvgTrust"], label=f"Complexity={c}")
    plt.xlabel("Step")
    plt.ylabel("Average Trust")
    plt.legend()
    plt.title("Effect of Task Complexity on Developers' Trust in AI Tool")
    plt.show()

    # Plot adoption rate vs complexity (final step)
    final_vals = all_results.groupby("Complexity").tail(1)
    plt.figure(figsize=(6,4))
    plt.plot(final_vals["Complexity"], final_vals["AdoptionRate"], marker='o')
    plt.xlabel("Task Complexity")
    plt.ylabel("Final Adoption Rate")
    plt.title("Adoption vs. Task Complexity")
    plt.show()



    # AI Accuracy vs Task Complexity
    complexities = [0.1, 0.3, 0.6, 0.9]
    ai_accuracies = [0.3, 0.8, 0.9, 1.0]
    results = []

    for c in complexities:
        for acc in ai_accuracies:
            model = DeveloperTrustModel(
                task_complexity=c,
                ai_accuracy=acc,
                transparency=0.6,
                steps=100
            )
            model.run_model()
            df = model.datacollector.get_model_vars_dataframe().reset_index()
            df["Complexity"] = c
            df["AI_Accuracy"] = acc
            results.append(df)

    all_results = pd.concat(results)

    # Plot Average Trust Over Time for different AI accuracies
    plt.figure(figsize=(10, 6))
    for acc in ai_accuracies:
        subset = all_results[all_results["AI_Accuracy"] == acc]
        avg_trust_over_time = subset.groupby("index")["AvgTrust"].mean()  # use 'index' as Step
        plt.plot(avg_trust_over_time, label=f"AI Accuracy={acc}")
    plt.xlabel("Step")
    plt.ylabel("Average Trust")
    plt.title("Effect of AI Accuracy on Average Trust Over Time")
    plt.legend()
    plt.show()
