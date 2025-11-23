import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from trust_complexity_chart import DeveloperTrustModel
from productivity_task import ProductivityModel
from skill_chart_more_controls import DeveloperSkillModel

st.set_page_config(page_title="Developer Cognitive Analysis Tool (DCAT)", layout="wide")
st.sidebar.image("logo.png", width=150)
st.title("Developer Cognitive Analysis Tool (DCAT)")
st.markdown("""
The **Developer Cognitive Analysis Tool (DCAT)** provides an interactive dashboard for
analyzing **AI usage patterns within an organization**. It simulates developer behavior, tracks how AI assistance influences trust, skill development,
and adoption rates, and visualizes how different levels of AI reliance affect productivity and
learning outcomes. DCAT helps teams and decision-makers understand the impact of AI tools on real-world workflows and
supports data-driven policy or training decisions inside the organization.
""")

# Select model
model_options = ["Developer Trust Model", "Productivity Model", "Skill/Deskilling Model"]
selected_model = st.sidebar.selectbox("Select Mesa Model", model_options)


# Common parameters
st.sidebar.header("Simulation Parameters")
N = st.sidebar.slider("Number of Agents", 5, 200, 50)
steps = st.sidebar.slider("Simulation Steps", 10, 300, 100)

extra_params = {}


# Model-specific parameters
if selected_model == "Developer Trust Model":
    extra_params["task_complexity"] = st.sidebar.slider("Task Complexity", 0.0, 1.0, 0.3)
    extra_params["ai_accuracy"] = st.sidebar.slider("AI Accuracy", 0.0, 1.0, 0.9)
    extra_params["transparency"] = st.sidebar.slider("Transparency", 0.0, 1.0, 0.5)
    extra_params["learning_rate"] = st.sidebar.slider("Learning Rate", 0.01, 1.0, 0.2)
elif selected_model == "Productivity Model":
    extra_params["task_complexity"] = st.sidebar.selectbox(
        "Task Complexity", options=["easy", "moderate", "complex"]
    )
elif selected_model == "Skill/Deskilling Model":
    extra_params["ai_usage"] = st.sidebar.slider("AI Usage", 0.0, 1.0, 0.3)


run_button = st.sidebar.button("Run Simulation")

if run_button:
    with st.spinner("Running simulation..."):
        if selected_model == "Developer Trust Model":
            model = DeveloperTrustModel(
                N=N,
                steps=steps,
                **extra_params
            )
            model.run_model()
            df = model.datacollector.get_model_vars_dataframe()
        elif selected_model == "Productivity Model":
            model = ProductivityModel(
                N=N,
                task_complexity=extra_params["task_complexity"]
            )
            for _ in range(steps):
                model.step()
            df = model.datacollector.get_model_vars_dataframe()

        elif selected_model == "Skill/Deskilling Model":
            model = DeveloperSkillModel(ai_usage=extra_params['ai_usage'],num_devs=N)
            for _ in range(steps):
                model.step()
            df = model.datacollector.get_model_vars_dataframe()
            alpha = model.alpha
            beta = model.beta

            # AI usage range
            u = np.linspace(0, 1, 200)

            # Expected skill variation Δ(u)
            delta_skill = alpha * (1 - u) - beta * (u ** 2)

            # Compute threshold analytically
            u_threshold = (-alpha + np.sqrt(alpha ** 2 + 4 * alpha * beta)) / (2 * beta)

    st.success("Simulation Complete!")

    # Display Charts
    if df is not None and not df.empty:
        if selected_model == "Skill/Deskilling Model":
            st.subheader(f"{selected_model} Results")
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(df["AverageSkill"], label="Average Skill", color="blue", linewidth=2)
            ax1.set_xlabel("Step")
            ax1.set_ylabel("Skill Level")
            ax1.set_title("Average Skill Levels Over Time")
            ax1.legend()
            ax1.grid(True)
            st.pyplot(fig1)

            labels = []
            st.subheader(f"{selected_model} Results")
            fig2, ax2 = plt.subplots(figsize=(10, 5))

            if "LowAI" in df.columns and pd.notna(df['LowAI'].iloc[0]):
                ax2.plot(df["LowAI"], label="Low AI Usage", linewidth=2)
                labels.append("Low AI Usage")

            if "MediumAI" in df.columns and pd.notna(df['MediumAI'].iloc[0]):
                ax2.plot(df["MediumAI"], label="Medium AI Usage", linewidth=2)
                labels.append("Medium AI Usage")

            if "HighAI" in df.columns and pd.notna(df['HighAI'].iloc[0]):
                ax2.plot(df["HighAI"], label="High AI Usage", linewidth=2)
                labels.append("High AI Usage")

            labels.append("Initial Skill")
            plt.axhline(y=50, color='gray', linestyle='--', label="Initial Skill")
            ax2.set_xlabel("Steps")
            ax2.set_ylabel("Skill Level")
            ax2.set_title("Skill Trajectories by AI Tool Usage Level")
            ax2.legend()
            ax2.grid(True)
            st.pyplot(fig2)

        elif selected_model == "Productivity Model":
            st.subheader(f"{selected_model} Results")
            fig, ax = plt.subplots(figsize=(10, 5))
            for col in df.columns:
                ax.plot(df[col], label=col)
            ax.set_xlabel("Steps")
            ax.set_ylabel("Productivity")
            ax.set_title(f"{selected_model} Over Time")
            ax.legend()
            st.pyplot(fig)
        else:
            st.subheader(f"{selected_model} Results")
            fig, ax = plt.subplots(figsize=(10, 5))
            for col in df.columns:
                ax.plot(df[col], label=col)
            ax.set_xlabel("Steps")
            ax.set_ylabel("Values")
            ax.set_title(f"{selected_model} Over Time")
            ax.legend()
            st.pyplot(fig)

        # Show raw data
        with st.expander("Show Raw Simulation Data"):
            st.dataframe(df, use_container_width=True)

        # Generate static charts for comparisons
        if selected_model == "Skill/Deskilling Model":
            st.subheader("Skill Variation Analysis (Static chart)")
            st.write("These charts are not based on side controls, they show generic comparisons "
                     "of skill variation over a range of AI usage with threshold values.")
            fig3, ax3 = plt.subplots(figsize=(10, 5))
            ax3.plot(u, delta_skill, linewidth=2, label="Skill Variation Δ(u)")
            ax3.axhline(0, color='gray', linestyle='--', label="Δ = 0")
            ax3.axvline(u_threshold, color='red', linestyle='--',
                        label=f"Threshold u* = {u_threshold:.2f}")
            ax3.set_title("Skill Variation vs AI Usage")
            ax3.set_xlabel("AI Usage (u)")
            ax3.set_ylabel("Skill Change per Step Δ(u)")
            ax3.grid(True)
            ax3.legend()
            st.pyplot(fig3)

        if selected_model == "Developer Trust Model":
            st.subheader("Trust Variation Analysis (Static charts)")
            st.write("These charts are not based on side controls, they "
                       "show generic comparisons for a range of task complexities and AI accuracies")

            complexities = [0.1, 0.3, 0.6, 0.9]
            results = []

            for c in complexities:
                model = DeveloperTrustModel(
                    task_complexity=c,
                    ai_accuracy=0.9,
                    transparency=0.6,
                    steps=100
                )
                model.run_model()

                df = model.datacollector.get_model_vars_dataframe()
                df["Complexity"] = c
                results.append(df)

            # Combine results
            all_results = pd.concat(results)


            # PLOT 1: Trust over time for each complexity
            st.markdown("#### Average Trust Over Time by Task Complexity")

            fig1, ax1 = plt.subplots(figsize=(10, 5))
            for c in complexities:
                subset = all_results[all_results["Complexity"] == c]
                ax1.plot(subset["AvgTrust"], label=f"Complexity={c}")

            ax1.set_xlabel("Steps")
            ax1.set_ylabel("Average Trust")
            ax1.set_title("Effect of Task Complexity on Developers' Trust in AI Tool")
            ax1.legend()
            ax1.grid(True)

            st.pyplot(fig1)


            # PLOT 2: Final Adoption Rate vs Complexity
            st.markdown("#### Final Adoption Rate by Task Complexity")

            final_vals = all_results.groupby("Complexity").tail(1)

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.plot(final_vals["Complexity"], final_vals["AdoptionRate"], marker='o')

            ax2.set_xlabel("Task Complexity")
            ax2.set_ylabel("Final Adoption Rate")
            ax2.set_title("Adoption vs. Task Complexity")
            ax2.grid(True)

            st.pyplot(fig2)

            st.subheader("Simulation: Effect of AI Accuracy on Trust")

            complexities = [0.1, 0.3, 0.6, 0.9]
            ai_accuracies = [0.3, 0.8, 0.9, 1.0]

            results = []

            # Run all simulations
            with st.spinner("Running simulations..."):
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

            # Plot: Average Trust Over Time (various AI accuracy)
            st.markdown("#### Average Trust Over Time for Different AI Accuracies")

            fig3, ax1 = plt.subplots(figsize=(10, 6))

            for acc in ai_accuracies:
                subset = all_results[all_results["AI_Accuracy"] == acc]
                avg_trust_over_time = subset.groupby("index")["AvgTrust"].mean()
                ax1.plot(avg_trust_over_time, label=f"AI Accuracy = {acc}")

            ax1.set_xlabel("Steps")
            ax1.set_ylabel("Average Trust")
            ax1.set_title("Effect of AI Accuracy on Average Trust Over Time")
            ax1.legend()
            ax1.grid(True)

            st.pyplot(fig3)

else:
    st.info("Adjust parameters in the sidebar and click **Run Simulation**")
