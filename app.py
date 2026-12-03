import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "model/volleyball_model.pkl"
RESULTS_PATH = "model/model_results.pkl"

st.set_page_config(
    page_title="Volleyball Match Predictor",
    page_icon="🏐",
    layout="wide",
)

st.title("🏐 AI-Based Volleyball Match Winner Prediction")
st.caption(
    "Machine-learning dashboard using historical volleyball statistics."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "The trained model was not found. "
        "Run `python train_model.py` first."
    )
    st.stop()

model = joblib.load(MODEL_PATH)
results = joblib.load(RESULTS_PATH)

st.info(
    "Enter statistics from matches played before the match you want to predict. "
    "The prediction is an estimate, not a guarantee."
)

left, right = st.columns(2)

with left:
    st.subheader("🏐 Team A")
    team_a = st.text_input("Team A Name", "Team A")
    a_attack = st.number_input("Attack Points", 0.0, 100.0, 42.0, 1.0)
    a_blocks = st.number_input("Blocks", 0.0, 30.0, 8.0, 1.0)
    a_aces = st.number_input("Aces", 0.0, 30.0, 5.0, 1.0)
    a_digs = st.number_input("Digs", 0.0, 100.0, 45.0, 1.0)
    a_errors = st.number_input("Errors", 0.0, 50.0, 12.0, 1.0)
    a_win_rate = st.number_input("Win Rate (%)", 0.0, 100.0, 72.0, 1.0)

with right:
    st.subheader("🏐 Team B")
    team_b = st.text_input("Team B Name", "Team B")
    b_attack = st.number_input("Attack Points", 0.0, 100.0, 38.0, 1.0)
    b_blocks = st.number_input("Blocks", 0.0, 30.0, 6.0, 1.0)
    b_aces = st.number_input("Aces", 0.0, 30.0, 3.0, 1.0)
    b_digs = st.number_input("Digs", 0.0, 100.0, 40.0, 1.0)
    b_errors = st.number_input("Errors", 0.0, 50.0, 16.0, 1.0)
    b_win_rate = st.number_input("Win Rate (%)", 0.0, 100.0, 65.0, 1.0)

if team_a.strip().lower() == team_b.strip().lower():
    st.warning("Please enter two different team names.")

if st.button("🏆 Predict Winner", type="primary", use_container_width=True):
    if team_a.strip().lower() == team_b.strip().lower():
        st.error("Team A and Team B must be different.")
        st.stop()

    input_data = pd.DataFrame([{
        "attack_difference": a_attack - b_attack,
        "block_difference": a_blocks - b_blocks,
        "ace_difference": a_aces - b_aces,
        "dig_difference": a_digs - b_digs,
        "error_difference": b_errors - a_errors,
        "win_rate_difference": a_win_rate - b_win_rate,
    }])

    prediction = int(model.predict(input_data)[0])
    probability_a = float(model.predict_proba(input_data)[0][1])
    probability_b = 1.0 - probability_a

    if prediction == 1:
        winner = team_a
    else:
        winner = team_b

    st.divider()
    st.subheader("🏆 Prediction Result")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(team_a, f"{probability_a * 100:.1f}%")
        st.progress(probability_a)

    with c2:
        st.metric(team_b, f"{probability_b * 100:.1f}%")
        st.progress(probability_b)

    st.success(f"🏆 Predicted Winner: {winner}")

    st.caption(
        "Probability is produced by the trained classification model. "
        "It should not be interpreted as certainty."
    )

st.divider()
st.subheader("🤖 Model Comparison")

display_results = results.copy()
for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    display_results[col] = (
        display_results[col] * 100
    ).round(2).astype(str) + "%"

st.dataframe(
    display_results,
    use_container_width=True,
    hide_index=True,
)

best_model_name = results.iloc[0]["Model"]
best_accuracy = results.iloc[0]["Accuracy"] * 100

st.write(
    f"**Best model:** {best_model_name} "
    f"with test accuracy of **{best_accuracy:.2f}%**."
)

st.warning(
    "The included CSV is a synthetic demonstration dataset created to make "
    "the project runnable. Replace it with real historical volleyball data "
    "before using the project for meaningful sports analysis."
)
