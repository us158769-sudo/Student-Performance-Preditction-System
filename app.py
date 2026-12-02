
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# Project heading
st.title("🎓 Student Performance Prediction System")
st.write("Predict student marks using Machine Learning.")
st.divider()

# Generate sample dataset
np.random.seed(42)

data = pd.DataFrame({
    "study_hours": np.random.uniform(1, 10, 200),
    "attendance": np.random.uniform(40, 100, 200),
    "previous_marks": np.random.uniform(20, 100, 200),
    "sleep_hours": np.random.uniform(4, 10, 200)
})

# Generate target marks
data["marks"] = (
    2.5 * data["study_hours"]
    + 0.15 * data["attendance"]
    + 0.45 * data["previous_marks"]
    + 1.5 * data["sleep_hours"]
    + np.random.normal(0, 5, 200)
)

data["marks"] = data["marks"].clip(0, 100)

# Prepare input and output
X = data.drop("marks", axis=1)
y = data["marks"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Machine Learning model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
accuracy = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

# Show model information
st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)
col1.metric("R² Score", f"{accuracy:.2%}")
col2.metric("Mean Absolute Error", f"{mae:.2f} marks")

st.divider()

# Student input form
st.subheader("Enter Student Details")

study_hours = st.slider("Daily Study Hours", 0.0, 12.0, 5.0)
attendance = st.slider("Attendance (%)", 0, 100, 80)
previous_marks = st.slider("Previous Exam Marks", 0, 100, 70)
sleep_hours = st.slider("Daily Sleep Hours", 0.0, 12.0, 7.0)

# Prediction button
if st.button("Predict Student Marks", type="primary"):

    input_data = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "sleep_hours": sleep_hours
    }])

    result = model.predict(input_data)[0]
    result = np.clip(result, 0, 100)

    st.success(f"Predicted Marks: {result:.2f} / 100")

    if result >= 75:
        st.write("Performance: Excellent 🌟")
    elif result >= 50:
        st.write("Performance: Good 👍")
    else:
        st.write("Performance: Needs Improvement 📚")

    st.subheader("📚 Personalized Study Suggestions")

    if study_hours < 4:
        st.info("Try studying for at least 4-5 hours daily.")

    if attendance < 75:
        st.info("Improve your attendance to at least 75%.")

    if previous_marks < 50:
        st.info("Practice previous question papers regularly.")

    if sleep_hours < 6:
        st.info("Maintain a healthy sleep schedule.")

    if (study_hours >= 4 and attendance >= 75
            and previous_marks >= 50 and sleep_hours >= 6):
        st.success("Great! Maintain your current study routine.")


    # Download Student Prediction Report
    st.subheader("📥 Download Your Report")

    if result >= 75:
        performance = "Excellent"
    elif result >= 50:
        performance = "Good"
    else:
        performance = "Needs Improvement"

    report = pd.DataFrame([{
        "Study Hours": study_hours,
        "Attendance": attendance,
        "Previous Marks": previous_marks,
        "Sleep Hours": sleep_hours,
        "Predicted Marks": round(result, 2),
        "Performance": performance
    }])

    csv_file = report.to_csv(index=False)

    st.download_button(
        label="Download Prediction Report",
        data=csv_file,
        file_name="Student_Performance_Report.csv",
        mime="text/csv"
    )

st.divider()

# Graphical Analysis
st.divider()
st.subheader("📊 Student Performance Analysis")

chart_data = pd.DataFrame({
    "Study Hours": data["study_hours"],
    "Marks": data["marks"]
})

st.write("Relationship between Study Hours and Marks")
st.scatter_chart(
    chart_data,
    x="Study Hours",
    y="Marks"
)

st.write("Average Marks based on Study Hours")

average_marks = (
    data.assign(
        Study_Group=pd.cut(
            data["study_hours"],
            bins=[0, 3, 6, 9, 12],
            labels=["1-3 Hours", "3-6 Hours", "6-9 Hours", "9-12 Hours"]
        )
    )
    .groupby("Study_Group", observed=True)["marks"]
    .mean()
)

st.bar_chart(average_marks)

st.caption(
    "Developed using Python, Pandas, NumPy, "
    "Scikit-learn and Streamlit."
)
