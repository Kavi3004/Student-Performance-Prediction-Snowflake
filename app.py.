
import streamlit as st
import pandas as pd
from snowflake.snowpark import Session
from snowflake.ml.registry import Registry

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write("Enter student details to predict the expected exam score.")

@st.cache_resource
def get_model():
    config = dict(st.secrets["snowflake"])
    session = Session.builder.configs(config).create()

    registry = Registry(
        session=session,
        database_name="STUDENT_ML_DB",
        schema_name="PUBLIC"
    )

    model = registry.get_model(
        "STUDENT_PERFORMANCE_MODEL"
    ).version("V1")

    return model

with st.form("student_form"):
    st.subheader("Student Details")

    c1, c2 = st.columns(2)

    with c1:
        hours = st.number_input("Hours Studied", 0, 24, 5)
        attendance = st.number_input("Attendance (%)", 0, 100, 80)
        sleep = st.number_input("Sleep Hours", 0, 24, 7)
        previous = st.number_input("Previous Scores", 0, 100, 70)
        tutoring = st.number_input("Tutoring Sessions", 0, 20, 1)
        activity = st.number_input("Physical Activity", 0, 20, 3)

    with c2:
        parental = st.selectbox("Parental Involvement", ["Low", "Medium", "High"])
        resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"])
        extra = st.selectbox("Extracurricular Activities", ["Yes", "No"])
        motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"])
        internet = st.selectbox("Internet Access", ["Yes", "No"])
        income = st.selectbox("Family Income", ["Low", "Medium", "High"])
        teacher = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])

    school = st.selectbox("School Type", ["Public", "Private"])
    peer = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"])
    disability = st.selectbox("Learning Disabilities", ["Yes", "No"])
    education = st.selectbox(
        "Parental Education Level",
        ["High School", "College", "Postgraduate"]
    )
    distance = st.selectbox(
        "Distance from Home",
        ["Near", "Moderate", "Far"]
    )
    gender = st.selectbox("Gender", ["Male", "Female"])

    submitted = st.form_submit_button("Predict Exam Score")

if submitted:
    row = {
        "HOURS_STUDIED": hours,
        "ATTENDANCE": attendance,
        "SLEEP_HOURS": sleep,
        "PREVIOUS_SCORES": previous,
        "TUTORING_SESSIONS": tutoring,
        "PHYSICAL_ACTIVITY": activity,
        "PARENTAL_INVOLVEMENT": parental,
        "ACCESS_TO_RESOURCES": resources,
        "EXTRACURRICULAR_ACTIVITIES": extra,
        "MOTIVATION_LEVEL": motivation,
        "INTERNET_ACCESS": internet,
        "FAMILY_INCOME": income,
        "TEACHER_QUALITY": teacher,
        "SCHOOL_TYPE": school,
        "PEER_INFLUENCE": peer,
        "LEARNING_DISABILITIES": disability,
        "PARENTAL_EDUCATION_LEVEL": education,
        "DISTANCE_FROM_HOME": distance,
        "GENDER": gender
    }

    try:
        with st.spinner("Predicting exam score..."):
            model = get_model()
            input_df = pd.DataFrame([row])
            result = model.run(
                input_df,
                function_name="predict"
            ).to_pandas()

            score = float(result.iloc[0, 0])

        st.success("Prediction completed!")
        st.metric("Predicted Exam Score", f"{score:.2f}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
