
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="HR Analytics",
    page_icon="💼",
    layout="wide"
)

# --------------------------------
# 2. Custom Design
# --------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #F7F9F6;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #263B30 !important;
}

p, label {
    color: #46564A;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: white;
    border-radius: 10px;
    border-color: #DCE5DA;
}

.stFormSubmitButton > button {
    background-color: #78947B;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}

.stFormSubmitButton > button:hover {
    background-color: #607C64;
    color: white;
}

hr {
    border-color: #E1E9DF;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# 3. Load Project Files
# --------------------------------

@st.cache_resource
def load_files():
    model = joblib.load("task4_outputs/best_model.joblib")
    preprocessor = joblib.load("task3_outputs/preprocessor.joblib")
    return model, preprocessor

@st.cache_data
def load_dataset():
    return pd.read_csv("cleaned_train.csv")

try:
    model, preprocessor = load_files()
    df = load_dataset()
except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()

# --------------------------------
# 4. Application Header
# --------------------------------

st.title("💼 HR Analytics")
st.header("Employee Job Change Prediction")

st.write(
    "This application predicts whether an employee "
    "is likely to look for a new job based on their information."
)

st.divider()

# --------------------------------
# 5. Employee Information Form
# --------------------------------

st.subheader("Employee Information")
st.write("Please enter the employee details below:")

with st.form("employee_form"):

    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox(
            "City",
            sorted(df["city"].dropna().astype(str).unique())
        )

        city_development_index = st.number_input(
            "City Development Index",
            min_value=0.0,
            max_value=1.0,
            value=float(df["city_development_index"].median()),
            step=0.01
        )

        gender = st.selectbox(
            "Gender",
            sorted(df["gender"].dropna().astype(str).unique())
        )

        relevent_experience = st.selectbox(
            "Relevant Experience",
            sorted(df["relevent_experience"].dropna().astype(str).unique())
        )

        enrolled_university = st.selectbox(
            "Enrolled University",
            sorted(df["enrolled_university"].dropna().astype(str).unique())
        )

        education_level = st.selectbox(
            "Education Level",
            sorted(df["education_level"].dropna().astype(str).unique())
        )

    with col2:
        major_discipline = st.selectbox(
            "Major Discipline",
            sorted(df["major_discipline"].dropna().astype(str).unique())
        )

        experience = st.selectbox(
            "Years of Experience",
            sorted(
                df["experience"].dropna().astype(str).unique(),
                key=lambda x: (x == "Unknown", x)
            )
        )

        company_size = st.selectbox(
            "Company Size",
            sorted(df["company_size"].dropna().astype(str).unique())
        )

        company_type = st.selectbox(
            "Company Type",
            sorted(df["company_type"].dropna().astype(str).unique())
        )

        training_hours = st.number_input(
            "Training Hours",
            min_value=0,
            max_value=10000,
            value=int(df["training_hours"].median()),
            step=1
        )

        last_new_job = st.selectbox(
            "Last New Job",
            sorted(df["last_new_job"].dropna().astype(str).unique())
        )

    submitted = st.form_submit_button(
        "Predict Job Change",
        use_container_width=True
    )

# --------------------------------
# 6. Prediction
# --------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "city": city,
        "city_development_index": city_development_index,
        "gender": gender,
        "relevent_experience": relevent_experience,
        "enrolled_university": enrolled_university,
        "education_level": education_level,
        "major_discipline": major_discipline,
        "experience": experience,
        "company_size": company_size,
        "company_type": company_type,
        "training_hours": training_hours,
        "last_new_job": last_new_job
    }])

    try:
        processed_data = preprocessor.transform(input_data)
        prediction = int(model.predict(processed_data)[0])

        probabilities = model.predict_proba(processed_data)[0]
        class_index = list(model.classes_).index(1)
        probability = probabilities[class_index] * 100

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Likely to look for a job change")
        else:
            st.info("Not likely to look for a job change")

        st.metric(
            "Probability of Job Change",
            f"{probability:.2f}%"
        )

        st.caption(
            "Note: This result is a machine learning prediction "
            "and does not guarantee the employee's actual decision."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# --------------------------------
# 7. Footer
# --------------------------------

st.divider()
st.caption("HR Analytics Project | Machine Learning")
