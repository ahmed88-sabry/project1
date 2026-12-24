
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="HR Analytics - Job Change Prediction",
    page_icon="💼",
    layout="wide"
)

# Load trained model and preprocessor
MODEL_PATH = "task4_outputs/best_model.joblib"
PREPROCESSOR_PATH = "task3_outputs/preprocessor.joblib"

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Load dataset to get the available input options
df = pd.read_csv("cleaned_train.csv")

# Application title
st.title("💼 HR Analytics - Job Change Prediction")

st.write(
    "This application predicts whether an employee "
    "is likely to look for a new job based on their information."
)

st.divider()

st.subheader("Employee Information")

st.write("Please enter the employee details below:")


col1, col2 = st.columns(2)


import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="HR Analytics - Job Change Prediction",
    page_icon="💼",
    layout="wide"
)

# --------------------------------
# 2. Load Model and Preprocessor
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
# 3. Application Title
# --------------------------------

st.title("💼 HR Analytics")
st.header("Employee Job Change Prediction")

st.write(
    "This application predicts whether an employee "
    "is likely to look for a new job based on their information."
)

st.divider()


# --------------------------------
# 4. Input Form
# --------------------------------

st.subheader("Enter Employee Information")

st.write("Please fill in the employee details:")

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
# 5. Prediction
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

        # Apply the same preprocessing used during training
        processed_data = preprocessor.transform(input_data)

        # Predict the result
        prediction = int(model.predict(processed_data)[0])

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:

            st.success(
                "Likely to look for a job change"
            )

        else:

            st.info(
                "Not likely to look for a job change"
            )

        # Display prediction probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(processed_data)[0]

            class_index = list(model.classes_).index(1)

            probability = probabilities[class_index] * 100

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
# 6. Footer
# --------------------------------

st.divider()

st.caption("HR Analytics Project | Machine Learning")
