import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt


# Load dataset
data = pd.read_csv("diabetes_prediction_dataset.csv")


# Load model
saved = pickle.load(
    open("diabetes_model.pkl","rb")
)

model = saved["model"]

gender_encoder = saved["gender_encoder"]

smoking_encoder = saved["smoking_encoder"]


st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)


st.title("🩺 Diabetes Prediction Dashboard")


menu = st.sidebar.selectbox(
    "Menu",
    [
        "Dashboard",
        "Visualization",
        "Prediction"
    ]
)


# ---------------- Dashboard ----------------

if menu == "Dashboard":

    st.header("Dataset Overview")


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Total Patients",
        len(data)
    )


    col2.metric(
        "Diabetes Patients",
        int(data["diabetes"].sum())
    )


    col3.metric(
        "Non Diabetes",
        int(len(data)-data["diabetes"].sum())
    )


    st.dataframe(
        data.head()
    )



# ---------------- Visualization ----------------

elif menu == "Visualization":

    st.header("Data Visualization")


    st.subheader(
        "Diabetes Distribution"
    )

    chart = data["diabetes"].value_counts()

    st.bar_chart(chart)


    st.subheader(
        "Age Distribution"
    )

    fig, ax = plt.subplots()

    ax.hist(
        data["age"],
        bins=20
    )

    st.pyplot(fig)


    st.subheader(
        "Blood Glucose Distribution"
    )

    fig, ax = plt.subplots()

    ax.hist(
        data["blood_glucose_level"],
        bins=20
    )

    st.pyplot(fig)



# ---------------- Prediction ----------------

elif menu == "Prediction":

    st.header(
        "Enter Patient Details"
    )


    gender = st.selectbox(
        "Gender",
        ["Male","Female","Other"]
    )


    age = st.number_input(
        "Age",
        min_value=1
    )


    hypertension = st.selectbox(
        "Hypertension",
        [0,1]
    )


    heart_disease = st.selectbox(
        "Heart Disease",
        [0,1]
    )


    smoking = st.selectbox(
        "Smoking History",
        [
            "never",
            "No Info",
            "current",
            "former",
            "ever",
            "not current"
        ]
    )


    bmi = st.number_input(
        "BMI"
    )


    hba1c = st.number_input(
        "HbA1c Level"
    )


    glucose = st.number_input(
        "Blood Glucose Level"
    )


    if st.button("Predict"):


        gender_value = gender_encoder.transform(
            [gender]
        )[0]


        smoking_value = smoking_encoder.transform(
            [smoking]
        )[0]


        input_data = [[
            gender_value,
            age,
            hypertension,
            heart_disease,
            smoking_value,
            bmi,
            hba1c,
            glucose
        ]]


        result = model.predict(
            input_data
        )


        probability = model.predict_proba(
            input_data
        )


        if result[0] == 1:

            st.error(
                "⚠️ Diabetes Risk Detected"
            )

            st.write(
                "Risk:",
                round(probability[0][1]*100,2),
                "%"
            )


        else:

            st.success(
                "✅ No Diabetes Risk Detected"
            )

            st.write(
                "Risk:",
                round(probability[0][0]*100,2),
                "%"
            )

#streamlit run app.py(to run dashboard)