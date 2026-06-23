from sklearn.preprocessing import LabelEncoder
import streamlit as st
import pickle
import numpy as np

st.title("Salary prediction")

model = pickle.load(open('model.pkl', 'rb'))

# separate encoders for each categorical column
job_enc = LabelEncoder()
ind_enc = LabelEncoder()
loc_enc = LabelEncoder()
remote_enc = LabelEncoder()

# INPUTS
job = st.text_input("Job Title")
year = st.number_input("Experience Years", min_value=0)
industry = st.text_input("Industry")
remote = st.text_input("Remote Work")
location = st.text_input("Location")

job_encoded = None

if job:
    try:
        job_encoded = job_enc.fit_transform([job])[0]
        industry_encoded = ind_enc.fit_transform([industry])[0]
        location_encoded = loc_enc.fit_transform([location])[0]
        remote_encoded = remote_enc.fit_transform([remote])[0]
    except ValueError:
        st.error("Invalid input")


# PREDICT
if st.button("Predict Salary"):

    if job_encoded is None:
        st.error("Please fill all fields")
    else:
        input_data = np.array([[
            job_encoded,
            year,
            industry_encoded,
            remote_encoded,
            location_encoded
        ]])

        prediction = model.predict(input_data)

        st.success(f"Predicted Salary: ₹ {prediction[0]:,.2f}")