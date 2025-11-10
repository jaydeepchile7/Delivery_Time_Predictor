import streamlit as st
import pandas as pd
import pickle
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder

# Load model and encoders (if saved), or define a simple one
@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("xgb_delivery_model.json")
    return model

st.title("🚚 Delivery Time Prediction App")
st.write("Enter shipment details to predict delivery time (in hours):")

# Input fields
distance = st.number_input("Distance (KM)", min_value=1, step=1)
weight = st.number_input("Shipment Weight (KG)", min_value=1.0, step=0.5)
num_packages = st.number_input("Number of Packages", min_value=1, step=1)
vehicle = st.selectbox("Vehicle Type", ["Truck", "Mini Truck", "Van"])
service = st.selectbox("Service Type", ["Standard", "Express", "Economy"])
day = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
month = st.selectbox("Month", ["January","February","March","April","May","June","July","August","September","October","November","December"])
traffic = st.selectbox("Traffic Level", ["Low","Medium","High"])
weather = st.selectbox("Weather Condition", ["Clear","Rainy","Foggy"])
hub_hours = st.number_input("Hub Processing Hours", min_value=0.0, step=0.1)
num_stops = st.number_input("Number of Stops", min_value=0, step=1)

if st.button("Predict Delivery Time"):
    # Encode categorical variables manually (must match training)
    mapping = {
        "Vehicle_Type": {"Truck": 0, "Mini Truck": 1, "Van": 2},
        "Service_Type": {"Economy": 0, "Express": 1, "Standard": 2},
        "Day_of_Week": {"Monday": 0,"Tuesday": 1,"Wednesday": 2,"Thursday": 3,"Friday": 4,"Saturday": 5,"Sunday": 6},
        "Month": {"January": 1,"February": 2,"March": 3,"April": 4,"May": 5,"June": 6,"July": 7,"August": 8,"September": 9,"October": 10,"November": 11,"December": 12},
        "Traffic_Level": {"Low": 0,"Medium": 1,"High": 2},
        "Weather_Condition": {"Clear": 0,"Rainy": 1,"Foggy": 2}
    }

    df = pd.DataFrame([{
        "Distance_KM": distance,
        "Shipment_Weight_KG": weight,
        "Num_Packages": num_packages,
        "Vehicle_Type": mapping["Vehicle_Type"][vehicle],
        "Service_Type": mapping["Service_Type"][service],
        "Day_of_Week": mapping["Day_of_Week"][day],
        "Month": mapping["Month"][month],
        "Traffic_Level": mapping["Traffic_Level"][traffic],
        "Weather_Condition": mapping["Weather_Condition"][weather],
        "Hub_Processing_Hours": hub_hours,
        "Num_Stops": num_stops
    }])

    model = load_model()
    prediction = model.predict(df)[0]
    st.success(f"Predicted Delivery Time: {prediction:.2f} hours")

