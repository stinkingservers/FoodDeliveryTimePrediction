import streamlit as st
import pandas as pd
import numpy as np
import joblib
from geopy.distance import geodesic
from datetime import datetime

model = joblib.load("delivery_model.pkl")

scaler = joblib.load("scaler.pkl")

feature_names = joblib.load("feature_names.pkl")

st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🍔",
    layout="wide"
)

st.title("🍔 Food Delivery Time Prediction")

st.write(
    """
    Predict food delivery time using an XGBoost machine learning model.
    """
)

st.header("Input Features")

# ---------- Basic Information ----------
age = st.number_input(
    "Delivery Person Age",
    min_value=15,
    max_value=50,
    value=30
)

rating = st.number_input(
    "Delivery Person Rating",
    min_value=1.0,
    max_value=5.0,
    value=4.5
)

vehicle_condition = st.number_input(
    "Vehicle Condition",
    min_value=0,
    max_value=2,
    value=1
)

multiple_deliveries = st.number_input(
    "Multiple Deliveries",
    min_value=0,
    max_value=3,
    value=0
)

# ---------- Coordinates ----------
st.subheader("Restaurant Coordinates")

restaurant_lat = st.number_input(
    "Restaurant Latitude",
    value=12.972793
)

restaurant_long = st.number_input(
    "Restaurant Longitude",
    value=80.249982
)

st.subheader("Delivery Coordinates")

delivery_lat = st.number_input(
    "Delivery Latitude",
    value=13.012793
)

delivery_long = st.number_input(
    "Delivery Longitude",
    value=80.289982
)

# ---------- Categorical Inputs ----------
weather = st.selectbox(
    "Weather",
    [
        "Cloudy",
        "Fog",
        "Sandstorms",
        "Stormy",
        "Sunny",
        "Windy"
    ]
)

traffic = st.selectbox(
    "Road Traffic Density",
    [
        "High",
        "Jam",
        "Low",
        "Medium"
    ]
)

order_type = st.selectbox(
    "Type of Order",
    [
        "Buffet",
        "Drinks",
        "Meal",
        "Snack"
    ]
)

vehicle_type = st.selectbox(
    "Vehicle Type",
    [
        "bicycle",
        "electric_scooter",
        "motorcycle",
        "scooter"
    ]
)

festival = st.selectbox(
    "Festival",
    [
        "No",
        "Yes"
    ]
)

city = st.selectbox(
    "City",
    [
        "Metropolitian",
        "Semi-Urban",
        "Urban"
    ]
)

city_code = st.selectbox(
    "City Code",
    list(range(22))
)

# ---------- Date ----------
order_date = st.date_input(
    "Order Date"
)

# ---------- Time ----------
order_time = st.time_input(
    "Order Time"
)

pickup_time = st.time_input(
    "Pickup Time"
)

if st.button("Predict Delivery Time"):   
  distance = round(
  geodesic(
  (restaurant_lat, restaurant_long),
  (delivery_lat, delivery_long)
   ).km
   )
   # Combine order date and times
  order_datetime = datetime.combine(order_date, order_time)
  pickup_datetime = datetime.combine(order_date, pickup_time)
   # Handle next-day pickup
  if pickup_datetime < order_datetime:
     pickup_datetime += pd.Timedelta(days=1)
   # Preparation time in minutes
  order_prepare_time = (
  pickup_datetime - order_datetime
  ).total_seconds() / 60
   # Date features
  day = order_date.day
  month = order_date.month
  quarter = (month - 1) // 3 + 1
  year = order_date.year
  day_of_week = order_date.weekday()
  is_month_start = int(day == 1)
  is_month_end = int(
  day == pd.Timestamp(order_date).days_in_month
  )
  is_quarter_start = int(month in [1, 4, 7, 10] and day == 1)
  is_quarter_end = int(
  month in [3, 6, 9, 12]
  and day == pd.Timestamp(order_date).days_in_month
  )
  is_year_start = int(month == 1 and day == 1)
  is_year_end = int(month == 12 and day == 31)
  is_weekend = int(day_of_week >= 5)
  st.success("Features calculated successfully!")
  st.write("Distance:", distance)
  st.write("Preparation time:", order_prepare_time)
  weather_map = {
    "Cloudy": 0,
    "Fog": 1,
    "Sandstorms": 2,
    "Stormy": 3,
    "Sunny": 4,
    "Windy": 5
  }

  traffic_map = {
    "High": 0,
    "Jam": 1,
    "Low": 2,
    "Medium": 3
  }

  order_type_map = {
    "Buffet": 0,
    "Drinks": 1,
    "Meal": 2,
    "Snack": 3
  }

  vehicle_type_map = {
    "bicycle": 0,
    "electric_scooter": 1,
    "motorcycle": 2,
    "scooter": 3
  }

  festival_map = {
    "No": 0,
    "Yes": 1
  }

  city_map = {
    "Metropolitian": 0,
    "Semi-Urban": 1,
    "Urban": 2
  }
  weather = weather_map[weather]
  traffic = traffic_map[traffic]
  order_type = order_type_map[order_type]
  vehicle_type = vehicle_type_map[vehicle_type]
  festival = festival_map[festival]
  city = city_map[city]  
 
  input_data = pd.DataFrame([[
    age,
    rating,
    restaurant_lat,
    restaurant_long,
    delivery_lat,
    delivery_long,
    weather,
    traffic,
    vehicle_condition,
    order_type,
    vehicle_type,
    multiple_deliveries,
    festival,
    city,
    city_code,
    day,
    month,
    quarter,
    year,
    day_of_week,
    is_month_start,
    is_month_end,
    is_quarter_start,
    is_quarter_end,
    is_year_start,
    is_year_end,
    is_weekend,
    order_prepare_time,
    distance
    ]], columns=feature_names)
  input_scaled = scaler.transform(input_data)
  prediction = model.predict(input_scaled)
  st.success(
    f"🚴 Estimated Delivery Time: {prediction[0]:.0f} minutes"
  )