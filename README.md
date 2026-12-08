# 🌱 Smart Crop Advisor

An explainable AI crop recommendation and farm economics web application built with **Flask**, **Random Forest (`scikit-learn`)**, **SHAP**, and **Open-Meteo Satellite & Climate APIs**.

🔗 **Live Demo:** https://smart-crop-advisor-nw6o.onrender.com/

## Key Features
* **User Accounts & Saved Field History (`SQLite3`):** Supports farmer sign-up/login via mobile number or Gmail (plus instant Guest mode) with automatic storage and one-click reloading of past soil tests, GPS coordinates, and revenue estimates.
* **Explainable ML Predictions (`SHAP TreeExplainer`):** Ranks the top 3 crops for given soil nutrients (`N`, `P`, `K`, `pH`) and climate conditions, displaying the exact feature drivers behind every recommendation.
* **Live Weather, GPS & Satellite Soil Moisture:** Auto-fills real-time temperature, humidity, 90-day historical rainfall, 7-day forecast alerts, and `0–7 cm` root-zone soil moisture via city search or mobile/desktop GPS.
* **2026–27 MSP & Mandi Revenue Estimator:** Calculates expected quintal yield and estimated gross return (`₹`) per acre across the top 3 crops.
* **Agronomic Advisory & Crop Rotation:** Flags NPK deficits or surpluses and recommends next-season legume/cereal rotation plans.
* **Multilingual & Print-Ready:** Supports **English**, **ಕನ್ನಡ (Kannada)**, and **हिन्दी (Hindi)** with one-click PDF report printing.

## Tech Stack
* **Backend & Database:** Python, Flask, SQLite3, Werkzeug Security, Gunicorn
* **Machine Learning:** Scikit-learn (Random Forest), SHAP, Pandas, NumPy, Joblib
* **APIs & Frontend:** Open-Meteo Geocoding/Forecast/Archive APIs, HTML5, CSS3, Vanilla JavaScript
