from datetime import date, datetime, timedelta
import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
import requests
import shap
from flask import Flask, jsonify, redirect, render_template_string, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "smart-crop-advisor-secret-key-2026")

DB_PATH = "users.db"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                contact TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                location TEXT,
                n_val REAL,
                p_val REAL,
                k_val REAL,
                ph_val REAL,
                temp_val REAL,
                hum_val REAL,
                rain_val REAL,
                acres REAL,
                top_crop TEXT,
                confidence REAL,
                gross_inr TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)


init_db()

# Load trained Random Forest model & initialize SHAP explainer
model = joblib.load("my_crop_model.pkl")
explainer = shap.TreeExplainer(model)

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Agronomic & Economic Knowledge Base (2026-27 Indian MSP / Mandi Benchmarks + Ideal NPK + Crop Rotation)
CROP_GUIDE = {
    "rice": {
        "season": "Kharif (Jun–Oct)", "N": (70, 100), "P": (35, 60), "K": (35, 45),
        "yield_qtl": 22.0, "price_qtl": 2441, "price_tag": "MSP 2026-27",
        "rotation": "Chickpea (Chana) or Lentil (Masur) in Rabi to restore depleted soil Nitrogen."
    },
    "maize": {
        "season": "Kharif / Rabi", "N": (60, 100), "P": (35, 60), "K": (15, 25),
        "yield_qtl": 20.0, "price_qtl": 2410, "price_tag": "MSP 2026-27",
        "rotation": "Mungbean or Blackgram to replenish organic Nitrogen after heavy Maize feeding."
    },
    "chickpea": {
        "season": "Rabi (Oct–Mar)", "N": (20, 60), "P": (55, 80), "K": (75, 85),
        "yield_qtl": 8.5, "price_qtl": 5958, "price_tag": "MSP 2027-28",
        "rotation": "Maize or Cotton in Kharif—Chickpea leaves behind 30–40 kg/ha of fixed Nitrogen."
    },
    "kidneybeans": {
        "season": "Kharif (Jun–Oct)", "N": (10, 40), "P": (55, 80), "K": (15, 25),
        "yield_qtl": 7.5, "price_qtl": 6800, "price_tag": "Mandi Avg",
        "rotation": "Cereal crop (Maize or Rice) to utilize the Nitrogen fixed by Rajma roots."
    },
    "pigeonpeas": {
        "season": "Kharif (Jun–Nov)", "N": (10, 40), "P": (55, 80), "K": (15, 25),
        "yield_qtl": 8.0, "price_qtl": 8450, "price_tag": "MSP 2026-27",
        "rotation": "Cotton or Maize—deep Tur roots break hardpan soil and enrich topsoil."
    },
    "mothbeans": {
        "season": "Kharif (Jul–Oct)", "N": (10, 40), "P": (35, 60), "K": (15, 25),
        "yield_qtl": 5.0, "price_qtl": 6400, "price_tag": "Mandi Avg",
        "rotation": "Chickpea or Mustard in Rabi to conserve dryland soil moisture."
    },
    "mungbean": {
        "season": "Kharif / Zaid", "N": (10, 40), "P": (35, 60), "K": (15, 25),
        "yield_qtl": 5.5, "price_qtl": 8780, "price_tag": "MSP 2026-27",
        "rotation": "Rice or Maize—short-duration Moong acts as an ideal green-manure bridge."
    },
    "blackgram": {
        "season": "Kharif / Rabi", "N": (20, 60), "P": (55, 80), "K": (15, 25),
        "yield_qtl": 6.0, "price_qtl": 8200, "price_tag": "MSP 2026-27",
        "rotation": "Rice or Maize to capitalize on biologically fixed soil Nitrogen."
    },
    "lentil": {
        "season": "Rabi (Oct–Mar)", "N": (10, 40), "P": (55, 80), "K": (15, 25),
        "yield_qtl": 7.0, "price_qtl": 7390, "price_tag": "MSP 2027-28",
        "rotation": "Rice or Maize in Kharif to balance soil nutrient extraction."
    },
    "pomegranate": {
        "season": "Perennial / Annual", "N": (10, 40), "P": (5, 30), "K": (35, 45),
        "yield_qtl": 45.0, "price_qtl": 6500, "price_tag": "Mandi Avg",
        "rotation": "Intercrop with Mungbean or Cowpea between orchard rows for weed & Nitrogen control."
    },
    "banana": {
        "season": "Perennial (Year-round)", "N": (80, 120), "P": (70, 95), "K": (45, 55),
        "yield_qtl": 180.0, "price_qtl": 1600, "price_tag": "Mandi Avg",
        "rotation": "Rotate with Paddy or Legumes every 2–3 ratoon cycles to prevent Panama wilt."
    },
    "mango": {
        "season": "Perennial (Summer)", "N": (10, 40), "P": (15, 40), "K": (25, 35),
        "yield_qtl": 40.0, "price_qtl": 4500, "price_tag": "Mandi Avg",
        "rotation": "Intercrop young orchards with Chickpea or Blackgram during early years."
    },
    "grapes": {
        "season": "Perennial (Oct–Apr)", "N": (10, 40), "P": (120, 145), "K": (195, 205),
        "yield_qtl": 85.0, "price_qtl": 5200, "price_tag": "Mandi Avg",
        "rotation": "Sow Sunhemp or Dhaincha in alleyways during monsoon and plough back as green manure."
    },
    "watermelon": {
        "season": "Zaid (Feb–Jun)", "N": (80, 120), "P": (5, 30), "K": (45, 55),
        "yield_qtl": 110.0, "price_qtl": 1400, "price_tag": "Mandi Avg",
        "rotation": "Follow with Kharif Pigeonpea or Rice to prevent soil-borne Fusarium buildup."
    },
    "muskmelon": {
        "season": "Zaid (Feb–Jun)", "N": (80, 120), "P": (5, 30), "K": (45, 55),
        "yield_qtl": 75.0, "price_qtl": 1800, "price_tag": "Mandi Avg",
        "rotation": "Rotate with Kharif Maize or Pulses; avoid back-to-back cucurbits."
    },
    "apple": {
        "season": "Temperate Perennial", "N": (10, 40), "P": (120, 145), "K": (195, 205),
        "yield_qtl": 60.0, "price_qtl": 6000, "price_tag": "Mandi Avg",
        "rotation": "Maintain white clover cover crop in orchard floor for steady Nitrogen fixation."
    },
    "orange": {
        "season": "Perennial (Winter)", "N": (10, 40), "P": (5, 30), "K": (5, 15),
        "yield_qtl": 50.0, "price_qtl": 3500, "price_tag": "Mandi Avg",
        "rotation": "Intercrop with short-duration Mungbean or Lentil in pre-bearing stage."
    },
    "papaya": {
        "season": "Perennial (Year-round)", "N": (30, 70), "P": (45, 70), "K": (45, 55),
        "yield_qtl": 160.0, "price_qtl": 1500, "price_tag": "Mandi Avg",
        "rotation": "Rotate after 2 years with Maize or Pigeonpea to break root-knot nematode cycles."
    },
    "coconut": {
        "season": "Perennial (Year-round)", "N": (10, 40), "P": (5, 30), "K": (25, 35),
        "yield_qtl": 35.0, "price_qtl": 3250, "price_tag": "MSP 2026",
        "rotation": "Multi-tier intercropping with Banana, Black Pepper, or Pineapple boosts per-acre income."
    },
    "cotton": {
        "season": "Kharif (May–Nov)", "N": (100, 140), "P": (35, 60), "K": (15, 25),
        "yield_qtl": 10.0, "price_qtl": 8267, "price_tag": "MSP 2026-27",
        "rotation": "Rotate with Chickpea or Pigeonpea to rebuild soil organic matter and curb bollworm."
    },
    "jute": {
        "season": "Kharif (Mar–Aug)", "N": (60, 100), "P": (35, 60), "K": (35, 45),
        "yield_qtl": 12.0, "price_qtl": 5925, "price_tag": "MSP 2026-27",
        "rotation": "Follow immediately with Transplanted Aman Rice or Rabi Lentil—fallen Jute leaves enrich soil."
    },
    "coffee": {
        "season": "Perennial (Monsoon)", "N": (80, 120), "P": (15, 40), "K": (25, 35),
        "yield_qtl": 6.0, "price_qtl": 18500, "price_tag": "Board Avg",
        "rotation": "Shade-grown intercropping with Silver Oak and Black Pepper stabilizes microclimate."
    },
}


def analyze_agronomy(crop_name: str, vals: dict):
    """Return season, NPK gap analysis, and next-season rotation plan."""
    info = CROP_GUIDE.get(crop_name.lower())
    if not info:
        return "Seasonal / Perennial", "Soil nutrients align with standard crop growth thresholds.", "Rotate with a local legume crop next season."

    season = info["season"]
    tips = []
    labels = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium"}
    for nut in ["N", "P", "K"]:
        low, high = info[nut]
        cur = vals[nut]
        if cur < low:
            tips.append(f"{labels[nut]} ({cur} ppm) is below {crop_name.capitalize()}'s ideal {low}–{high} ppm range; apply targeted supplementation.")
        elif cur > high:
            tips.append(f"{labels[nut]} ({cur} ppm) exceeds {crop_name.capitalize()}'s typical {low}–{high} ppm range; skip extra {nut} fertilizer.")

    gap_text = (
        f"Your N ({vals['N']}), P ({vals['P']}), and K ({vals['K']}) levels all sit right inside {crop_name.capitalize()}'s optimal target range."
        if not tips else " ".join(tips)
    )
    return season, gap_text, info["rotation"]


def build_economics(top_crops: list, acres: float):
    """Calculate expected yield and estimated gross revenue across Top-3 crops."""
    rows = []
    for crop, prob in top_crops:
        info = CROP_GUIDE.get(crop.lower(), {"yield_qtl": 15.0, "price_qtl": 3000, "price_tag": "Est."})
        total_qtl = round(info["yield_qtl"] * acres, 1)
        gross_inr = int(round(total_qtl * info["price_qtl"]))
        rows.append({
            "crop": crop.capitalize(),
            "prob": prob,
            "yield_per_acre": info["yield_qtl"],
            "total_qtl": total_qtl,
            "price_qtl": info["price_qtl"],
            "price_tag": info["price_tag"],
            "gross_inr": f"{gross_inr:,}",
        })
    return rows


def fetch_climate_by_coords(lat: float, lon: float, location_label: str):
    """Fetch live weather, satellite root-zone soil moisture, 7-day forecast & 90-day rainfall for coordinates."""
    fc_res = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m",
            "hourly": "soil_moisture_0_to_7cm",
            "daily": "precipitation_sum,temperature_2m_max",
            "forecast_days": 7,
        },
        timeout=8,
    ).json()

    curr = fc_res.get("current", {})
    sm_list = [x for x in fc_res.get("hourly", {}).get("soil_moisture_0_to_7cm", [])[:6] if x is not None]
    soil_moisture = round(float(sm_list[0]), 3) if sm_list else None

    daily_rain = [x for x in fc_res.get("daily", {}).get("precipitation_sum", []) if x is not None]
    daily_tmax = [x for x in fc_res.get("daily", {}).get("temperature_2m_max", []) if x is not None]
    rain_7d = round(sum(daily_rain), 1)
    max_temp_7d = round(max(daily_tmax), 1) if daily_tmax else 30.0

    alerts = []
    if rain_7d > 80:
        alerts.append(f"Heavy 7-day rain forecast ({rain_7d} mm)—ensure field drainage before sowing.")
    elif rain_7d < 5:
        alerts.append(f"Dry 7-day spell ahead ({rain_7d} mm rain)—plan pre-sowing irrigation.")
    else:
        alerts.append(f"Favorable 7-day moisture window ({rain_7d} mm rain expected).")

    if max_temp_7d > 38:
        alerts.append(f"Heatwave watch (up to {max_temp_7d}°C this week)—mulch soil to prevent seedling stress.")

    sm_label = f"{soil_moisture} m³/m³" if soil_moisture is not None else "N/A"
    field_alert = f"Satellite Root-Zone Soil Moisture (0–7 cm): {sm_label} • {' '.join(alerts)}"

    end_dt = date.today() - timedelta(days=2)
    start_dt = end_dt - timedelta(days=90)
    hist_res = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_dt.isoformat(),
            "end_date": end_dt.isoformat(),
            "daily": "precipitation_sum",
        },
        timeout=10,
    ).json().get("daily", {})

    rain_90d = sum(x for x in hist_res.get("precipitation_sum", []) if x is not None)
    return {
        "location": location_label,
        "temperature": round(float(curr.get("temperature_2m", 25.0)), 1),
        "humidity": round(float(curr.get("relative_humidity_2m", 70.0)), 1),
        "rainfall": round(float(min(max(rain_90d, 1.0), 500.0)), 1),
        "field_alert": field_alert,
    }


def fetch_city_climate(city: str):
    """Geocode city name and fetch climate + satellite soil moisture."""
    geo_res = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=8,
    ).json()
    if not geo_res.get("results"):
        return None

    loc = geo_res["results"][0]
    state_part = f", {loc['admin1']}" if loc.get("admin1") else ""
    label = f"{loc['name']}{state_part}, {loc.get('country', '')}"
    return fetch_climate_by_coords(loc["latitude"], loc["longitude"], label)


@app.route("/weather")
def weather_api():
    lat_str = request.args.get("lat", "").strip()
    lon_str = request.args.get("lon", "").strip()
    if lat_str and lon_str:
        try:
            lat, lon = float(lat_str), float(lon_str)
            label = f"GPS Field ({lat:.4f}°N, {lon:.4f}°E)"
            return jsonify(fetch_climate_by_coords(lat, lon, label))
        except ValueError:
            return jsonify({"error": "Invalid GPS coordinates."}), 400

    city = request.args.get("city", "").strip()
    if not city:
        return jsonify({"error": "Please enter a city name or use GPS."}), 400
    data = fetch_city_climate(city)
    if not data:
        return jsonify({"error": "City not found. Try selecting from the dropdown suggestions."}), 404
    return jsonify(data)


AUTH_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Login • Smart Crop Advisor</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%); margin: 0; padding: 24px; min-height: 100vh; display: flex; align-items: center; justify-content: center; box-sizing: border-box; }
        .auth-card { width: 100%; max-width: 430px; background: #ffffff; padding: 30px; border-radius: 14px; box-shadow: 0 8px 25px rgba(27, 94, 32, 0.14); }
        .logo { text-align: center; font-size: 38px; margin-bottom: 4px; }
        h1 { color: #1b5e20; text-align: center; margin: 0; font-size: 25px; }
        p.sub { text-align: center; color: #555; font-size: 13.5px; margin: 6px 0 20px 0; }
        .tabs { display: flex; background: #f1f8e9; border-radius: 8px; padding: 4px; margin-bottom: 18px; border: 1px solid #c5e1a5; }
        .tab-btn { flex: 1; padding: 10px; border: none; background: transparent; color: #1b5e20; font-weight: 700; font-size: 14.5px; border-radius: 6px; cursor: pointer; }
        .tab-btn.active { background: #1b5e20; color: #ffffff; }
        label { display: block; font-weight: 600; color: #333; font-size: 13.5px; margin-bottom: 5px; }
        input { width: 100%; padding: 12px; border: 1px solid #ccc; border-radius: 8px; font-size: 15px; box-sizing: border-box; margin-bottom: 14px; }
        input:focus { outline: none; border-color: #2e7d32; }
        .submit-btn { width: 100%; padding: 13px; background: #2e7d32; color: #ffffff; border: none; border-radius: 8px; font-size: 16px; font-weight: 700; cursor: pointer; margin-top: 4px; }
        .submit-btn:hover { background: #1b5e20; }
        .guest-btn { display: block; text-align: center; width: 100%; padding: 11px; margin-top: 12px; background: #f9fbe7; color: #1b5e20; border: 1.5px solid #a5d6a7; border-radius: 8px; font-size: 14px; font-weight: 600; text-decoration: none; box-sizing: border-box; }
        .guest-btn:hover { background: #e8f5e9; }
        .err-box { background: #ffebee; color: #c62828; border-left: 4px solid #c62828; padding: 10px 12px; border-radius: 6px; font-size: 13.5px; margin-bottom: 14px; }
        .ok-box { background: #e8f5e9; color: #1b5e20; border-left: 4px solid #2e7d32; padding: 10px 12px; border-radius: 6px; font-size: 13.5px; margin-bottom: 14px; }
    </style>
</head>
<body>
    <div class="auth-card">
        <div class="logo">🌱</div>
        <h1>Smart Crop Advisor</h1>
        <p class="sub">Sign in to save your soil reports, GPS fields & MSP history</p>

        {% if error %}<div class="err-box">{{ error }}</div>{% endif %}
        {% if message %}<div class="ok-box">{{ message }}</div>{% endif %}

        <div class="tabs">
            <button type="button" class="tab-btn {{ 'active' if mode != 'signup' else '' }}" id="tabLogin" onclick="switchMode('login')">Login</button>
            <button type="button" class="tab-btn {{ 'active' if mode == 'signup' else '' }}" id="tabSignup" onclick="switchMode('signup')">New User Sign Up</button>
        </div>

        <!-- Login Form -->
        <form id="loginForm" method="POST" action="{{ url_for('login') }}" style="{{ 'display:none;' if mode == 'signup' else '' }}">
            <input type="hidden" name="action" value="login">
            <label>Mobile Number or Gmail</label>
            <input type="text" name="contact" placeholder="e.g., 9876543210 or farmer@gmail.com" required>
            <label>Password</label>
            <input type="password" name="password" placeholder="Enter your password" required>
            <button type="submit" class="submit-btn">Login to My Account</button>
        </form>

        <!-- Sign Up Form -->
        <form id="signupForm" method="POST" action="{{ url_for('login') }}" style="{{ '' if mode == 'signup' else 'display:none;' }}">
            <input type="hidden" name="action" value="signup">
            <label>Full Name</label>
            <input type="text" name="name" placeholder="e.g., Swaraj Patil" required>
            <label>Mobile Number or Gmail</label>
            <input type="text" name="contact" placeholder="e.g., 9876543210 or farmer@gmail.com" required>
            <label>Create Password</label>
            <input type="password" name="password" placeholder="Create a password (min 4 chars)" minlength="4" required>
            <button type="submit" class="submit-btn">Create Account & Continue</button>
        </form>

        <a href="{{ url_for('guest_login') }}" class="guest-btn">Continue as Guest (Without Saving History) →</a>
    </div>

    <script>
        function switchMode(mode) {
            const isSignup = mode === 'signup';
            document.getElementById('loginForm').style.display = isSignup ? 'none' : 'block';
            document.getElementById('signupForm').style.display = isSignup ? 'block' : 'none';
            document.getElementById('tabLogin').classList.toggle('active', !isSignup);
            document.getElementById('tabSignup').classList.toggle('active', isSignup);
        }
    </script>
</body>
</html>
"""


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        action = request.form.get("action", "login")
        contact = request.form.get("contact", "").strip().lower()
        password = request.form.get("password", "").strip()

        if action == "signup":
            name = request.form.get("name", "").strip()
            if not name or not contact or len(password) < 4:
                return render_template_string(AUTH_TEMPLATE, mode="signup", error="Please enter your Name, Mobile/Gmail, and a password (at least 4 characters).")
            try:
                with get_db() as conn:
                    cur = conn.execute(
                        "INSERT INTO users (name, contact, password_hash, created_at) VALUES (?, ?, ?, ?)",
                        (name, contact, generate_password_hash(password), datetime.now().strftime("%d %b %Y, %I:%M %p"))
                    )
                    user_id = cur.lastrowid
                session["user_id"] = user_id
                session["user_name"] = name
                session["user_contact"] = contact
                session.pop("is_guest", None)
                return redirect(url_for("home"))
            except sqlite3.IntegrityError:
                return render_template_string(AUTH_TEMPLATE, mode="login", error="This Mobile Number or Gmail is already registered. Please log in below.")

        # Login flow
        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE contact = ?", (contact,)).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            return render_template_string(AUTH_TEMPLATE, mode="login", error="Invalid Mobile/Gmail or Password. New user? Click 'New User Sign Up'.")

        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_contact"] = user["contact"]
        session.pop("is_guest", None)
        return redirect(url_for("home"))

    return render_template_string(AUTH_TEMPLATE, mode="login")


@app.route("/guest")
def guest_login():
    session.clear()
    session["is_guest"] = True
    session["user_name"] = "Guest Farmer"
    return redirect(url_for("home"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/delete-history/<int:item_id>", methods=["POST"])
def delete_history(item_id):
    if session.get("user_id"):
        with get_db() as conn:
            conn.execute("DELETE FROM predictions WHERE id = ? AND user_id = ?", (item_id, session["user_id"]))
    return redirect(url_for("home"))


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Crop Recommendation System</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; background: #eef7f0; margin: 0; padding: 24px; }
        .container { max-width: 740px; margin: auto; background: white; padding: 28px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
        .user-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; background: #f1f8e9; border: 1px solid #c5e1a5; padding: 10px 14px; border-radius: 8px; margin-bottom: 12px; font-size: 13.5px; }
        .user-info { color: #1b5e20; font-weight: 600; }
        .user-sub { color: #555; font-weight: 400; font-size: 12.5px; }
        .logout-link { color: #c62828; font-weight: 700; text-decoration: none; padding: 4px 10px; border: 1px solid #ef9a9a; border-radius: 6px; background: #ffffff; font-size: 12.5px; }
        .logout-link:hover { background: #ffebee; }
        .top-bar { display: flex; justify-content: flex-end; gap: 6px; margin-bottom: 8px; }
        .lang-btn { width: auto; margin: 0; padding: 5px 11px; font-size: 12.5px; background: #e8f5e9; color: #1b5e20; border: 1px solid #a5d6a7; border-radius: 999px; font-weight: 600; cursor: pointer; }
        .lang-btn.active { background: #1b5e20; color: #ffffff; }
        h1 { color: #1b5e20; text-align: center; margin: 4px 0; }
        p.subtitle { text-align: center; color: #555; margin-bottom: 18px; font-size: 14px; }
        .toolbar { display: flex; gap: 8px; margin-bottom: 12px; background: #f1f8e9; padding: 12px; border-radius: 8px; border: 1px solid #c5e1a5; position: relative; flex-wrap: wrap; }
        .city-wrap { flex: 1; min-width: 210px; position: relative; }
        .toolbar input { width: 100%; padding: 12px; border: 1px solid #ccc; border-radius: 6px; font-size: 15px; box-sizing: border-box; }
        .toolbar button { width: auto; margin-top: 0; padding: 12px 15px; background: #1b5e20; font-size: 14px; white-space: nowrap; }
        .gps-btn { background: #0d47a1 !important; }
        .gps-btn:hover { background: #08306b !important; }

        /* Custom large Soil Type Dropdown */
        .soil-wrap { flex: 1; position: relative; }
        .soil-trigger { width: 100%; padding: 14px 16px; border: 1.5px solid #81c784; border-radius: 8px; font-size: 16.5px; font-weight: 600; color: #1b5e20; background: #ffffff; cursor: pointer; display: flex; justify-content: space-between; align-items: center; box-sizing: border-box; }
        .soil-trigger:hover { background: #f9fbe7; border-color: #2e7d32; }
        .soil-menu { position: absolute; top: calc(100% + 4px); left: 0; right: 0; background: #ffffff; border: 1.5px solid #2e7d32; border-radius: 8px; box-shadow: 0 8px 20px rgba(0,0,0,0.16); z-index: 1000; display: none; overflow: hidden; }
        .soil-option { padding: 14px 16px; font-size: 16px; color: #1b5e20; cursor: pointer; border-bottom: 1px solid #e8f5e9; display: flex; justify-content: space-between; align-items: center; }
        .soil-option:last-child { border-bottom: none; }
        .soil-option:hover { background: #e8f5e9; font-weight: 700; }
        .soil-meta { font-size: 14px; color: #555; font-weight: 500; }

        .suggestions-box { position: absolute; top: 100%; left: 0; right: 0; background: #ffffff; border: 1px solid #81c784; border-top: none; border-radius: 0 0 8px 8px; box-shadow: 0 6px 16px rgba(0,0,0,0.12); z-index: 999; max-height: 220px; overflow-y: auto; display: none; }
        .suggestion-item { padding: 12px 14px; font-size: 15.5px; color: #222; cursor: pointer; border-bottom: 1px solid #f0f0f0; display: flex; justify-content: space-between; }
        .suggestion-item:hover { background: #e8f5e9; color: #1b5e20; font-weight: 600; }
        .suggestion-sub { font-size: 13px; color: #666; }
        .alert-banner { font-size: 13.5px; color: #0d47a1; background: #e3f2fd; border-left: 4px solid #1976d2; padding: 10px 12px; border-radius: 6px; margin-bottom: 14px; display: none; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
        label { font-weight: 600; color: #333; display: block; margin-bottom: 5px; font-size: 13.5px; }
        input { width: 100%; padding: 11px; border: 1px solid #ccc; border-radius: 6px; box-sizing: border-box; font-size: 15px; }
        button { width: 100%; padding: 14px; background: #2e7d32; color: white; border: none; border-radius: 8px; font-size: 16px; font-weight: bold; cursor: pointer; margin-top: 18px; }
        button:hover { background: #1b5e20; }
        .result { margin-top: 24px; padding: 20px; background: #e8f5e9; border-left: 6px solid #2e7d32; border-radius: 8px; }
        .result-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
        .result-header h2 { margin: 0; color: #1b5e20; }
        .season-badge { background: #1b5e20; color: #ffffff; padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }
        .sub-card { margin-top: 14px; padding: 14px; background: #ffffff; border: 1px solid #c8e6c9; border-radius: 8px; }
        .shap-row { display: flex; align-items: center; justify-content: space-between; margin: 8px 0; font-size: 13px; }
        .bar-bg { flex: 1; margin: 0 12px; background: #e0e0e0; height: 8px; border-radius: 999px; overflow: hidden; }
        .bar-fill { height: 100%; background: #2e7d32; border-radius: 999px; }
        table.econ-table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }
        table.econ-table th, table.econ-table td { border-bottom: 1px solid #e0e0e0; padding: 7px 6px; text-align: left; }
        table.econ-table th { color: #1b5e20; background: #f1f8e9; }
        .print-btn { background: #ffffff; color: #1b5e20; border: 2px solid #2e7d32; margin-top: 16px; padding: 11px; font-size: 14.5px; }
        .print-btn:hover { background: #f1f8e9; }
        .print-summary { display: none; }

        /* Saved History Section */
        .history-box { margin-top: 26px; padding: 16px; background: #f9fbe7; border: 1px solid #c5e1a5; border-radius: 10px; }
        .history-title { margin: 0 0 10px 0; color: #1b5e20; font-size: 16px; display: flex; justify-content: space-between; align-items: center; }
        .hist-item { background: #ffffff; border: 1px solid #dce775; border-radius: 8px; padding: 11px 13px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 13px; }
        .hist-actions { display: flex; gap: 6px; }
        .mini-btn { width: auto; margin: 0; padding: 6px 10px; font-size: 12px; border-radius: 6px; background: #2e7d32; color: #fff; }
        .del-btn { width: auto; margin: 0; padding: 6px 10px; font-size: 12px; border-radius: 6px; background: #ffebee; color: #c62828; border: 1px solid #ef9a9a; }
        .del-btn:hover { background: #ffcdd2; }

        @media print {
            body { background: #ffffff; padding: 0; }
            .container { box-shadow: none; padding: 0; max-width: 100%; }
            .no-print { display: none !important; }
            .print-summary { display: block; margin-top: 10px; font-size: 12.5px; color: #333; border: 1px solid #ccc; padding: 10px; border-radius: 6px; }
            .result { border: 1px solid #2e7d32; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="user-bar no-print">
            <div class="user-info">
                👤 {{ user_name }}
                {% if user_contact %}<span class="user-sub">({{ user_contact }})</span>{% endif %}
            </div>
            <a href="{{ url_for('logout') }}" class="logout-link">{{ 'Login / Sign Up to Save' if is_guest else 'Logout' }}</a>
        </div>

        <div class="top-bar no-print">
            <button type="button" class="lang-btn active" id="btn-en" onclick="setLang('en')">English</button>
            <button type="button" class="lang-btn" id="btn-kn" onclick="setLang('kn')">ಕನ್ನಡ</button>
            <button type="button" class="lang-btn" id="btn-hi" onclick="setLang('hi')">हिन्दी</button>
        </div>

        <h1 data-i18n="title">Smart Crop Advisor</h1>
        <p class="subtitle" data-i18n="subtitle">Explainable AI Crop Recommendation • Random Forest + SHAP + Satellite Soil & MSP</p>

        <div class="no-print">
            <div class="toolbar">
                <div class="city-wrap">
                    <input type="text" id="cityInput" autocomplete="off" placeholder="Type city (e.g., H for Hubballi, Hosur...)">
                    <div id="citySuggestions" class="suggestions-box"></div>
                </div>
                <button type="button" onclick="autoFillWeather()" data-i18n="weatherBtn">Auto-Fill Weather</button>
                <button type="button" class="gps-btn" onclick="autoFillGPS()" data-i18n="gpsBtn">📍 Use GPS</button>
            </div>
            <div id="weatherStatus" style="font-size: 13px; color: #1b5e20; margin-bottom: 8px;"></div>
            <div id="fieldAlertBox" class="alert-banner" style="{{ 'display:block;' if field_alert else '' }}">{{ field_alert }}</div>

            <div class="toolbar">
                <div class="soil-wrap">
                    <div class="soil-trigger" onclick="toggleSoilMenu()">
                        <span id="soilTriggerLabel">-- Optional: Load Soil Type Preset --</span>
                        <span>▾</span>
                    </div>
                    <div id="soilMenu" class="soil-menu">
                        <div class="soil-option" onclick="selectSoilPreset('alluvial', 'Alluvial Soil (N: 95, P: 45, K: 45, pH: 6.8)')">
                            <span>Alluvial Soil</span>
                            <span class="soil-meta">N: 95 • P: 45 • K: 45 • pH: 6.8</span>
                        </div>
                        <div class="soil-option" onclick="selectSoilPreset('black', 'Black Cotton Soil (N: 60, P: 40, K: 80, pH: 7.5)')">
                            <span>Black Cotton Soil</span>
                            <span class="soil-meta">N: 60 • P: 40 • K: 80 • pH: 7.5</span>
                        </div>
                        <div class="soil-option" onclick="selectSoilPreset('red', 'Red Loamy Soil (N: 50, P: 35, K: 35, pH: 6.0)')">
                            <span>Red Loamy Soil</span>
                            <span class="soil-meta">N: 50 • P: 35 • K: 35 • pH: 6.0</span>
                        </div>
                        <div class="soil-option" onclick="selectSoilPreset('laterite', 'Laterite Plantation Soil (N: 100, P: 50, K: 45, pH: 5.8)')">
                            <span>Laterite Plantation Soil</span>
                            <span class="soil-meta">N: 100 • P: 50 • K: 45 • pH: 5.8</span>
                        </div>
                    </div>
                </div>
            </div>

            <form id="cropForm" method="POST" autocomplete="off">
                <input type="hidden" id="fieldAlertHidden" name="field_alert" value="{{ field_alert }}">
                <input type="hidden" id="locationHidden" name="location_label" value="{{ location_label }}">
                <div class="grid">
                    <div>
                        <label data-i18n="lblN">Nitrogen (N) [Max: 150 ppm]</label>
                        <input type="number" step="any" id="nField" name="N" value="{{ vals.N }}" placeholder="e.g., 90" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblP">Phosphorus (P) [Max: 200 ppm]</label>
                        <input type="number" step="any" id="pField" name="P" value="{{ vals.P }}" placeholder="e.g., 42" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblK">Potassium (K) [Max: 800 ppm]</label>
                        <input type="number" step="any" id="kField" name="K" value="{{ vals.K }}" placeholder="e.g., 43" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblPh">Soil pH (3.5 - 9.5)</label>
                        <input type="number" step="any" id="phField" name="ph" value="{{ vals.ph }}" placeholder="e.g., 6.5" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblTemp">Temperature (°C) [1 - 50°C]</label>
                        <input type="number" step="any" id="tempField" name="temperature" value="{{ vals.temperature }}" placeholder="e.g., 25.0" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblHum">Humidity (%) [1 - 100%]</label>
                        <input type="number" step="any" id="humField" name="humidity" value="{{ vals.humidity }}" placeholder="e.g., 80.0" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblRain">Seasonal Rainfall (mm) [1 - 500 mm]</label>
                        <input type="number" step="any" id="rainField" name="rainfall" value="{{ vals.rainfall }}" placeholder="e.g., 200.0" autocomplete="off" required>
                    </div>
                    <div>
                        <label data-i18n="lblAcres">Land Area (Acres) [For Revenue Est.]</label>
                        <input type="number" step="any" id="acresField" name="acres" value="{{ acres }}" placeholder="e.g., 1.0" autocomplete="off" required>
                    </div>
                </div>
                <button type="submit" data-i18n="predictBtn">Predict Best Crop & Revenue</button>
            </form>
        </div>

        {% if errors %}
        <div class="result" style="background: #ffebee; border-left-color: #c62828;">
            <h2 style="color: #c62828;">Cannot Grow Crop — Fix These Limits:</h2>
            <ul style="color: #b71c1c; margin: 0; padding-left: 20px;">
                {% for err in errors %}
                <li>{{ err }}</li>
                {% endfor %}
            </ul>
        </div>
        {% endif %}

        {% if prediction %}
        <div class="print-summary">
            <strong>Analyzed Field Conditions ({{ acres }} Acre):</strong>
            N: {{ vals.N }} ppm | P: {{ vals.P }} ppm | K: {{ vals.K }} ppm | Soil pH: {{ vals.ph }} |
            Temp: {{ vals.temperature }}°C | Humidity: {{ vals.humidity }}% | Rainfall: {{ vals.rainfall }} mm
            {% if field_alert %}<br>{{ field_alert }}{% endif %}
        </div>

        <div class="result">
            <div class="result-header">
                <h2><span data-i18n="recCrop">Recommended Crop</span>: {{ prediction.upper() }}</h2>
                <span class="season-badge">🌱 {{ crop_season }}</span>
            </div>

            <div class="sub-card">
                <strong style="color: #1b5e20; font-size: 14px;" data-i18n="econTitle">Top-3 Yield & Revenue Comparison ({{ acres }} Acre • 2026–27 Benchmarks)</strong>
                <table class="econ-table">
                    <thead>
                        <tr>
                            <th>Crop (Match)</th>
                            <th>Est. Yield</th>
                            <th>Rate (₹/Qtl)</th>
                            <th>Est. Gross Return</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for row in econ_rows %}
                        <tr>
                            <td><strong>{{ row.crop }}</strong> ({{ row.prob }}%)</td>
                            <td>{{ row.total_qtl }} Qtl</td>
                            <td>₹{{ row.price_qtl }} <span style="font-size:11px; color:#555;">({{ row.price_tag }})</span></td>
                            <td><strong style="color:#1b5e20;">₹{{ row.gross_inr }}</strong></td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>

            <div class="sub-card">
                <strong style="color: #1b5e20; font-size: 14px;" data-i18n="shapTitle">Why This Crop? (Top SHAP Feature Drivers)</strong>
                {% for feat, val, pct in shap_drivers %}
                <div class="shap-row">
                    <span style="width: 100px; font-weight: 600;">{{ feat }}</span>
                    <div class="bar-bg"><div class="bar-fill" style="width: {{ pct }}%;"></div></div>
                    <span style="width: 55px; text-align: right; color: #2e7d32;">+{{ val }}</span>
                </div>
                {% endfor %}
            </div>

            <div class="sub-card">
                <strong style="color: #1b5e20; font-size: 14px;" data-i18n="gapTitle">Nutrient Gap & Soil Balance</strong>
                <p style="margin: 6px 0 0 0; font-size: 13.5px; color: #333; line-height: 1.5;">{{ nutrient_tip }}</p>
            </div>

            <div class="sub-card">
                <strong style="color: #1b5e20; font-size: 14px;" data-i18n="rotTitle">Next-Season Crop Rotation Plan</strong>
                <p style="margin: 6px 0 0 0; font-size: 13.5px; color: #333; line-height: 1.5;">{{ rotation_plan }}</p>
            </div>

            <div class="sub-card">
                <strong style="color: #1b5e20; font-size: 14px;" data-i18n="advTitle">AgriBot Farmer Advisory</strong>
                <p style="margin: 6px 0 0 0; font-size: 13.5px; color: #333; line-height: 1.5;">{{ advisor_note }}</p>
            </div>

            <button type="button" class="print-btn no-print" onclick="window.print()" data-i18n="printBtn">📄 Save / Print Agronomic Report (PDF)</button>
        </div>
        {% endif %}

        {% if not is_guest %}
        <div class="history-box no-print">
            <h3 class="history-title">
                <span>📂 Your Saved Field History ({{ history|length }})</span>
            </h3>
            {% if history %}
                {% for item in history %}
                <div class="hist-item">
                    <div>
                        <strong style="color:#1b5e20; font-size:14px;">{{ item.top_crop.upper() }} ({{ item.confidence }}%)</strong>
                        • Est. <strong style="color:#1b5e20;">₹{{ item.gross_inr }}</strong> ({{ item.acres }} Acre)<br>
                        <span style="color:#555; font-size:12px;">
                            {{ item.created_at }}{% if item.location %} • {{ item.location }}{% endif %}<br>
                            N:{{ item.n_val }} P:{{ item.p_val }} K:{{ item.k_val }} pH:{{ item.ph_val }} | {{ item.temp_val }}°C, {{ item.hum_val }}%, {{ item.rain_val }}mm
                        </span>
                    </div>
                    <div class="hist-actions">
                        <button type="button" class="mini-btn" onclick="loadHistory({{ item.n_val }}, {{ item.p_val }}, {{ item.k_val }}, {{ item.ph_val }}, {{ item.temp_val }}, {{ item.hum_val }}, {{ item.rain_val }}, {{ item.acres }})">Load Inputs</button>
                        <form method="POST" action="{{ url_for('delete_history', item_id=item.id) }}" style="margin:0;">
                            <button type="submit" class="del-btn">✕</button>
                        </form>
                    </div>
                </div>
                {% endfor %}
            {% else %}
                <p style="margin:0; font-size:13px; color:#555;">No saved reports yet. Run your first prediction above and it will automatically be stored in your account!</p>
            {% endif %}
        </div>
        {% endif %}
    </div>

    <script>
        const HAS_RESULT = {{ 'true' if (prediction or errors) else 'false' }};
        window.addEventListener('pageshow', () => {
            if (!HAS_RESULT) {
                document.getElementById('cropForm').reset();
                document.getElementById('soilTriggerLabel').textContent = '-- Optional: Load Soil Type Preset --';
                document.getElementById('cityInput').value = '';
                ['nField', 'pField', 'kField', 'phField', 'tempField', 'humField', 'rainField'].forEach(id => {
                    document.getElementById(id).value = '';
                });
                document.getElementById('acresField').value = '1.0';
            }
        });

        function loadHistory(n, p, k, ph, temp, hum, rain, acres) {
            document.getElementById('nField').value = n;
            document.getElementById('pField').value = p;
            document.getElementById('kField').value = k;
            document.getElementById('phField').value = ph;
            document.getElementById('tempField').value = temp;
            document.getElementById('humField').value = hum;
            document.getElementById('rainField').value = rain;
            document.getElementById('acresField').value = acres;
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }

        document.querySelectorAll('input[type="number"]').forEach(input => {
            input.addEventListener('wheel', e => e.target.blur());
        });

        const QUICK_CITIES = [
            { name: "Hubballi", sub: "Karnataka, India" },
            { name: "Hosur", sub: "Tamil Nadu, India" },
            { name: "Hyderabad", sub: "Telangana, India" },
            { name: "Hassan", sub: "Karnataka, India" },
            { name: "Haveri", sub: "Karnataka, India" },
            { name: "Bengaluru", sub: "Karnataka, India" },
            { name: "Belagavi", sub: "Karnataka, India" },
            { name: "Ballari", sub: "Karnataka, India" },
            { name: "Bidar", sub: "Karnataka, India" },
            { name: "Chennai", sub: "Tamil Nadu, India" },
            { name: "Coimbatore", sub: "Tamil Nadu, India" },
            { name: "Chikkamagaluru", sub: "Karnataka, India" },
            { name: "Dharwad", sub: "Karnataka, India" },
            { name: "Davanagere", sub: "Karnataka, India" },
            { name: "Delhi", sub: "India" },
            { name: "Gadag", sub: "Karnataka, India" },
            { name: "Gulbarga", sub: "Karnataka, India" },
            { name: "Indore", sub: "Madhya Pradesh, India" },
            { name: "Jaipur", sub: "Rajasthan, India" },
            { name: "Kolhapur", sub: "Maharashtra, India" },
            { name: "Kolkata", sub: "West Bengal, India" },
            { name: "Lucknow", sub: "Uttar Pradesh, India" },
            { name: "Madurai", sub: "Tamil Nadu, India" },
            { name: "Mangaluru", sub: "Karnataka, India" },
            { name: "Mumbai", sub: "Maharashtra, India" },
            { name: "Mysuru", sub: "Karnataka, India" },
            { name: "Nagpur", sub: "Maharashtra, India" },
            { name: "Nashik", sub: "Maharashtra, India" },
            { name: "Pune", sub: "Maharashtra, India" },
            { name: "Raichur", sub: "Karnataka, India" },
            { name: "Shivamogga", sub: "Karnataka, India" },
            { name: "Surat", sub: "Gujarat, India" },
            { name: "Tumakuru", sub: "Karnataka, India" },
            { name: "Vijayapura", sub: "Karnataka, India" }
        ];

        const cityInput = document.getElementById('cityInput');
        const sugBox = document.getElementById('citySuggestions');
        let debounceTimer = null;

        function renderSuggestions(items) {
            if (!items.length) {
                sugBox.style.display = 'none';
                return;
            }
            sugBox.innerHTML = items.map(item => `
                <div class="suggestion-item" onclick="selectCity('${item.name.replace(/'/g, "\\'")}')">
                    <span>${item.name}</span>
                    <span class="suggestion-sub">${item.sub}</span>
                </div>
            `).join('');
            sugBox.style.display = 'block';
        }

        function selectCity(name) {
            cityInput.value = name;
            sugBox.style.display = 'none';
            autoFillWeather();
        }

        cityInput.addEventListener('input', () => {
            const q = cityInput.value.trim();
            clearTimeout(debounceTimer);
            if (!q) {
                sugBox.style.display = 'none';
                return;
            }
            const lower = q.toLowerCase();
            const localMatches = QUICK_CITIES.filter(c => c.name.toLowerCase().startsWith(lower)).slice(0, 6);
            renderSuggestions(localMatches);

            if (q.length >= 2) {
                debounceTimer = setTimeout(async () => {
                    try {
                        const res = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(q)}&count=6&language=en&format=json`);
                        const data = await res.json();
                        if (data.results && data.results.length) {
                            const apiMatches = data.results.map(r => ({
                                name: r.name,
                                sub: [r.admin1, r.country].filter(Boolean).join(', ')
                            }));
                            const seen = new Set(localMatches.map(m => `${m.name}|${m.sub}`.toLowerCase()));
                            const merged = [...localMatches];
                            for (const m of apiMatches) {
                                const key = `${m.name}|${m.sub}`.toLowerCase();
                                if (!seen.has(key)) {
                                    seen.add(key);
                                    merged.push(m);
                                }
                            }
                            renderSuggestions(merged.slice(0, 7));
                        }
                    } catch (e) {}
                }, 220);
            }
        });

        document.addEventListener('click', e => {
            if (!e.target.closest('.city-wrap')) {
                sugBox.style.display = 'none';
            }
            if (!e.target.closest('.soil-wrap')) {
                document.getElementById('soilMenu').style.display = 'none';
            }
        });

        const I18N = {
            en: {
                title: "Smart Crop Advisor",
                subtitle: "Explainable AI Crop Recommendation • Random Forest + SHAP + Satellite Soil & MSP",
                weatherBtn: "Auto-Fill Weather",
                gpsBtn: "📍 Use GPS",
                lblN: "Nitrogen (N) [Max: 150 ppm]",
                lblP: "Phosphorus (P) [Max: 200 ppm]",
                lblK: "Potassium (K) [Max: 800 ppm]",
                lblPh: "Soil pH (3.5 - 9.5)",
                lblTemp: "Temperature (°C) [1 - 50°C]",
                lblHum: "Humidity (%) [1 - 100%]",
                lblRain: "Seasonal Rainfall (mm) [1 - 500 mm]",
                lblAcres: "Land Area (Acres) [For Revenue Est.]",
                predictBtn: "Predict Best Crop & Revenue",
                recCrop: "Recommended Crop",
                econTitle: "Top-3 Yield & Revenue Comparison (2026–27 Benchmarks)",
                shapTitle: "Why This Crop? (Top SHAP Feature Drivers)",
                gapTitle: "Nutrient Gap & Soil Balance",
                rotTitle: "Next-Season Crop Rotation Plan",
                advTitle: "AgriBot Farmer Advisory",
                printBtn: "📄 Save / Print Agronomic Report (PDF)"
            },
            kn: {
                title: "ಸ್ಮಾರ್ಟ್ ಬೆಳೆ ಸಲಹೆಗಾರ (Smart Crop Advisor)",
                subtitle: "ವಿವರಣಾತ್ಮಕ AI ಬೆಳೆ ಶಿಫಾರಸು • ಮಣ್ಣಿನ ತೇವಾಂಶ ಮತ್ತು MSP ಆದಾಯ ಅಂದಾಜು",
                weatherBtn: "ಹವಾಮಾನ ತುಂಬಿಸಿ",
                gpsBtn: "📍 GPS ಸ್ಥಳ",
                lblN: "ಸಾರಜನಕ / Nitrogen (N) [ಗರಿಷ್ಠ: 150]",
                lblP: "ರಂಜಕ / Phosphorus (P) [ಗರಿಷ್ಠ: 200]",
                lblK: "ಪೊಟ್ಯಾಸಿಯಮ್ / Potassium (K) [ಗರಿಷ್ಠ: 800]",
                lblPh: "ಮಣ್ಣಿನ pH (3.5 - 9.5)",
                lblTemp: "ತಾಪಮಾನ (°C) [1 - 50°C]",
                lblHum: "ತೇವಾಂಶ / Humidity (%) [1 - 100%]",
                lblRain: "ಋತುಮಾನದ ಮಳೆ (mm) [1 - 500 mm]",
                lblAcres: "ಜಮೀನಿನ ವಿಸ್ತೀರ್ಣ (ಎಕರೆ / Acres)",
                predictBtn: "ಉತ್ತಮ ಬೆಳೆ ಮತ್ತು ಆದಾಯ ತಿಳಿಯಿರಿ",
                recCrop: "ಶಿಫಾರಸು ಮಾಡಿದ ಬೆಳೆ",
                econTitle: "ಟಾಪ್-3 ಇಳುವರಿ ಮತ್ತು ಆದಾಯ ಹೋಲಿಕೆ (MSP 2026–27)",
                shapTitle: "ಈ ಬೆಳೆ ಏಕೆ? (SHAP ಪ್ರಮುಖ ಕಾರಣಗಳು)",
                gapTitle: "ಪೋಷಕಾಂಶಗಳ ಕೊರತೆ ಮತ್ತು ಮಣ್ಣಿನ ಸಮತೋಲನ",
                rotTitle: "ಮುಂದಿನ ಹಂಗಾಮಿನ ಬೆಳೆ ಪರಿವರ್ತನೆ (Crop Rotation)",
                advTitle: "ಕೃಷಿ ಸಲಹೆಗಾರರ ಸೂಚನೆ",
                printBtn: "📄 ಕೃಷಿ ವರದಿಯನ್ನು PDF ಆಗಿ ಉಳಿಸಿ / ಮುದ್ರಿಸಿ"
            },
            hi: {
                title: "स्मार्ट फसल सलाहकार (Smart Crop Advisor)",
                subtitle: "व्याख्यात्मक AI फसल सुझाव • उपग्रह मिट्टी नमी और MSP आय अनुमान",
                weatherBtn: "मौसम भरें",
                gpsBtn: "📍 GPS स्थान",
                lblN: "नाइट्रोजन / Nitrogen (N) [अधिकतम: 150]",
                lblP: "फॉस्फोरस / Phosphorus (P) [अधिकतम: 200]",
                lblK: "पोटाश / Potassium (K) [अधिकतम: 800]",
                lblPh: "मिट्टी का pH (3.5 - 9.5)",
                lblTemp: "तापमान (°C) [1 - 50°C]",
                lblHum: "नमी / Humidity (%) [1 - 100%]",
                lblRain: "मौसमी वर्षा (mm) [1 - 500 mm]",
                lblAcres: "भूमि क्षेत्रफल (एकड़ / Acres)",
                predictBtn: "सर्वोत्तम फसल और आय जानें",
                recCrop: "अनुशंसित फसल",
                econTitle: "शीर्ष-3 उपज और आय तुलना (MSP 2026–27)",
                shapTitle: "यह फसल क्यों? (प्रमुख SHAP कारक)",
                gapTitle: "पोषक तत्व संतुलन और उर्वरक सलाह",
                rotTitle: "अगले सीजन के लिए फसल चक्र (Crop Rotation)",
                advTitle: "किसान सलाहकार सुझाव",
                printBtn: "📄 कृषि रिपोर्ट PDF सहेजें / प्रिंट करें"
            }
        };

        function setLang(lang) {
            localStorage.setItem('crop_lang', lang);
            ['en', 'kn', 'hi'].forEach(l => document.getElementById('btn-' + l).classList.toggle('active', l === lang));
            const dict = I18N[lang] || I18N.en;
            document.querySelectorAll('[data-i18n]').forEach(el => {
                const key = el.getAttribute('data-i18n');
                if (dict[key]) el.textContent = dict[key];
            });
        }
        setLang(localStorage.getItem('crop_lang') || 'en');

        const PRESETS = {
            alluvial: { N: 95, P: 45, K: 45, ph: 6.8 },
            black:    { N: 60, P: 40, K: 80, ph: 7.5 },
            red:      { N: 50, P: 35, K: 35, ph: 6.0 },
            laterite: { N: 100, P: 50, K: 45, ph: 5.8 }
        };

        function toggleSoilMenu() {
            const menu = document.getElementById('soilMenu');
            menu.style.display = menu.style.display === 'block' ? 'none' : 'block';
        }

        function selectSoilPreset(key, label) {
            document.getElementById('soilMenu').style.display = 'none';
            if (!PRESETS[key]) return;
            document.getElementById('soilTriggerLabel').textContent = label;
            document.getElementById('nField').value = PRESETS[key].N;
            document.getElementById('pField').value = PRESETS[key].P;
            document.getElementById('kField').value = PRESETS[key].K;
            document.getElementById('phField').value = PRESETS[key].ph;
        }

        function applyWeatherResponse(data) {
            const status = document.getElementById('weatherStatus');
            const alertBox = document.getElementById('fieldAlertBox');
            document.getElementById('tempField').value = data.temperature;
            document.getElementById('humField').value = data.humidity;
            document.getElementById('rainField').value = data.rainfall;
            document.getElementById('locationHidden').value = data.location || '';
            status.textContent = `Loaded live temp, humidity & 90-day rainfall for ${data.location}.`;
            if (data.field_alert) {
                alertBox.textContent = data.field_alert;
                alertBox.style.display = "block";
                document.getElementById('fieldAlertHidden').value = data.field_alert;
            }
        }

        async function autoFillWeather() {
            const city = document.getElementById('cityInput').value.trim();
            const status = document.getElementById('weatherStatus');
            if (!city) return;
            status.textContent = "Fetching live climate, satellite soil moisture & 90-day rainfall...";
            try {
                const res = await fetch(`/weather?city=${encodeURIComponent(city)}`);
                const data = await res.json();
                if (!res.ok) {
                    status.textContent = data.error || "Could not fetch weather.";
                    return;
                }
                applyWeatherResponse(data);
            } catch (e) {
                status.textContent = "Network error while fetching weather.";
            }
        }

        function autoFillGPS() {
            const status = document.getElementById('weatherStatus');
            if (!navigator.geolocation) {
                status.textContent = "GPS is not supported by your browser.";
                return;
            }
            status.textContent = "Detecting your GPS coordinates...";
            navigator.geolocation.getCurrentPosition(async pos => {
                const { latitude, longitude } = pos.coords;
                cityInput.value = `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`;
                status.textContent = "Fetching live climate & satellite soil moisture for your GPS field...";
                try {
                    const res = await fetch(`/weather?lat=${latitude}&lon=${longitude}`);
                    const data = await res.json();
                    if (!res.ok) {
                        status.textContent = data.error || "Could not fetch GPS weather.";
                        return;
                    }
                    applyWeatherResponse(data);
                } catch (e) {
                    status.textContent = "Network error while fetching GPS weather.";
                }
            }, () => {
                status.textContent = "Location permission denied. Please allow GPS access or type a city.";
            }, { enableHighAccuracy: false, timeout: 20000, maximumAge: 60000 });
        }
    </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    if not session.get("user_id") and not session.get("is_guest"):
        return redirect(url_for("login"))

    if request.method == "POST":
        field_alert = request.form.get("field_alert", "").strip()
        location_label = request.form.get("location_label", "").strip()
        errors = []
        try:
            vals = {
                "N": float(request.form["N"]),
                "P": float(request.form["P"]),
                "K": float(request.form["K"]),
                "temperature": float(request.form["temperature"]),
                "humidity": float(request.form["humidity"]),
                "ph": float(request.form["ph"]),
                "rainfall": float(request.form["rainfall"]),
            }
            acres = float(request.form.get("acres", 1.0))
        except ValueError:
            session["result_data"] = {"errors": ["Invalid input detected. Please enter valid numeric values for all fields."]}
            return redirect(url_for("home"))

        if acres <= 0 or acres > 10000:
            errors.append("Land area must be between 0.1 and 10,000 acres.")
        if vals["N"] < 0 or vals["N"] > 150:
            errors.append(f"Nitrogen ({vals['N']} ppm) must be between 0 and 150 ppm.")
        if vals["P"] < 0 or vals["P"] > 200:
            errors.append(f"Phosphorus ({vals['P']} ppm) must be between 0 and 200 ppm.")
        if vals["K"] < 0 or vals["K"] > 800:
            errors.append(f"Potassium ({vals['K']} ppm) must be between 0 and 800 ppm.")
        if vals["N"] == 0 and vals["P"] == 0 and vals["K"] == 0:
            errors.append("All soil nutrients (N, P, K) are 0. Add nutrients to grow crops.")
        if vals["ph"] < 3.5 or vals["ph"] > 9.5:
            errors.append(f"Soil pH ({vals['ph']}) must be between 3.5 and 9.5.")
        if vals["temperature"] <= 0 or vals["temperature"] > 50:
            errors.append(f"Temperature ({vals['temperature']}°C) must be between 1°C and 50°C.")
        if vals["humidity"] <= 0 or vals["humidity"] > 100:
            errors.append(f"Humidity ({vals['humidity']}%) must be between 1% and 100%.")
        if vals["rainfall"] <= 0 or vals["rainfall"] > 500:
            errors.append(f"Rainfall ({vals['rainfall']} mm) must be between 1 mm and 500 mm.")

        if errors:
            session["result_data"] = {"errors": errors, "vals": vals, "acres": acres, "field_alert": field_alert, "location_label": location_label}
            return redirect(url_for("home"))

        features_df = pd.DataFrame([[vals[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
        probs = model.predict_proba(features_df)[0]
        top_indices = np.argsort(probs)[::-1][:3]
        best_idx = top_indices[0]

        prediction = str(model.classes_[best_idx])
        top_crops = [(str(model.classes_[i]), round(float(probs[i]) * 100, 1)) for i in top_indices]
        econ_rows = build_economics(top_crops, acres)
        crop_season, nutrient_tip, rotation_plan = analyze_agronomy(prediction, vals)

        sv = explainer.shap_values(features_df)
        if isinstance(sv, list):
            class_shap = sv[best_idx][0]
        elif sv.ndim == 3:
            class_shap = sv[0, :, best_idx]
        else:
            class_shap = sv[0]

        impacts = [(FEATURE_COLS[i], max(float(class_shap[i]), 0.0)) for i in range(len(FEATURE_COLS))]
        impacts.sort(key=lambda x: x[1], reverse=True)
        max_impact = max((v for _, v in impacts), default=1.0) or 1.0
        shap_drivers = [
            (feat, round(val, 3), int((val / max_impact) * 100))
            for feat, val in impacts[:3]
        ]

        d1, d2 = shap_drivers[0][0], shap_drivers[1][0]
        risks = []
        if vals["ph"] < 5.5 or vals["ph"] > 7.8:
            risks.append(f"Soil pH ({vals['ph']}) is near extreme bounds—consider lime or gypsum soil testing.")
        if vals["rainfall"] < 80:
            risks.append(f"Low seasonal rainfall ({vals['rainfall']} mm) means supplemental irrigation will be needed.")
        risk_msg = " ".join(risks) if risks else "Climate moisture and soil pH sit well within a healthy growing range."

        advisor_note = (
            f"{prediction.capitalize()} ranked #1 ({top_crops[0][1]}% confidence) primarily driven by "
            f"{d1} ({vals[d1]}) and {d2} ({vals[d2]}). {risk_msg}"
        )

        # Save prediction to SQLite for logged-in users
        if session.get("user_id"):
            with get_db() as conn:
                conn.execute(
                    """
                    INSERT INTO predictions (
                        user_id, created_at, location, n_val, p_val, k_val, ph_val,
                        temp_val, hum_val, rain_val, acres, top_crop, confidence, gross_inr
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session["user_id"],
                        datetime.now().strftime("%d %b %Y, %I:%M %p"),
                        location_label,
                        vals["N"], vals["P"], vals["K"], vals["ph"],
                        vals["temperature"], vals["humidity"], vals["rainfall"],
                        acres, prediction, top_crops[0][1], econ_rows[0]["gross_inr"]
                    )
                )

        session["result_data"] = {
            "prediction": prediction,
            "econ_rows": econ_rows,
            "shap_drivers": shap_drivers,
            "crop_season": crop_season,
            "nutrient_tip": nutrient_tip,
            "rotation_plan": rotation_plan,
            "advisor_note": advisor_note,
            "vals": vals,
            "acres": acres,
            "field_alert": field_alert,
            "location_label": location_label,
            "errors": [],
        }
        return redirect(url_for("home"))

    history = []
    if session.get("user_id"):
        with get_db() as conn:
            history = conn.execute(
                "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 20",
                (session["user_id"],)
            ).fetchall()

    data = session.pop("result_data", {})
    blank_vals = {"N": "", "P": "", "K": "", "temperature": "", "humidity": "", "ph": "", "rainfall": ""}
    return render_template_string(
        HTML_TEMPLATE,
        user_name=session.get("user_name", "Farmer"),
        user_contact=session.get("user_contact", ""),
        is_guest=session.get("is_guest", False),
        history=history,
        prediction=data.get("prediction"),
        econ_rows=data.get("econ_rows", []),
        shap_drivers=data.get("shap_drivers", []),
        crop_season=data.get("crop_season", ""),
        nutrient_tip=data.get("nutrient_tip", ""),
        rotation_plan=data.get("rotation_plan", ""),
        advisor_note=data.get("advisor_note", ""),
        vals=data.get("vals", blank_vals),
        acres=data.get("acres", 1.0),
        field_alert=data.get("field_alert", ""),
        location_label=data.get("location_label", ""),
        errors=data.get("errors", []),
    )


if __name__ == "__main__":
    app.run(debug=True)