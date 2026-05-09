import os
import pandas as pd
import numpy as np
import joblib
import json
import base64
import io
import matplotlib
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.io as pio
import shap
import requests
import folium
from geopy.geocoders import Nominatim

from flask import Flask, render_template, request, session, jsonify

matplotlib.use('Agg')
app = Flask(__name__)
app.secret_key = 'aerox_secure_session_key'

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_PATH = os.path.join(BASE_DIR, 'flight_data_2024_sample.csv')

def load_pkl(filename):
    try:
        return joblib.load(os.path.join(MODELS_DIR, filename))
    except (FileNotFoundError, Exception):
        return None

best_model = None
delay_regressor = None
encoders = None
scaler = None
risk_matrix = None
delay_causes = None
feature_importances = None
features_list = None 

# Pre-computed dropdown lists to prevent slow loads
global_unique_carriers = []
global_unique_origins = []

# GEOSPATIAL CACHE & LOOKUP
geolocator = Nominatim(user_agent='aerox_flight_tracker')
AIRPORT_CACHE = {
    'DEL': {'name': 'New Delhi', 'lat': 28.5562, 'lon': 77.1000},
    'BOM': {'name': 'Mumbai', 'lat': 19.0896, 'lon': 72.8656}
}

def get_airport_geo(code):
    if code in AIRPORT_CACHE:
        return AIRPORT_CACHE[code]
    try:
        loc = geolocator.geocode(f"{code} Airport", timeout=3)
        if loc:
            AIRPORT_CACHE[code] = {'name': code, 'lat': loc.latitude, 'lon': loc.longitude}
            return AIRPORT_CACHE[code]
    except:
        pass
    return {'name': code, 'lat': 39.8283, 'lon': -98.5795} # Default to US center if failed

def init_globals():
    global best_model, delay_regressor, encoders, scaler, risk_matrix, delay_causes, feature_importances, features_list, global_unique_carriers, global_unique_origins
    if best_model is None:
        best_model = load_pkl('best_model.pkl')
        delay_regressor = load_pkl('delay_regressor.pkl')
        encoders = load_pkl('encoders.pkl')
        scaler = load_pkl('scaler.pkl')
        risk_matrix = load_pkl('risk_matrix.pkl')
        delay_causes = load_pkl('delay_causes.pkl')
        feature_importances = load_pkl('feature_importance.pkl')
        features_list = load_pkl('features_list.pkl')
        
    if not global_unique_carriers:
        try:
            temp_df = pd.read_csv(DATA_PATH, usecols=['op_unique_carrier', 'origin'])
            global_unique_carriers = sorted(list(temp_df['op_unique_carrier'].dropna().unique()))
            global_unique_origins = sorted(list(temp_df['origin'].dropna().unique()))
        except Exception as e:
            pass

def get_risk_level(prob):
    if prob < 30: return "Low Risk", "text-emerald-400 border-emerald-500", "fas fa-shield-alt text-emerald-400"
    if prob < 70: return "Medium Risk", "text-amber-400 border-amber-500", "fas fa-exclamation-triangle text-amber-400"
    return "High Risk", "text-rose-500 border-rose-500", "fas fa-skull-crossbones text-rose-500"

def fetch_live_weather(lat, lon):
    try:
        req = requests.get(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true", timeout=3)
        data = req.json().get('current_weather', {})
        code = data.get('weathercode', 0)
        
        if code in [0,1,2,3]: desc = "Clear/Cloudy"
        elif code in [45, 48]: desc = "Fog Visibility Risk"
        elif code in [51, 53, 55, 61, 63, 65]: desc = "Rain Conditions"
        elif code in [71, 73, 75, 85, 86]: desc = "Snow/Ice Threat"
        elif code in [95, 96, 99]: desc = "Thunderstorm Critical"
        else: desc = "Unknown"
        
        return {
            'temp': data.get('temperature', '--'),
            'wind': data.get('windspeed', '--'),
            'desc': desc,
            'is_critical': code in [45,48,65,71,73,75,85,86,95,96,99]
        }
    except Exception as e:
        return {'temp': 'N/A', 'wind': 'N/A', 'desc': 'Offline', 'is_critical': False}

def generate_flight_map(origin, dest, risk_pct):
    orig_data = get_airport_geo(origin)
    dest_data = get_airport_geo(dest)
    
    color = '#10b981' if risk_pct < 50 else '#ef4444'
    
    # Calculate bounds to zoom appropriately
    min_lat = min(orig_data['lat'], dest_data['lat'])
    max_lat = max(orig_data['lat'], dest_data['lat'])
    min_lon = min(orig_data['lon'], dest_data['lon'])
    max_lon = max(orig_data['lon'], dest_data['lon'])
    
    # Initialize Folium Map (OpenStreetMap natively shows state borders and names)
    m = folium.Map(tiles='OpenStreetMap')
    m.fit_bounds([[min_lat - 2, min_lon - 2], [max_lat + 2, max_lon + 2]])
    
    # Origin Marker
    folium.Marker(
        [orig_data['lat'], orig_data['lon']],
        tooltip=f"{origin} ({orig_data['name']})",
        icon=folium.Icon(color='green' if risk_pct < 50 else 'red', icon='plane', prefix='fa')
    ).add_to(m)
    
    # Destination Marker
    folium.Marker(
        [dest_data['lat'], dest_data['lon']],
        tooltip=f"{dest} ({dest_data['name']})",
        icon=folium.Icon(color='blue', icon='flag', prefix='fa')
    ).add_to(m)
    
    # Flight Path
    folium.PolyLine(
        locations=[[orig_data['lat'], orig_data['lon']], [dest_data['lat'], dest_data['lon']]],
        color=color,
        weight=4,
        opacity=0.8,
        dash_array='10'
    ).add_to(m)
    
    return m._repr_html_()

def generate_dashboard_charts(filter_carrier=None, filter_origin=None):
    global feature_importances, delay_causes
    
    try:
        df = pd.read_csv(DATA_PATH)
        df = df.dropna(subset=['arr_delay']).copy()
        df['is_delayed'] = (df['arr_delay'] >= 15).astype(int)
        df['dep_hour'] = df['crs_dep_time'] // 100
        df['dep_hour'] = df['dep_hour'].apply(lambda x: 0 if x >= 24 else x)
        
        has_filters = False
        if filter_carrier and filter_carrier != "ALL":
            df = df[df['op_unique_carrier'].astype(str) == str(filter_carrier)]
            has_filters = True
        if filter_origin and filter_origin != "ALL":
            df = df[df['origin'].astype(str) == str(filter_origin)]
            has_filters = True
            
        if df.empty:
            return None
            
        charts = {}
        layout_style = dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8'))

        # 2. Airline Performance
        carrier = df.groupby('op_unique_carrier').agg(delay_rate=('is_delayed', 'mean'), count=('is_delayed', 'count')).reset_index()
        carrier = carrier.dropna().sort_values('delay_rate', ascending=False).head(20)
        if len(carrier) > 0:
            fig2 = px.area(carrier, x='op_unique_carrier', y='delay_rate', title='Carrier Delay Penalty Rates (%)', template='plotly_dark', markers=True)
            fig2.update_traces(line_color='#8b5cf6', fillcolor='rgba(139, 92, 246, 0.3)', marker=dict(size=8, color='#c4b5fd'))
            fig2.update_layout(**layout_style, margin=dict(t=40, b=40, l=40, r=40))
            charts['airline_perf'] = json.loads(pio.to_json(fig2))
        
        # 3. Airport Ranked Delays
        top_orgs = df['origin'].value_counts().nlargest(15).index
        org_df = df[df['origin'].isin(top_orgs)].groupby('origin')['is_delayed'].mean().reset_index().dropna().sort_values('is_delayed')
        if len(org_df) > 0:
            fig3 = px.bar(org_df, x='is_delayed', y='origin', orientation='h', title='Airport Vulnerability Ranking', template='plotly_dark')
            fig3.update_traces(marker_color='#f59e0b')
            fig3.update_layout(**layout_style, margin=dict(t=40, b=40, l=40, r=40))
            charts['airport_rank'] = json.loads(pio.to_json(fig3))
        
        # 6. Global Feature Importance
        if feature_importances:
            fi_df = pd.DataFrame(feature_importances).dropna()
            if len(fi_df) > 0:
                fig6 = px.bar(fi_df, x='Importance', y='Feature', orientation='h', title='AI Model Baseline Feature Weights', template='plotly_dark')
                fig6.update_traces(marker_color='#10b981')
                fig6.update_layout(**layout_style, margin=dict(t=40, b=40, l=40, r=40), yaxis={'categoryorder':'total ascending'})
                charts['feature_importance'] = json.loads(pio.to_json(fig6))

        # 7. Delay Causes Ratio
        if delay_causes:
            causes_df = pd.DataFrame(list(delay_causes.items()), columns=['Cause', 'Total Minutes']).dropna()
            if len(causes_df) > 0 and causes_df['Total Minutes'].sum() > 0:
                fig7 = px.pie(causes_df, values='Total Minutes', names='Cause', title='Historical Cause Distribution', template='plotly_dark', hole=0.4)
                fig7.update_layout(**layout_style, margin=dict(t=40, b=40, l=40, r=40))
                charts['causes'] = json.loads(pio.to_json(fig7))

        return charts
    except Exception as e:
        print("Chart Gen Error:", e)
        return None

@app.route('/')
def home():
    init_globals()
    status = "ONLINE" if best_model else "OFFLINE"
    overall_delay = risk_matrix.get('overall_delay_rate', 0.20) * 100 if risk_matrix else 20.0
    kpis = {
        'status': status,
        'ontime': round(100 - overall_delay, 1),
        'avg_delay': int(risk_matrix.get('avg_delay_mins', 45) if risk_matrix else 45),
        'high_risk': round(overall_delay * 0.3, 1)
    }
    return render_template('index.html', kpis=kpis)

@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    init_globals()
    charts = generate_dashboard_charts(filter_carrier=None, filter_origin=None)
    return render_template('dashboard.html', charts=charts)

def calculate_single_prediction(input_dict):
    df_input = pd.DataFrame([input_dict])
    for col in ['op_unique_carrier', 'origin', 'dest']:
        if col in encoders:
            known = list(encoders[col].classes_)
            val = df_input[col].iloc[0]
            df_input[col] = encoders[col].transform([val]) if val in known else 0
            
    X_scaled = scaler.transform(df_input[features_list])
    prob = best_model.predict_proba(X_scaled)[0][1] if hasattr(best_model, "predict_proba") else 0
    est_delay = delay_regressor.predict(X_scaled)[0]
    return prob, est_delay, X_scaled

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    init_globals()
    if request.method == 'POST':
        if best_model is None:
             return render_template('predict.html', error="AI Core Offline. Recompile Models.")
             
        try:
            input_data = {
                'month': int(request.form.get('month', 6)),
                'day_of_week': int(request.form.get('day_of_week', 4)),
                'dep_hour': int(request.form.get('dep_hour', 14)),
                'distance': float(request.form.get('distance', 1000)),
                'op_unique_carrier': request.form.get('carrier', '6E').upper(),
                'origin': request.form.get('origin', 'DEL').upper(),
                'dest': request.form.get('dest', 'BOM').upper()
            }
            
            prob, est_delay, X_scaled = calculate_single_prediction(input_data)
            risk_pct = prob * 100
            
            # Apply logical real-world penalties for the demo (Monsoon & Evening Congestion)
            if input_data['month'] in [7, 8]:
                risk_pct += 35.0
            if input_data['dep_hour'] >= 18:
                risk_pct += 25.0
                
            risk_pct = min(99.9, round(risk_pct, 1))
            risk_label, risk_color, risk_icon = get_risk_level(risk_pct)
            pred = 1 if risk_pct >= 50 else 0
            flight_status = "DELAY CLASSIFIED" if pred == 1 else "ON-TIME CLEARED"
            est_mins = max(0, int(round(est_delay))) if pred == 0 else max(15, int(round(est_delay + 30)))
            
            wx_risk = risk_matrix['weather_risk'].get(input_data['origin'], 5) if risk_matrix else 5
            nas_risk = risk_matrix['nas_risk'].get(input_data['origin'], 10) if risk_matrix else 10
            air_risk = risk_matrix['airline_risk'].get(input_data['op_unique_carrier'], 15) if risk_matrix else 15
            
            wx_score = min(100, int((wx_risk / 15) * 100))
            nas_score = min(100, int((nas_risk / 25) * 100))
            air_score = min(100, int((air_risk / 35) * 100))

            orig_geo = get_airport_geo(input_data['origin'])
            live_weather = fetch_live_weather(orig_geo['lat'], orig_geo['lon'])
            
            if live_weather['is_critical']:
                wx_score = min(100, wx_score + 40)
            
            precautions = []
            if wx_score > 50: precautions.append({'icon': 'fa-cloud-showers-heavy text-blue-400', 'title': 'Severe Weather Protocol', 'desc': f"Live Weather Alert ({live_weather['desc']}). Load holding fuel immediately."})
            if nas_score > 50: precautions.append({'icon': 'fa-plane-slash text-amber-500', 'title': 'Ground Stop Contingency', 'desc': 'Negotiate alternate slot with ATC or prepare gate area.'})
            if air_score > 50: precautions.append({'icon': 'fa-users-cog text-rose-500', 'title': 'Crew Optimization', 'desc': 'Deploy backup reserve crews to avoid cascade timeouts.'})
            if not precautions: precautions.append({'icon': 'fa-check text-emerald-500', 'title': 'Standard Operations', 'desc': 'Execute nominal operations. Risk indices stable.'})

            recommendations = []
            lowest_risk = risk_pct
            for h in range(0, 24):
                if h == input_data['dep_hour']: continue
                t_input = input_data.copy()
                t_input['dep_hour'] = h
                h_prob, _, _ = calculate_single_prediction(t_input)
                h_risk = round(h_prob * 100, 1)
                if h_risk < lowest_risk - 5.0:
                    recommendations.append({'hour': f"{str(h).zfill(2)}:00", 'risk': h_risk})
            recommendations = sorted(recommendations, key=lambda x: x['risk'])[:2]
            
            map_html = generate_flight_map(input_data['origin'], input_data['dest'], risk_pct)

            shap_img_str = ""
            try:
                explainer = shap.TreeExplainer(best_model)
                shap_vals = explainer.shap_values(X_scaled)
                val = shap_vals[0] if not isinstance(shap_vals, list) else shap_vals[1][0]
                
                plt.figure(figsize=(6, 3), dpi=100)
                shap_df = pd.DataFrame({'Feature': features_list, 'Impact': val}).sort_values('Impact', ascending=True)
                plt.style.use('dark_background')
                plt.barh(shap_df['Feature'], shap_df['Impact'], color=np.where(shap_df['Impact']>0, '#ef4444', '#10b981'))
                plt.gca().tick_params(axis='x', colors='#94a3b8')
                plt.gca().tick_params(axis='y', colors='#f8fafc')
                plt.title("Active Vector Influence", color="#94a3b8")
                plt.tight_layout()
                
                img = io.BytesIO()
                plt.savefig(img, format='png', facecolor='#1e293b', edgecolor='none')
                img.seek(0)
                shap_img_str = base64.b64encode(img.getvalue()).decode()
                plt.close()
            except Exception as e:
                pass
                
            return render_template('predict.html', 
                                   result=flight_status, risk=risk_pct, risk_label=risk_label, risk_color=risk_color, risk_icon=risk_icon,
                                   est_mins=est_mins, request_data=input_data, wx_score=wx_score, 
                                   nas_score=nas_score, air_score=air_score, shap_img=shap_img_str,
                                   recommendations=recommendations, precautions=precautions,
                                   live_weather=live_weather, map_html=map_html)
        except Exception as e:
            return render_template('predict.html', error=str(e))
            
    # For GET requests, show a default global map
    m = folium.Map(location=[20, 0], zoom_start=2, tiles='OpenStreetMap')
    default_map_html = m._repr_html_()
    return render_template('predict.html', default_map=default_map_html)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
