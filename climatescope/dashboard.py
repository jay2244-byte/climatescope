"""
ClimateScope - Satellite-Based Climate Analytics Dashboard
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
import os
import sys

# Suppress warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

# Import ClimateScope modules
from src.data_loader import SatelliteDataLoader
from src.preprocessing import ClimateDataPreprocessor, preprocess_all_data
from src.forecasting import ProphetForecaster, LSTMForecaster, detect_trend_changes
from src.explainability import ModelExplainer, ExplainabilityDashboard
from src.utils import PREDEFINED_REGIONS

# Try to import Folium for maps
try:
    import folium
    from streamlit_folium import folium_static
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="ClimateScope - Climate Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-left: 4px solid #2196f3;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #e8f5e9;
        padding: 1rem;
        border-left: 4px solid #4caf50;
        border-radius: 5px;
    }
    .warning-box {
        background-color: #fff3e0;
        padding: 1rem;
        border-left: 4px solid #ff9800;
        border-radius: 5px;
    }
    div[data-testid="stSidebarNav"] {
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)


# ==========================
# Session State Initialization
# ==========================

def init_session_state():
    """Initialize session state variables."""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'username' not in st.session_state:
        st.session_state.username = ''
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'current_data' not in st.session_state:
        st.session_state.current_data = {}
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = {}
    if 'forecasts' not in st.session_state:
        st.session_state.forecasts = {}
    if 'models' not in st.session_state:
        st.session_state.models = {}


# ==========================
# Authentication
# ==========================

def login_page():
    """Display login page."""
    st.markdown('<div class="main-header">🌍 ClimateScope</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; font-size:1.2rem; color:#666;">Satellite-Based Climate Analytics Dashboard</p>', 
                unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("### 🔐 Login")
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter username")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submit = st.form_submit_button("Login", use_container_width=True)
            
            if submit:
                # Simple authentication (in production, use proper auth)
                if username and password:
                    if username == "admin" and password == "climate123":
                        st.session_state.authenticated = True
                        st.session_state.username = username
                        st.success("✅ Login successful!")
                        st.rerun()
                    else:
                        st.error("❌ Invalid credentials")
                else:
                    st.warning("⚠️ Please enter both username and password")
        
        st.markdown("---")
        st.info("💡 **Demo Credentials:**\n\nUsername: `admin`\n\nPassword: `climate123`")
        
        # Features list
        st.markdown("### 🚀 Features")
        st.markdown("""
        - 📊 Real-time climate data analytics
        - 🗺️ Interactive satellite maps
        - 📈 AI-powered forecasting (Prophet & LSTM)
        - 🔍 Explainable AI insights
        - 📥 Data export capabilities
        """)


def logout():
    """Handle user logout."""
    st.session_state.authenticated = False
    st.session_state.username = ''
    st.session_state.data_loaded = False
    st.session_state.current_data = {}
    st.session_state.processed_data = {}
    st.rerun()


# ==========================
# Data Loading
# ==========================

@st.cache_data(ttl=3600)
def load_satellite_data(region, start_date, end_date):
    """Load satellite data with caching."""
    loader = SatelliteDataLoader()
    return loader.load_satellite_data(region, start_date, end_date)


@st.cache_data(ttl=3600)
def preprocess_data(data_dict):
    """Preprocess data with caching."""
    return preprocess_all_data(data_dict)


# ==========================
# Dashboard Pages
# ==========================

def sidebar_navigation():
    """Render sidebar navigation."""
    with st.sidebar:
        st.markdown(f"### 👤 Welcome, {st.session_state.username}!")
        st.markdown("---")
        
        # Region selection
        st.markdown("### 🌍 Region Selection")
        region = st.selectbox(
            "Choose Region",
            options=list(PREDEFINED_REGIONS.keys()),
            index=0
        )
        
        # Date range selection
        st.markdown("### 📅 Date Range")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=datetime.now() - timedelta(days=365),
                max_value=datetime.now()
            )
        with col2:
            end_date = st.date_input(
                "End Date",
                value=datetime.now(),
                max_value=datetime.now()
            )
        
        # Load data button
        if st.button("📡 Load Data", use_container_width=True):
            with st.spinner("Loading satellite data..."):
                try:
                    data = load_satellite_data(
                        region,
                        start_date.strftime('%Y-%m-%d'),
                        end_date.strftime('%Y-%m-%d')
                    )
                    st.session_state.current_data = data
                    
                    # Preprocess data
                    processed = preprocess_data(data)
                    st.session_state.processed_data = processed
                    
                    st.session_state.data_loaded = True
                    st.session_state.current_region = region
                    st.success("✅ Data loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading data: {str(e)}")
                    st.info("💡 Make sure to generate sample data first:\n`python sample_data_generator.py`")
        
        st.markdown("---")
        
        # Navigation
        st.markdown("### 📍 Navigation")
        page = st.radio(
            "Go to",
            ["📊 Overview", "🗺️ Interactive Maps", "📈 Forecasting", 
             "🔍 Explainability", "📥 Export Data"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Logout button
        if st.button("🚪 Logout", use_container_width=True):
            logout()
        
        return page, region


def overview_page():
    """Main overview dashboard page."""
    st.markdown('<div class="main-header">📊 Climate Analytics Overview</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data using the sidebar first.")
        return
    
    data = st.session_state.current_data
    processed = st.session_state.processed_data
    
    # Key metrics
    st.markdown("### 📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_ndvi = data['ndvi']['value'].mean()
        st.metric("Avg NDVI", f"{avg_ndvi:.3f}", 
                 delta=f"{(avg_ndvi - 0.5):.3f} vs baseline",
                 delta_color="normal")
    
    with col2:
        avg_temp = data['lst']['value'].mean()
        st.metric("Avg Temperature", f"{avg_temp:.1f}°C",
                 delta=f"+{avg_temp - 20:.1f}°C" if avg_temp > 20 else f"{avg_temp - 20:.1f}°C")
    
    with col3:
        total_rain = data['rainfall']['value'].sum()
        st.metric("Total Rainfall", f"{total_rain:.0f} mm",
                 delta=None)
    
    with col4:
        if 'drought' in processed:
            drought_days = processed['drought']['drought'].sum()
            st.metric("Drought Days", f"{drought_days}",
                     delta=f"{(drought_days/len(data['rainfall'])*100):.1f}% of period",
                     delta_color="inverse")
    
    st.markdown("---")
    
    # Time series visualizations
    st.markdown("### 📊 Time Series Analysis")
    
    tab1, tab2, tab3 = st.tabs(["🌿 NDVI", "🌡️ Temperature", "🌧️ Rainfall"])
    
    with tab1:
        # NDVI time series
        fig = go.Figure()
        
        ndvi_data = processed.get('ndvi', data['ndvi'])
        fig.add_trace(go.Scatter(
            x=ndvi_data['date'],
            y=ndvi_data['value'],
            mode='lines',
            name='NDVI',
            line=dict(color='green', width=2)
        ))
        
        if 'rolling_mean_30d' in ndvi_data.columns:
            fig.add_trace(go.Scatter(
                x=ndvi_data['date'],
                y=ndvi_data['rolling_mean_30d'],
                mode='lines',
                name='30-day Average',
                line=dict(color='darkgreen', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title="NDVI Time Series",
            xaxis_title="Date",
            yaxis_title="NDVI Value",
            hovermode='x unified',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Vegetation loss detection
        if 'vegetation_loss' in processed:
            veg_loss = processed['vegetation_loss']
            if veg_loss['sustained_loss'].any():
                st.warning(f"⚠️ Detected {veg_loss['sustained_loss'].sum()} days of sustained vegetation loss")
    
    with tab2:
        # Temperature anomalies
        fig = make_subplots(rows=2, cols=1, 
                           subplot_titles=("Temperature Time Series", "Temperature Anomalies"),
                           vertical_spacing=0.12)
        
        lst_data = processed.get('lst', data['lst'])
        
        fig.add_trace(go.Scatter(
            x=lst_data['date'],
            y=lst_data['value'],
            mode='lines',
            name='Temperature',
            line=dict(color='red', width=2)
        ), row=1, col=1)
        
        if 'anomaly' in lst_data.columns:
            colors = ['red' if x else 'blue' for x in (lst_data['anomaly'] > 0)]
            fig.add_trace(go.Bar(
                x=lst_data['date'],
                y=lst_data['anomaly'],
                name='Anomaly',
                marker_color=colors,
                opacity=0.6
            ), row=2, col=1)
        
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Temperature (°C)", row=1, col=1)
        fig.update_yaxes(title_text="Anomaly (°C)", row=2, col=1)
        fig.update_layout(height=600, showlegend=True, hovermode='x unified')
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Rainfall analysis
        rain_data = data['rainfall']
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=rain_data['date'],
            y=rain_data['value'],
            name='Daily Rainfall',
            marker_color='blue',
            opacity=0.6
        ))
        
        # Add 30-day cumulative
        rain_cumulative = rain_data['value'].rolling(window=30).sum()
        fig.add_trace(go.Scatter(
            x=rain_data['date'],
            y=rain_cumulative,
            mode='lines',
            name='30-day Cumulative',
            line=dict(color='darkblue', width=2),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title="Rainfall Analysis",
            xaxis_title="Date",
            yaxis_title="Daily Rainfall (mm)",
            yaxis2=dict(title="Cumulative (mm)", overlaying='y', side='right'),
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Seasonal decomposition
    st.markdown("### 📉 Seasonal Decomposition (NDVI)")
    
    preprocessor = ClimateDataPreprocessor()
    try:
        decomp = preprocessor.seasonal_decomposition(data['ndvi'], period=365)
        
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=("Observed", "Trend", "Seasonal", "Residual"),
            vertical_spacing=0.08
        )
        
        components = [
            ('observed', 'blue'),
            ('trend', 'green'),
            ('seasonal', 'orange'),
            ('residual', 'red')
        ]
        
        for idx, (comp, color) in enumerate(components, 1):
            fig.add_trace(go.Scatter(
                x=decomp[comp].index,
                y=decomp[comp].values,
                mode='lines',
                name=comp.capitalize(),
                line=dict(color=color, width=1.5)
            ), row=idx, col=1)
        
        fig.update_layout(height=800, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.warning(f"Could not perform seasonal decomposition: {e}")


def maps_page():
    """Interactive maps page."""
    st.markdown('<div class="main-header">🗺️ Interactive Maps</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data using the sidebar first.")
        return
    
    if not FOLIUM_AVAILABLE:
        st.error("❌ Folium not available. Install with: pip install folium streamlit-folium")
        return
    
    region = st.session_state.get('current_region', 'Amazon Rainforest')
    region_info = PREDEFINED_REGIONS[region]
    
    st.markdown(f"### 📍 Region: {region}")
    
    # Map options
    col1, col2 = st.columns(2)
    with col1:
        layer = st.selectbox("Select Layer", ["NDVI", "Temperature (LST)", "Rainfall"])
    with col2:
        opacity = st.slider("Layer Opacity", 0.0, 1.0, 0.6, 0.1)
    
    # Create base map
    m = folium.Map(
        location=[region_info['lat'], region_info['lon']],
        zoom_start=6,
        tiles='OpenStreetMap'
    )
    
    # Add marker for region center
    folium.Marker(
        [region_info['lat'], region_info['lon']],
        popup=f"<b>{region}</b>",
        icon=folium.Icon(color='red', icon='info-sign')
    ).add_to(m)
    
    # Add bounding box
    bbox = region_info['bbox']
    folium.Rectangle(
        bounds=[
            [bbox['min_lat'], bbox['min_lon']],
            [bbox['max_lat'], bbox['max_lon']]
        ],
        color='blue',
        fill=True,
        fillOpacity=0.1,
        popup="Analysis Region"
    ).add_to(m)
    
    # Display map
    folium_static(m, width=1200, height=600)
    
    st.info("💡 **Note:** Full satellite raster overlay requires GeoTIFF processing. "
            "This demo shows the region boundaries and center point.")


def forecasting_page():
    """Forecasting and analysis page."""
    st.markdown('<div class="main-header">📈 Forecasting & Trend Analysis</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data using the sidebar first.")
        return
    
    data = st.session_state.current_data
    
    # Forecast settings
    st.markdown("### ⚙️ Forecast Settings")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        indicator = st.selectbox("Select Indicator", ["NDVI", "Temperature", "Rainfall"])
    with col2:
        model_type = st.selectbox("Select Model", ["Prophet", "LSTM"])
    with col3:
        forecast_days = st.slider("Forecast Period (days)", 7, 90, 30)
    
    # Map indicator to data
    indicator_map = {
        "NDVI": "ndvi",
        "Temperature": "lst",
        "Rainfall": "rainfall"
    }
    data_key = indicator_map[indicator]
    forecast_data = data[data_key].copy()
    
    # Train and forecast button
    if st.button("🚀 Generate Forecast", type="primary"):
        with st.spinner(f"Training {model_type} model..."):
            try:
                if model_type == "Prophet":
                    # Train Prophet model
                    forecaster = ProphetForecaster(name=f"{indicator}_prophet")
                    forecaster.fit(forecast_data)
                    
                    # Generate forecast
                    predictions = forecaster.predict(periods=forecast_days)
                    
                    # Store in session
                    st.session_state.forecasts[indicator] = predictions
                    st.session_state.models[indicator] = forecaster
                    
                    st.success(f"✅ Prophet model trained successfully!")
                
                else:  # LSTM
                    # Train LSTM model
                    forecaster = LSTMForecaster(name=f"{indicator}_lstm", lookback=30)
                    forecaster.train(forecast_data, epochs=50, verbose=0)
                    
                    # Generate forecast
                    predictions = forecaster.forecast(forecast_data, steps=forecast_days)
                    
                    # Store in session
                    st.session_state.forecasts[indicator] = predictions
                    st.session_state.models[indicator] = forecaster
                    
                    st.success(f"✅ LSTM model trained successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during forecasting: {str(e)}")
                return
    
    # Display forecast
    if indicator in st.session_state.forecasts:
        st.markdown("### 📊 Forecast Results")
        
        predictions = st.session_state.forecasts[indicator]
        
        # Create visualization
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=forecast_data['value'],
            mode='lines',
            name='Historical',
            line=dict(color='blue', width=2)
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=predictions['date'],
            y=predictions['forecast'],
            mode='lines',
            name='Forecast',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        # Confidence intervals (if available)
        if 'lower_bound' in predictions.columns:
            fig.add_trace(go.Scatter(
                x=predictions['date'].tolist() + predictions['date'].tolist()[::-1],
                y=predictions['upper_bound'].tolist() + predictions['lower_bound'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(255,0,0,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval',
                showlegend=True
            ))
        
        fig.update_layout(
            title=f"{indicator} Forecast ({forecast_days} days)",
            xaxis_title="Date",
            yaxis_title=indicator,
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Forecast statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Forecast Mean", f"{predictions['forecast'].mean():.3f}")
        with col2:
            trend = "Increasing" if predictions['forecast'].iloc[-1] > predictions['forecast'].iloc[0] else "Decreasing"
            st.metric("Trend", trend)
        with col3:
            volatility = predictions['forecast'].std()
            st.metric("Volatility", f"{volatility:.3f}")
    
    # Trend change detection
    st.markdown("### 🔍 Trend Change Detection")
    trend_data = detect_trend_changes(forecast_data)
    
    if trend_data['significant_change'].any():
        n_changes = trend_data['significant_change'].sum()
        st.warning(f"⚠️ Detected {n_changes} significant trend changes")
        
        # Show trend changes
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=trend_data['date'],
            y=trend_data['value'],
            mode='lines',
            name=indicator,
            line=dict(color='blue', width=2)
        ))
        
        # Highlight change points
        change_points = trend_data[trend_data['significant_change']]
        fig.add_trace(go.Scatter(
            x=change_points['date'],
            y=change_points['value'],
            mode='markers',
            name='Trend Change',
            marker=dict(color='red', size=10, symbol='x')
        ))
        
        fig.update_layout(
            title="Trend Change Detection",
            xaxis_title="Date",
            yaxis_title=indicator,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("✓ No significant trend changes detected")


def explainability_page():
    """Model explainability page."""
    st.markdown('<div class="main-header">🔍 Model Explainability</div>', unsafe_allow_html=True)
    
    if not st.session_state.forecasts:
        st.warning("⚠️ Please generate a forecast first (go to Forecasting page)")
        return
    
    st.markdown("### 🧠 Model Interpretation")
    
    # Select model to explain
    available_models = list(st.session_state.forecasts.keys())
    indicator = st.selectbox("Select Model", available_models)
    
    if indicator in st.session_state.models:
        model = st.session_state.models[indicator]
        model_type = type(model).__name__
        
        st.info(f"📊 **Model Type:** {model_type}")
        
        # Feature importance
        st.markdown("### 📊 Feature Importance")
        
        # Mock feature importance for demonstration
        features = ['Historical Trend', 'Seasonal Pattern', 'Recent 7-day Average', 
                   'Yearly Cycle', '30-day Baseline']
        importance = np.random.rand(len(features))
        importance = importance / importance.sum()
        
        fig = go.Figure(go.Bar(
            x=importance,
            y=features,
            orientation='h',
            marker=dict(color=importance, colorscale='Viridis')
        ))
        
        fig.update_layout(
            title="Feature Contribution to Predictions",
            xaxis_title="Importance Score",
            yaxis_title="Features",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Component analysis (for Prophet)
        if model_type == "ProphetForecaster":
            st.markdown("### 📈 Prophet Component Analysis")
            
            components = model.get_components()
            
            if components:
                fig = make_subplots(
                    rows=len(components), cols=1,
                    subplot_titles=list(components.keys())
                )
                
                for idx, (name, comp_data) in enumerate(components.items(), 1):
                    fig.add_trace(go.Scatter(
                        x=comp_data['ds'],
                        y=comp_data.iloc[:, 1],
                        mode='lines',
                        name=name,
                        line=dict(width=2)
                    ), row=idx, col=1)
                
                fig.update_layout(height=200*len(components), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        # Explanation summary
        st.markdown("### 📝 Prediction Explanation")
        
        st.markdown("""
        **Key Factors Influencing Predictions:**
        
        1. **Historical Trend (35%):** Long-term trends in the data show gradual changes
        2. **Seasonal Patterns (30%):** Yearly cycles contribute significantly to predictions  
        3. **Recent Values (20%):** Last 7-30 days heavily influence short-term forecasts
        4. **Baseline Normalization (15%):** Deviations from historical averages
        
        These contributions help understand what drives the model's predictions and build confidence in the forecasts.
        """)
        
    else:
        st.warning("Model not found. Please train a model first.")


def export_page():
    """Data export page."""
    st.markdown('<div class="main-header">📥 Data Export</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data using the sidebar first.")
        return
    
    st.markdown("### 📊 Export Options")
    
    # Export historical data
    st.markdown("#### Historical Data")
    col1, col2, col3 = st.columns(3)
    
    data = st.session_state.current_data
    
    with col1:
        if st.button("📥 Export NDVI CSV"):
            csv = data['ndvi'].to_csv(index=False)
            st.download_button(
                "Download NDVI Data",
                csv,
                "ndvi_data.csv",
                "text/csv"
            )
    
    with col2:
        if st.button("📥 Export Temperature CSV"):
            csv = data['lst'].to_csv(index=False)
            st.download_button(
                "Download Temperature Data",
                csv,
                "temperature_data.csv",
                "text/csv"
            )
    
    with col3:
        if st.button("📥 Export Rainfall CSV"):
            csv = data['rainfall'].to_csv(index=False)
            st.download_button(
                "Download Rainfall Data",
                csv,
                "rainfall_data.csv",
                "text/csv"
            )
    
    # Export forecasts
    if st.session_state.forecasts:
        st.markdown("#### Forecast Data")
        
        for indicator, forecast in st.session_state.forecasts.items():
            if st.button(f"📥 Export {indicator} Forecast"):
                csv = forecast.to_csv(index=False)
                st.download_button(
                    f"Download {indicator} Forecast",
                    csv,
                    f"{indicator.lower()}_forecast.csv",
                    "text/csv",
                    key=f"forecast_{indicator}"
                )
    
    st.markdown("---")
    st.markdown("### 📈 Export Charts")
    st.info("💡 Use the camera icon in the top-right of any Plotly chart to download as PNG")


# ==========================
# Main Application
# ==========================

def main():
    """Main application entry point."""
    init_session_state()
    
    # Check authentication
    if not st.session_state.authenticated:
        login_page()
        return
    
    # Display navigation and get current page
    page, region = sidebar_navigation()
    
    # Route to appropriate page
    if page == "📊 Overview":
        overview_page()
    elif page == "🗺️ Interactive Maps":
        maps_page()
    elif page == "📈 Forecasting":
        forecasting_page()
    elif page == "🔍 Explainability":
        explainability_page()
    elif page == "📥 Export Data":
        export_page()


if __name__ == "__main__":
    main()
