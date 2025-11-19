# 🌍 ClimateScope - Satellite-Based Climate Analytics Dashboard

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**A professional, AI-powered climate analytics platform for satellite data visualization, forecasting, and explainable insights.**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Architecture](#-architecture) • [Documentation](#-documentation)

</div>

---

## 📋 Overview

ClimateScope is a comprehensive satellite-based climate analytics dashboard that combines:
- **Real-time satellite data ingestion** (Google Earth Engine API + local fallback)
- **Advanced preprocessing** (NDVI, LST, rainfall analysis, anomaly detection)
- **AI-powered forecasting** (Facebook Prophet & LSTM neural networks)
- **Explainable AI** (SHAP & LIME for model interpretability)
- **Interactive visualization** (Streamlit dashboard with Plotly charts & Folium maps)

Perfect for climate researchers, data scientists, and environmental analysts looking for a production-ready climate monitoring solution.

---

## ✨ Features

### 📡 **Data Ingestion**
- Google Earth Engine API integration for MODIS NDVI, LST, and CHIRPS rainfall
- Automatic fallback to local GeoTIFF/CSV files
- Caching mechanism for efficient data retrieval
- Support for 5 predefined regions (Amazon, Sahara, India, Europe, California)

### 🔬 **Data Processing**
- NDVI time series generation with gap filling and smoothing
- Temperature anomaly detection (baseline comparison)
- Vegetation loss detection (trend-based)
- Seasonal decomposition (trend, seasonal, residual)
- Heat island detection (spatial clustering)
- Drought detection (multi-indicator: rainfall + NDVI)

### 🤖 **Machine Learning**
- **Facebook Prophet**: Trend forecasting with seasonality
- **LSTM Networks**: Deep learning for multivariate time series
- Anomaly period detection
- Confidence intervals for predictions
- Model persistence (save/load)

### 🔍 **Explainable AI**
- SHAP (SHapley Additive exPlanations) for LSTM models
- Prophet component analysis (trend, seasonality)
- Feature contribution visualizations
- Waterfall charts for prediction breakdown
- Interactive explanation dashboard

### 📊 **Dashboard**
- **Authentication**: Secure login system
- **Overview**: Key metrics, time series charts, seasonal decomposition
- **Interactive Maps**: Folium maps with layer overlays and time sliders
- **Forecasting**: 7-90 day forecasts with trend change detection
- **Explainability**: Model interpretation and feature importance
- **Export**: Download data and charts as CSV/PNG

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager
- (Optional) Google Earth Engine account for real satellite data

### Step 1: Clone Repository
```bash
git clone <your-repo-url>
cd climatescope
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Note:** If you encounter issues with `prophet` or `tensorflow`, install them separately:
```bash
# For Prophet (may require C++ compiler)
pip install prophet

# For TensorFlow (choose CPU or GPU version)
pip install tensorflow  # CPU version
# OR
pip install tensorflow-gpu  # GPU version
```

### Step 4: (Optional) Google Earth Engine Setup
If you want to use real satellite data:

1. Sign up at [Google Earth Engine](https://earthengine.google.com/)
2. Authenticate:
```bash
earthengine authenticate
```

---

## 📖 Usage

### Quick Start (with Sample Data)

#### 1. Generate Sample Data
```bash
python sample_data_generator.py
```

This creates realistic sample datasets for all 5 predefined regions in `data/samples/`.

#### 2. Launch Dashboard
```bash
streamlit run dashboard.py
```

#### 3. Login
- **Username:** `admin`
- **Password:** `climate123`

#### 4. Explore
- Select a region from the sidebar
- Choose date range
- Click "📡 Load Data"
- Navigate through different pages (Overview, Maps, Forecasting, etc.)

### Using Google Earth Engine (Real Data)

If you have GEE authenticated:

1. The dashboard will automatically detect GEE availability
2. Select region and date range  
3. Data will be fetched from MODIS and CHIRPS datasets
4. Fallback to local data if GEE fails

---

## 🏗️ Architecture

```
climatescope/
├── src/
│   ├── data_loader.py          # Satellite data ingestion (GEE + local)
│   ├── preprocessing.py         # Data cleaning & feature engineering
│   ├── forecasting.py          # Prophet + LSTM models
│   ├── explainability.py       # SHAP + LIME integration
│   └── utils.py                # Helper functions
├── data/
│   ├── samples/                # Sample CSV files
│   └── cache/                  # Cached processed data
├── models/
│   └── saved_models/           # Trained LSTM models
├── dashboard.py                # Main Streamlit application
├── sample_data_generator.py   # Sample data generation
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

### Module Overview

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `data_loader.py` | Data ingestion | `load_satellite_data()`, GEE API wrapper |
| `preprocessing.py` | Data processing | `generate_ndvi_timeseries()`, `detect_drought_periods()` |
| `forecasting.py` | ML forecasting | `ProphetForecaster`, `LSTMForecaster` |
| `explainability.py` | Model interpretation | `explain_lstm_prediction()`, `plot_shap_summary()` |
| `dashboard.py` | Web UI | Streamlit pages, visualization |

---

## 📚 Documentation

### Data Sources

**When using Google Earth Engine:**
- **NDVI:** MODIS/006/MOD13A2 (16-day composite, 1km resolution)
- **LST:** MODIS/006/MOD11A2 (8-day composite, 1km resolution)
- **Rainfall:** UCSB-CHG/CHIRPS/DAILY (daily, 5km resolution)

**Sample Data:**
- Generated with realistic seasonal patterns
- Includes drought events, heat waves, and anomalies
- 2 years of daily data for each region

### Predefined Regions

| Region | Latitude | Longitude | Climate Type |
|--------|----------|-----------|--------------|
| Amazon Rainforest | -3.47° | -62.22° | Tropical |
| Sahara Desert | 23.42° | 25.66° | Arid |
| Indian Subcontinent | 20.59° | 78.96° | Tropical |
| Western Europe | 50.11° | 8.68° | Temperate |
| California USA | 36.78° | -119.42° | Temperate |

### Forecasting Models

#### Prophet
- **Best for:** Trend analysis, seasonality detection
- **Pros:** Fast, interpretable, handles missing data
- **Cons:** Limited multivariate support

#### LSTM
- **Best for:** Complex patterns, multivariate forecasting
- **Pros:** Captures long-term dependencies, flexible
- **Cons:** Requires more data, longer training time

---

## 🔧 Configuration

### Dashboard Settings

Edit `dashboard.py` to customize:
- Login credentials (line ~150)
- Default regions (uses `PREDEFINED_REGIONS` from `utils.py`)
- Chart colors and themes

### Model Parameters

**Prophet:**
```python
forecaster = ProphetForecaster(name="model_name")
forecaster.fit(data, seasonality_mode='multiplicative', yearly_seasonality=True)
```

**LSTM:**
```python
forecaster = LSTMForecaster(name="model_name", lookback=30)
forecaster.build_model(input_shape=(30, 1), layers=[64, 32], dropout=0.2)
forecaster.train(data, epochs=50, batch_size=32)
```

---

## 📊 Screenshots

### Dashboard Overview
- Key metrics cards
- NDVI, Temperature, Rainfall time series
- Seasonal decomposition

### Interactive Maps
- Folium maps with region boundaries
- Layer selection (NDVI, LST, Rainfall)
- Opacity controls

### Forecasting
- Prophet/LSTM model selection
- 7-90 day forecasts
- Confidence intervals
- Trend change detection

### Explainability
- Feature importance charts
- Prophet component analysis
- SHAP visualizations

---

## 🚢 Deployment

### Streamlit Cloud (Recommended)

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Set `dashboard.py` as main file
5. Deploy!

**Note:** Add `requirements.txt` to repository root.

### Docker

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "dashboard.py", "--server.port=8501"]
```

Build and run:
```bash
docker build -t climatescope .
docker run -p 8501:8501 climatescope
```

### AWS/GCP/Azure

See [Streamlit deployment guides](https://docs.streamlit.io/streamlit-community-cloud/get-started/deploy-an-app) for cloud platform instructions.

---

## 🧪 Testing

### Test Data Loading
```bash
python -c "from src.data_loader import load_data; print('✓ Data loader OK')"
```

### Test Preprocessing
```bash
python -c "from src.preprocessing import ClimateDataPreprocessor; print('✓ Preprocessing OK')"
```

### Test Forecasting
```bash
python -c "from src.forecasting import ProphetForecaster, LSTMForecaster; print('✓ Forecasting OK')"
```

### Run Dashboard
```bash
streamlit run dashboard.py
```

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **Google Earth Engine** for satellite data access
- **Facebook Prophet** for time series forecasting
- **Streamlit** for the web framework
- **Plotly** for interactive visualizations
- **Folium** for interactive maps
- **SHAP** for model explainability

---

## 📧 Contact

For questions or feedback:
- Create an issue on GitHub
- Email: [jaybeedkar@gmail.com]

---

## 🎯 Roadmap

- [ ] Real-time satellite data refresh
- [ ] Multi-region comparison dashboard
- [ ] Custom region selection (draw on map)
- [ ] PDF report generation
- [ ] Advanced LiDAR integration
- [ ] Ensemble forecasting models
- [ ] Mobile-responsive design

---

<div align="center">

**Built with ❤️ for climate science and data analytics**

⭐ Star this repo if you find it useful!

</div>

