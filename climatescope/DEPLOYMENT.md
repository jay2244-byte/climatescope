# 🚀 ClimateScope Deployment Guide

## 📦 GitHub Deployment (Complete)

### Step 1: Initialize Git Repository ✅

```bash
cd c:\Users\Jay\OneDrive\Documents\climatescope
git init
git add .
git commit -m "Initial commit: ClimateScope - Satellite-Based Climate Analytics Dashboard"
```

### Step 2: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `climatescope`
3. Description: "Satellite-Based Climate Analytics Dashboard with AI Forecasting"
4. Choose: **Public** (or Private)
5. **DO NOT** initialize with README (we already have one)
6. Click "Create repository"

### Step 3: Push to GitHub

```bash
# Replace YOUR_USERNAME with your GitHub username
git remote add origin https://github.com/YOUR_USERNAME/climatescope.git
git branch -M main
git push -u origin main
```

---

## ☁️ Streamlit Cloud Deployment (FREE!)

### Prerequisites
- ✅ Code on GitHub (completed above)
- ✅ Streamlit Cloud account (free)

### Step-by-Step:

1. **Go to Streamlit Cloud**
   - Visit: https://share.streamlit.io/

2. **Sign in with GitHub**
   - Click "Sign in"
   - Authorize Streamlit

3. **Deploy New App**
   - Click "New app"
   - Select your repository: `YOUR_USERNAME/climatescope`
   - Main file path: `dashboard.py`
   - Click "Deploy!"

4. **Wait for Deployment** (3-5 minutes)
   - Streamlit will install dependencies
   - Generate sample data
   - Start the application

5. **Your App URL**
   - Will be: `https://YOUR_USERNAME-climatescope-dashboard-xyz123.streamlit.app`
   - Share this URL publicly!

### ⚙️ Streamlit Cloud Configuration

**Before deploying, you may want to reduce dependencies:**

Edit `requirements.txt` to remove optional packages for faster deployment:

```txt
# Core dependencies only
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.17.0
folium>=0.15.0
streamlit-folium>=0.15.0
scipy>=1.11.0
statsmodels>=0.14.0
scikit-learn>=1.3.0
matplotlib>=3.7.0

# ML (Prophet is faster than TensorFlow)
prophet>=1.1.5

# Optional: Comment out if deployment is slow
# tensorflow>=2.14.0
# shap>=0.43.0
```

**Note:** LSTM forecasting requires TensorFlow. If you want faster deployment, use Prophet only.

---

## 🐳 Docker Deployment

### Build and Run Locally

```bash
# Build the image
docker build -t climatescope:latest .

# Run the container
docker run -p 8501:8501 climatescope:latest

# Or use Docker Compose
docker-compose up -d
```

### Deploy to Docker Hub

```bash
# Login to Docker Hub
docker login

# Tag the image
docker tag climatescope:latest YOUR_DOCKERHUB_USERNAME/climatescope:latest

# Push to Docker Hub
docker push YOUR_DOCKERHUB_USERNAME/climatescope:latest
```

---

## ☁️ AWS Deployment

### Option 1: AWS ECS (Elastic Container Service)

1. Push Docker image to ECR (Elastic Container Registry)
2. Create ECS Task Definition
3. Create ECS Service
4. Map port 8501

### Option 2: AWS EC2

```bash
# SSH into EC2 instance
ssh -i your-key.pem ubuntu@your-ec2-ip

# Install Docker
sudo apt update
sudo apt install docker.io -y

# Pull and run your image
sudo docker pull YOUR_DOCKERHUB_USERNAME/climatescope:latest
sudo docker run -d -p 8501:8501 YOUR_DOCKERHUB_USERNAME/climatescope:latest
```

**Access:** http://your-ec2-ip:8501

---

## 🌐 Google Cloud Platform (GCP)

### Deploy to Cloud Run

```bash
# Build and push to GCP Container Registry
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/climatescope

# Deploy to Cloud Run
gcloud run deploy climatescope \
  --image gcr.io/YOUR_PROJECT_ID/climatescope \
  --platform managed \
  --port 8501 \
  --allow-unauthenticated
```

---

## 📱 Heroku Deployment

### Create `setup.sh`

```bash
mkdir -p ~/.streamlit/

echo "\
[general]\n\
email = \"your-email@domain.com\"\n\
" > ~/.streamlit/credentials.toml

echo "\
[server]\n\
headless = true\n\
enableCORS=false\n\
port = $PORT\n\
" > ~/.streamlit/config.toml
```

### Create `Procfile`

```
web: sh setup.sh && streamlit run dashboard.py
```

### Deploy

```bash
# Login to Heroku
heroku login

# Create app
heroku create your-climatescope-app

# Deploy
git push heroku main
```

---

## 🔧 Environment Variables (Production)

For production deployments, use environment variables for sensitive data:

### Create `.env` file (DON'T COMMIT!)

```env
# Authentication
ADMIN_USERNAME=admin
ADMIN_PASSWORD=your_secure_password_here

# Google Earth Engine (optional)
GEE_SERVICE_ACCOUNT=your-service-account@project.iam.gserviceaccount.com
GEE_PRIVATE_KEY_PATH=/path/to/key.json
```

### Update `dashboard.py`

```python
import os
from dotenv import load_dotenv

load_dotenv()

# In login_page() function
if username == os.getenv("ADMIN_USERNAME") and password == os.getenv("ADMIN_PASSWORD"):
    st.session_state.authenticated = True
```

### Add to `requirements.txt`

```txt
python-dotenv>=1.0.0
```

---

## 📊 Performance Optimization for Production

### 1. **Reduce Sample Data Size**

In `sample_data_generator.py`, reduce date range:

```python
# Instead of 2 years, use 1 year for faster loading
start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
```

### 2. **Enable Caching**

Already implemented! `@st.cache_data` in dashboard.py

### 3. **Lazy Loading**

Only load data when needed (already done in navigation)

### 4. **Reduce Model Complexity**

```python
# For LSTM, use smaller architecture
layers = [32, 16]  # Instead of [64, 32]
epochs = 30  # Instead of 50
```

---

## 🎯 Post-Deployment Checklist

- [ ] GitHub repository created and pushed
- [ ] README.md is complete and professional
- [ ] Sample data generated
- [ ] Dependencies in requirements.txt are correct
- [ ] .gitignore excludes sensitive files
- [ ] Dashboard runs locally without errors
- [ ] Streamlit Cloud deployment successful
- [ ] Custom domain configured (optional)
- [ ] SSL/HTTPS enabled (Streamlit Cloud does this automatically)
- [ ] Analytics/monitoring set up (optional)
- [ ] README has live demo link

---

## 🌟 README Badges (Add to README.md)

```markdown
![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Maintenance](https://img.shields.io/badge/Maintained-Yes-green.svg)

[Live Demo](https://your-app-url.streamlit.app) | [Documentation](./README.md) | [Report Bug](https://github.com/YOUR_USERNAME/climatescope/issues)
```

---

## 🚨 Common Deployment Issues

### Issue: "Requirements installation failed"
**Solution:** Check requirements.txt for compatibility issues. Try removing TensorFlow/Prophet and using lighter versions.

### Issue: "Out of memory" on Streamlit Cloud
**Solution:** 
- Reduce sample data size
- Use Prophet instead of LSTM (lighter)
- Optimize caching

### Issue: "Port already in use"
**Solution:**
```bash
# Find and kill process on port 8501
netstat -ano | findstr :8501
taskkill /PID <PID_NUMBER> /F
```

### Issue: Git push fails
**Solution:**
```bash
# If repository is too large
git lfs install
git lfs track "*.tif"
git lfs track "*.h5"
```

---

## 📈 Usage Analytics (Optional)

Add Google Analytics to track usage:

**In `dashboard.py`:**

```python
# Add to the <head> section
st.markdown("""
<script async src="https://www.googletagmanager.com/gtag/js?id=G-XXXXXXXXXX"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){dataLayer.push(arguments);}
  gtag('js', new Date());
  gtag('config', 'G-XXXXXXXXXX');
</script>
""", unsafe_allow_html=True)
```

---

## ✅ Your Next Steps

1. **Initialize Git and push to GitHub** (commands above)
2. **Deploy to Streamlit Cloud** (easiest, free)
3. **Share your live URL** on LinkedIn, portfolio, resume
4. **Star your own repo** to show it's maintained
5. **Add screenshots** to README
6. **Write blog post** about your project

---

**🎉 Your ClimateScope dashboard will be live and accessible worldwide!**
