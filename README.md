# 🌾 AgriSense – Smart Crop Yield & Profit Prediction System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org/)

> **AI-powered decision support system for farmers to make data-driven and profit-oriented crop cultivation decisions.**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Performance](#model-performance)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

**AgriSense** is a smart farming decision-support system that leverages Machine Learning to predict crop yield based on environmental and soil parameters. The system helps farmers:

- 📊 **Predict crop yield** using Rainfall, Temperature, Nitrogen, Phosphorus, Potassium, and pH levels
- 💰 **Calculate expected profit** based on current mandi prices
- ⚠️ **Assess risk levels** for informed decision making
- 🔄 **Run What-If simulations** to optimize cultivation strategies
- 🧠 **Understand AI predictions** through explainable output

---

## ✨ Features

### 1. 🤖 AI-Powered Yield Prediction
- Uses **RandomForestRegressor** for accurate yield prediction
- Trained on realistic agricultural data
- Considers 7 key parameters: Crop type, Rainfall, Temperature, N, P, K, and pH

### 2. 💰 Profit Calculation
```
Profit = Yield × Price − Cost
```
- **Crop Prices:**
  - Rice: ₹2,200/quintal
  - Wheat: ₹2,100/quintal
  - Maize: ₹1,800/quintal
- **Fixed Cost:** ₹25,000/hectare

### 3. ⚠️ Risk Assessment
| Condition | Risk Level |
|-----------|------------|
| Rainfall < 500mm OR Nitrogen < 40 | 🔴 High Risk |
| Rainfall 500-800mm | 🟡 Medium Risk |
| Rainfall > 800mm AND Nitrogen ≥ 40 | 🟢 Low Risk |

### 4. 🔄 What-If Simulator
Test different scenarios:
- ⬆️ Increase Nitrogen by 10%
- ⬇️ Decrease Rainfall by 15%
- 🌡️ Increase Temperature by 2°C
- ⚗️ Optimize pH to 6.5

### 5. 🧠 Explainable AI
- Understand which factors influence your yield prediction
- Get actionable insights for improvement
- Crop-specific recommendations

---

## 📁 Project Structure

```
AgriSense/
│
├── data/
│   └── sample_crop_data.csv          # Synthetic agricultural dataset (150 samples)
│
├── model/
│   ├── train_model.py                # Model training script
│   ├── yield_prediction_model.pkl    # Trained RandomForest model
│   └── label_encoder.pkl             # Crop label encoder
│
├── app.py                            # Streamlit web application
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project
```bash
cd AgriSense
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the Model (First Time Only)
```bash
python model/train_model.py
```

Expected output:
```
============================================================
AGRISENSE - CROP YIELD PREDICTION MODEL TRAINING
============================================================
...
R² Score (Coefficient of Determination): 0.XXXX
Mean Absolute Error (MAE): X.XX quintals/hectare
Root Mean Square Error (RMSE): X.XX quintals/hectare
============================================================
TRAINING COMPLETED SUCCESSFULLY!
============================================================
```

---

## 🚀 Usage

### Run the Streamlit Application
```bash
streamlit run app.py
```

The application will open in your default web browser at:
```
http://localhost:8501
```

### How to Use

1. **Select your crop** from the sidebar dropdown (Rice, Wheat, or Maize)

2. **Enter Soil Parameters:**
   - Nitrogen (N) - kg/ha
   - Phosphorus (P) - kg/ha
   - Potassium (K) - kg/ha
   - Soil pH

3. **Enter Weather Conditions:**
   - Rainfall (mm)
   - Temperature (°C)

4. **Click "Predict Yield"** to see results:
   - Predicted Yield (quintals/hectare)
   - Risk Level (Low/Medium/High)
   - Estimated Profit (₹/hectare)
   - AI Explanation

5. **Try What-If Scenarios** to optimize your yield!

---

## 🔬 How It Works

### Data Flow
```
┌─────────────────┐
│  User Inputs    │
│  (Crop, NPK,    │
│  Weather)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │
│  (Encoding,     │
│  Scaling)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Random Forest  │
│  Regressor      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Predictions    │
│  + Explanations │
└─────────────────┘
```

### Machine Learning Pipeline
1. **Data Loading**: 150 synthetic samples with realistic agricultural ranges
2. **Preprocessing**: Label encoding for crop types, null value handling
3. **Model**: RandomForestRegressor with 100 estimators
4. **Evaluation**: R² Score, MAE, RMSE
5. **Serialization**: Model saved using joblib

---

## 📊 Model Performance

### Evaluation Metrics
| Metric | Value |
|--------|-------|
| **R² Score** | ~0.51 |
| **MAE** | ~5.5 quintals/hectare |
| **RMSE** | ~7.1 quintals/hectare |

### Feature Importance
| Feature | Importance |
|---------|------------|
| Crop Type | ~36% |
| Rainfall | ~23% |
| Temperature | ~12% |
| Phosphorus | ~8% |
| Nitrogen | ~7% |
| Potassium | ~7% |
| pH | ~6% |

---

## 🔮 Future Improvements

### Short Term
- [ ] Integrate real-time weather API
- [ ] Add more crop varieties (Cotton, Sugarcane, etc.)
- [ ] Implement soil testing device integration
- [ ] Add regional mandi price APIs

### Long Term
- [ ] Mobile app for Android/iOS
- [ ] IoT sensor integration for automated data collection
- [ ] Satellite imagery for crop health monitoring
- [ ] Multi-language support (Hindi, Marathi, Telugu, etc.)
- [ ] Farmer community features and knowledge sharing
- [ ] Government scheme recommendations

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset inspired by real-world agricultural research
- Built with [Streamlit](https://streamlit.io/) for rapid prototyping
- Machine Learning powered by [scikit-learn](https://scikit-learn.org/)

---

## 📧 Contact

For questions or suggestions, please reach out:

- **Project Link**: [https://github.com/yourusername/agrisense](https://github.com/virrajkkulkarni/agrisense)
- **Email**: viraj.kulkarni016@nmims.in

---

<p align="center">
  <strong>🌾 Made with ❤️ for Farmers 🚜</strong>
</p>

<p align="center">
  <em>Empowering agriculture through technology</em>
</p>
