# 🚀 Laptop Price Predictor

A premium AI-powered web application that predicts laptop prices using Machine Learning.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![ML](https://img.shields.io/badge/ML-Random%20Forest-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-88%25+-brightgreen)

## ✨ Features

- 🎯 **AI-Powered Predictions** - Random Forest model trained on 1000+ laptop configurations
- 📊 **88%+ Accuracy** - Optimized model with high R² score
- ⚡ **Instant Results** - Get price predictions in milliseconds
- 🎨 **Premium UI** - Modern glassmorphism design with animations
- 📱 **Responsive** - Works on all devices

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **ML**: Scikit-learn, Random Forest Regressor
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: Pandas, NumPy

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/satyajit-hobbies08/Laptop_Price_Predictor.git
   cd Laptop_Price_Predictor
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model**
   ```bash
   python train_model.py
   ```

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Open in browser**
   ```
   http://127.0.0.1:5000
   ```

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| R² Score (Test) | 0.8862 |
| MAE (Test) | 0.1604 |
| Cross-Validation | 0.8553 ± 0.0626 |

## 🎯 Features Used for Prediction

- Brand (Company)
- Laptop Type
- RAM (GB)
- Weight (kg)
- Processor (CPU Brand)
- Graphics Card (GPU Brand)
- HDD Storage
- SSD Storage
- Operating System
- Screen PPI
- Touchscreen (Yes/No)
- IPS Display (Yes/No)

## 📁 Project Structure

```
Laptop_Price_Predictor/
├── app.py                 # Flask web application
├── train_model.py         # Model training script
├── laptop_data.csv        # Dataset
├── pipe.pkl              # Trained model pipeline
├── df.pkl                # Processed dataframe
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Premium web interface
├── static/               # Static assets
└── README.md
```

## 👨‍💻 Created By

**SatyaZit**

---

⭐ Star this repo if you found it helpful!
