# 🛣️ AI-Based Smart Road Damage Detection

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLO-Ultralytics-00FFFF?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest_Passing-22C55E?style=flat-square&logo=pytest&logoColor=white)

An AI-powered Computer Vision application that detects and classifies road damage from road images using a trained **Ultralytics YOLO** object detection model (`best.pt`), outputting bounding-box visualizations, confidence scores, severity tiers, and maintenance recommendations via an interactive **Streamlit** web interface.

---

## 📸 Screenshot

![Smart Road Damage Detection Demo](images/demo.png)

---

## 🔍 Supported Damage Classes

| Class ID | Code | Damage Type |
| :---: | :---: | :--- |
| `0` | `D00` | Longitudinal Crack |
| `1` | `D10` | Transverse Crack |
| `2` | `D20` | Alligator Crack |
| `3` | `D40` | Pothole |
| `4` | `D43` | Repair |

---

## ✨ Features

- **YOLO Bounding-Box Detection:** Runs `best.pt` at 640×640 resolution with adjustable confidence threshold in the sidebar.
- **1-Click Built-in Sample Demo:** Toggle **Use Built-in Sample Road Image** (`test_images/China_Drone_000008.jpg`) to test detection instantly without uploading a file.
- **Severity & Maintenance Recommendations:** Maps each detected defect to **Low**, **Medium**, or **High** priority action guidance.
- **Structured Analytics Tables:** Displays per-detection breakdown and aggregated damage-type counts.
- **Training & Evaluation Notebooks:** Includes end-to-end data preparation, EDA, training, and evaluation notebooks (`notebooks/`).

---

## 📂 Project Structure

```text
Road-Damage-Detection/
├── app.py                        # Streamlit web application
├── test_model.py                 # CLI inference test script
├── best.pt                       # Trained YOLO weights
├── last.pt                       # Final training checkpoint
├── dataset.yaml                  # YOLO dataset configuration (5 classes)
├── notebooks/                    # 01_data_preparation .. 04_model_evaluation
├── test_images/
│   └── China_Drone_000008.jpg    # Sample drone road image
├── tests/
│   └── test_detection.py         # Automated pytest model & severity tests
├── images/
│   └── demo.png                  # Live detection screenshot
├── Dockerfile                    # Container configuration
├── pytest.ini                    # Pytest configuration
├── requirements.txt              # Python dependencies
└── README.md                     # Documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aleezaumer46/Road-Damage-Detection.git
   cd Road-Damage-Detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. **Test via CLI (optional):**
   ```bash
   python test_model.py
   ```

---

## 🧪 Running Tests

```bash
pytest -v
```

---

## 👩‍💻 Author

**Aleeza Umer** — BSAI Student | AI & Machine Learning Enthusiast  
GitHub: [@aleezaumer46](https://github.com/aleezaumer46)
