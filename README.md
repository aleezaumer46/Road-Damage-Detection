# Smart Road Damage Detection

A computer vision web app that detects road surface damage from images using a trained **Ultralytics YOLO** model (`best.pt`). Upload a road photo—or toggle the built-in sample image in the sidebar—to see bounding boxes, confidence scores, severity estimates, and maintenance recommendations.

![Smart Road Damage Detection Screenshot](images/demo.png)

## Supported damage classes

| Class ID | Code | Damage Type |
| :---: | :---: | :--- |
| `0` | `D00` | Longitudinal Crack |
| `1` | `D10` | Transverse Crack |
| `2` | `D20` | Alligator Crack |
| `3` | `D40` | Pothole |
| `4` | `D43` | Repair |

## How it works

1. You upload a road image (or check **Use Built-in Sample Road Image** to run `test_images/China_Drone_000008.jpg`).
2. `best.pt` runs YOLO inference at `640×640` using the confidence threshold set in the sidebar.
3. Each detected box is assigned a confidence-based severity tier (**Low**, **Medium**, **High**) and a matching maintenance suggestion, along with a summary breakdown table.

## Project layout

- `app.py` — Streamlit web app
- `test_model.py` — Quick CLI inference script
- `best.pt` / `last.pt` — Trained YOLO weights
- `dataset.yaml` — 5-class YOLO dataset config
- `notebooks/` — Data preparation, EDA, training, and evaluation notebooks (`01`–`04`)
- `tests/test_detection.py` — Unit tests + Streamlit `AppTest` verification

## Running locally

```bash
git clone https://github.com/aleezaumer46/Road-Damage-Detection.git
cd Road-Damage-Detection
pip install -r requirements.txt
streamlit run app.py
```

To test inference from the command line:

```bash
python test_model.py
```

## Tests

```bash
pytest -v
```
