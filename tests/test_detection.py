from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import BASE_DIR, extract_detections, get_recommendation, get_severity, load_yolo_model


def test_severity_and_recommendation_tiers():
    assert get_severity(0.85) == "High"
    assert get_severity(0.55) == "Medium"
    assert get_severity(0.25) == "Low"
    assert "Priority inspection" in get_recommendation("High")


def test_yolo_model_detects_road_damage():
    test_image = BASE_DIR / "test_images" / "China_Drone_000008.jpg"
    assert Path(test_image).exists()

    model = load_yolo_model.__wrapped__()
    results = model.predict(source=str(test_image), conf=0.20, imgsz=640, verbose=False)
    detections = extract_detections(results[0], model.names)

    assert len(detections) >= 1
    assert detections[0]["Damage Type"] in {
        "Longitudinal Crack",
        "Transverse Crack",
        "Alligator Crack",
        "Pothole",
        "Repair",
    }


def test_streamlit_ui_renders_cleanly():
    at = AppTest.from_file("app.py").run(timeout=30)
    assert not at.exception
    assert len(at.sidebar.slider) == 1
