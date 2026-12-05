import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLASSES  # noqa: E402
from src.inference import classify, load_bundle, preprocess  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    return load_bundle(ROOT / "models" / "cifar10_cnn.pt")


def test_preprocess_any_size_gives_32x32(bundle):
    _, b = bundle
    wide = Image.fromarray(np.random.randint(0, 255, (300, 500, 3), dtype=np.uint8))
    x = preprocess(wide, b["mean"], b["std"])
    assert tuple(x.shape) == (1, 3, 32, 32)


def test_probabilities_sum_to_one(bundle):
    model, b = bundle
    gray = Image.new("L", (64, 64), 128)  # grayscale input must also work
    ranked = classify(model, gray, CLASSES, b["mean"], b["std"])
    assert len(ranked) == 10
    assert abs(sum(p for _, p in ranked) - 1) < 1e-5
    assert ranked[0][1] >= ranked[-1][1]


def test_examples_mostly_correct(bundle):
    model, b = bundle
    files = sorted((ROOT / "examples").glob("*.png"))
    assert len(files) == 20
    correct = sum(classify(model, Image.open(f), CLASSES, b["mean"], b["std"])[0][0] == f.stem.split("_")[0]
                  for f in files)
    assert correct >= 16


def test_app_default_example_runs():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Prediction" in labels and "Confidence" in labels


def test_app_upload_mode_without_file_shows_tip():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.radio[0].set_value("Upload your own").run()
    assert not at.exception
    assert len(at.metric) == 0
    assert "32x32" in at.info[0].value
