"""Loading the saved model and classifying a single PIL image (shared by the app and the tests)."""

import torch
from PIL import Image

from src.model import MLP, LinearClassifier, SmallCNN

MODELS = {"SmallCNN": SmallCNN, "MLP": MLP, "LinearClassifier": LinearClassifier}


def load_bundle(path="models/cifar10_cnn.pt"):
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = MODELS[bundle["model_class"]]()
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle


def preprocess(image: Image.Image, mean, std):
    """Any-size image -> normalized (1, 3, 32, 32) tensor, the way the training images looked."""
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)  # center-crop to a square first so the object is not squashed
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((32, 32), Image.BICUBIC)
    x = torch.tensor(list(image.getdata()), dtype=torch.float32).view(32, 32, 3).permute(2, 0, 1) / 255.0
    x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x.unsqueeze(0)


@torch.no_grad()
def classify(model, image, classes, mean, std):
    """Return a list of (class, probability) sorted from most to least likely."""
    probs = torch.softmax(model(preprocess(image, mean, std)), dim=1)[0]
    order = torch.argsort(probs, descending=True)
    return [(classes[i], probs[i].item()) for i in order]
