# -*- coding: utf-8 -*-
"""دوال التنبؤ الثلاثة: Structured / OCT / Multimodal."""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

import config


# --- Preprocessing للصورة (نفس evaluation_transform من البحث) ---
_eval_transform = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.Pad(config.PAD),
    transforms.ToTensor(),
    transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """تحويل صورة OCT إلى Tensor جاهز للمودل."""
    image = image.convert("RGB")
    return _eval_transform(image).unsqueeze(0)  # (1, 3, 224, 224)


def predict_structured(rf, preprocessor, values: dict):
    """تنبؤ Structured-only."""
    frame = pd.DataFrame([{
        "age": values["age"],
        "preva": values["preva"],
        "precst": values["precst"],
        "gender": values["gender"],
        "anti-vegf": values["anti-vegf"],
        "preirf": values["preirf"],
        "presrf": values["presrf"],
        "preped": values["preped"],
        "prehrf": values["prehrf"]
    }])
    transformed = preprocessor.transform(frame)
    prob = float(rf.predict_proba(transformed)[0][1])
    predicted = 1 if prob >= config.THRESHOLD_STRUCTURED else 0
    return {"probability": prob, "class": predicted}


def predict_oct(oct_model, image: Image.Image):
    """تنبؤ OCT-only."""
    tensor = preprocess_image(image)
    with torch.no_grad():
        logits = oct_model(tensor)
        prob = float(torch.softmax(logits, dim=1)[0][1])
    predicted = 1 if prob >= config.THRESHOLD_OCT else 0
    return {"probability": prob, "class": predicted}


def predict_multimodal(mm_model, preprocessor, image: Image.Image, values: dict):
    """تنبؤ Multimodal (صورة + سريري)."""
    # 1. جهزي الصورة
    image_tensor = preprocess_image(image)

    # 2. جهزي البيانات السريرية (17 feature بعد الـ preprocessor)
    frame = pd.DataFrame([{
        "age": values["age"],
        "preva": values["preva"],
        "precst": values["precst"],
        "gender": values["gender"],
        "anti-vegf": values["anti-vegf"],
        "preirf": values["preirf"],
        "presrf": values["presrf"],
        "preped": values["preped"],
        "prehrf": values["prehrf"]
    }])
    clinical_np = preprocessor.transform(frame)
    clinical_tensor = torch.tensor(clinical_np, dtype=torch.float32)

    # 3. تنبؤ
    with torch.no_grad():
        logits = mm_model(image_tensor, clinical_tensor)
        prob = float(torch.softmax(logits, dim=1)[0][1])
    predicted = 1 if prob >= config.THRESHOLD_MULTIMODAL else 0
    return {"probability": prob, "class": predicted}