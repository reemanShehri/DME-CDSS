# -*- coding: utf-8 -*-
"""تحميل المودلات: محلي أولاً (models/), ثم Hugging Face إذا لزم."""

import os
import joblib
import torch
import torch.nn as nn
from torchvision import models

import config

# مسار المجلد المحلي
LOCAL_MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


class MultimodalFusionModel(nn.Module):
    """نفس البنية المستخدمة في التدريب."""

    def __init__(self, backbone, clinical_input_dim=17):
        super().__init__()
        self.backbone = backbone
        self.clinical_branch = nn.Sequential(
            nn.Linear(clinical_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.fusion_classifier = nn.Sequential(
            nn.Linear(512 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 2)
        )

    def forward(self, image, clinical):
        image_features = self.backbone(image)
        clinical_features = self.clinical_branch(clinical)
        combined = torch.cat([image_features, clinical_features], dim=1)
        return self.fusion_classifier(combined)


def _get_file(filename):
    """يرجع مسار الملف: من models/ إذا موجود محلياً، وإلا ينزّله من HF."""
    local_path = os.path.join(LOCAL_MODELS_DIR, filename)

    if os.path.exists(local_path):
        print(f"[LOCAL] {filename}")
        return local_path

    # إذا مش موجود محلياً، نزّله من Hugging Face
    print(f"[HF] downloading {filename} ...")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        repo_id=config.HF_REPO_ID,
        filename=filename,
        repo_type="model"
    )


def load_models():
    """يحمل كل المودلات ويرجعها كـ dict."""
    device = torch.device("cpu")

    # 1. Random Forest + Preprocessor
    rf = joblib.load(_get_file(config.FILE_RF))
    preprocessor = joblib.load(_get_file(config.FILE_PREPROCESSOR))

    # 2. OCT-Only ResNet18
    oct_ckpt = torch.load(
        _get_file(config.FILE_OCT_MODEL),
        map_location=device,
        weights_only=False
    )
    oct_model = models.resnet18(weights=None)
    oct_model.fc = nn.Linear(oct_model.fc.in_features, 2)
    oct_model.load_state_dict(oct_ckpt["model_state_dict"], strict=True)
    oct_model.eval()

    # 3. Multimodal Fusion
    mm_ckpt = torch.load(
        _get_file(config.FILE_MULTIMODAL_MODEL),
        map_location=device,
        weights_only=False
    )
    backbone = models.resnet18(weights=None)
    backbone.fc = nn.Identity()
    mm_model = MultimodalFusionModel(backbone, clinical_input_dim=17)
    mm_model.load_state_dict(mm_ckpt["model_state_dict"], strict=True)
    mm_model.eval()

    return {
        "rf": rf,
        "preprocessor": preprocessor,
        "oct": oct_model,
        "multimodal": mm_model
    }