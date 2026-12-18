# -*- coding: utf-8 -*-
"""إعدادات المشروع: المسارات والعتبات."""

# Hugging Face repo (Public - no token needed)
HF_REPO_ID = "Reeman2003/DME_CDSS_models"

# أسماء الملفات على Hugging Face
FILE_RF = "random_forest.joblib"
FILE_PREPROCESSOR = "clinical_preprocessor.joblib"
FILE_OCT_MODEL = "oct_only_resnet18_best.pth"
FILE_MULTIMODAL_MODEL = "multimodal_fusion_best.pth"
FILE_OCT_THRESHOLD_CFG = "oct_only_threshold_config.json"

# العتبات (thresholds)
THRESHOLD_STRUCTURED = 0.60
THRESHOLD_OCT = 0.50
THRESHOLD_MULTIMODAL = 0.50

# إعدادات الصور (نفس evaluation_transform من البحث)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (145, 224)  # (height, width) قبل الـ padding
PAD = (0, 39, 0, 40)     # (left, top, right, bottom) للوصول إلى 224x224

# إحصائيات الداتا (للـ Research Dashboard)
STATS_EYES = 375
STATS_PATIENTS = 237
STATS_CI_1 = 253
STATS_CI_0 = 122