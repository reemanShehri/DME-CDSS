# -*- coding: utf-8 -*-
"""Per-eye explanations for the DME CDSS prototype.

- Structured model  : SHAP (TreeExplainer) on the Random Forest.
- OCT model         : Grad-CAM on ResNet18 (layer4).
- Multimodal model  : Grad-CAM on the image branch + feature ablation on the clinical branch.

Everything is computed for the eye the user just entered, not read from saved files.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from inference import preprocess_image

CLINICAL_COLUMNS = ["age", "preva", "precst", "gender", "anti-vegf", "preirf", "presrf", "preped", "prehrf"]
PRETTY = {"age": "Age", "preva": "PreVA", "precst": "PreCST", "preirf": "PreIRF",
          "presrf": "PreSRF", "preped": "PrePED", "prehrf": "PreHRF"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame([{c: values[c] for c in CLINICAL_COLUMNS}])


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _feature_names(preprocessor, n):
    try:
        return [str(x) for x in preprocessor.get_feature_names_out()]
    except Exception:
        return [f"feature_{i}" for i in range(n)]


def _fmt(v):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "missing"
        f = float(v)
        return str(int(f)) if f.is_integer() else f"{f:.2f}"
    except Exception:
        return str(v)


def friendly_label(name: str, values: dict) -> str:
    """'numeric__precst' -> 'PreCST = 350' ; 'categorical__gender_1' -> 'Gender = 1'."""
    key = name.split("__", 1)[-1]
    if key in PRETTY and key in values:
        return f"{PRETTY[key]} = {_fmt(values[key])}"
    if key.startswith("gender_"):
        return f"Gender = {key[len('gender_'):]}"
    if key.startswith("anti-vegf_"):
        return f"Anti-VEGF = {key[len('anti-vegf_'):]}"
    return key


# ---------------------------------------------------------------------------
# 1) Structured model: SHAP
# ---------------------------------------------------------------------------
def shap_structured(rf, preprocessor, values: dict) -> dict:
    import shap  # raises ImportError if not installed

    X = _dense(preprocessor.transform(_frame(values))).astype(float)
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(X)

    if isinstance(sv, list):                 # older shap: list of arrays, one per class
        contrib = np.asarray(sv[1])[0]
    else:
        sv = np.asarray(sv)
        contrib = sv[0, :, 1] if sv.ndim == 3 else sv[0]

    ev = np.asarray(explainer.expected_value).ravel()
    base = float(ev[1] if ev.size > 1 else ev[0])

    names = _feature_names(preprocessor, X.shape[1])
    return {
        "labels": [friendly_label(n, values) for n in names],
        "contrib": [float(c) for c in contrib],
        "base": base,
        "probability": float(rf.predict_proba(X)[0][1]),
    }


# ---------------------------------------------------------------------------
# 2) Grad-CAM (OCT model and multimodal image branch)
# ---------------------------------------------------------------------------
def _gradcam(forward_fn, layer, image_tensor, class_idx=1) -> np.ndarray:
    """Returns a 2-D map in [0, 1] covering the original (un-padded) image area."""
    store = {}
    handle = layer.register_forward_hook(lambda module, inp, out: store.__setitem__("act", out))
    image_tensor = image_tensor.clone().requires_grad_(True)
    try:
        with torch.enable_grad():
            logits = forward_fn(image_tensor)
            score = logits[0, class_idx]
            grads = torch.autograd.grad(score, store["act"])[0]
    finally:
        handle.remove()

    act = store["act"].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    size = (config.IMAGE_SIZE[0] + config.PAD[1] + config.PAD[3], config.IMAGE_SIZE[1] + config.PAD[0] + config.PAD[2])
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()

    # crop the padding away so the map lines up with the original image
    top, left = config.PAD[1], config.PAD[0]
    cam = cam[top:top + config.IMAGE_SIZE[0], left:left + config.IMAGE_SIZE[1]]
    cam = cam - cam.min()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay_cam(image: Image.Image, cam: np.ndarray, alpha: float = 0.55, max_side: int = 1200) -> Image.Image:
    img = image.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    w, h = img.size
    cam_u8 = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    c = np.asarray(cam_u8).astype(np.float32) / 255.0
    heat = matplotlib.colormaps["jet"](c)[..., :3]
    base = np.asarray(img).astype(np.float32) / 255.0
    a = (alpha * c)[..., None]            # low-activation areas stay untouched
    mix = (1 - a) * base + a * heat
    return Image.fromarray((mix * 255).astype(np.uint8))


def gradcam_oct(oct_model, image: Image.Image) -> dict:
    tensor = preprocess_image(image)
    cam = _gradcam(lambda x: oct_model(x), oct_model.layer4[-1], tensor, class_idx=1)
    return {"overlay": overlay_cam(image, cam)}


def gradcam_multimodal(mm_model, preprocessor, image: Image.Image, values: dict) -> dict:
    tensor = preprocess_image(image)
    clinical = torch.tensor(_dense(preprocessor.transform(_frame(values))), dtype=torch.float32)
    cam = _gradcam(lambda x: mm_model(x, clinical), mm_model.backbone.layer4[-1], tensor, class_idx=1)
    return {"overlay": overlay_cam(image, cam)}


# ---------------------------------------------------------------------------
# 3) Multimodal clinical branch: feature ablation
# ---------------------------------------------------------------------------
def clinical_ablation(mm_model, preprocessor, image: Image.Image, values: dict) -> dict:
    """Change in P(CI=1) when each preprocessed clinical feature is set to a neutral
    reference value (0 in the preprocessed space). Positive = the feature pushed the
    multimodal prediction towards CI=1. This is an approximation, not SHAP."""
    X = _dense(preprocessor.transform(_frame(values))).astype(np.float32)
    n = X.shape[1]
    variants = [X[0]]
    for i in range(n):
        v = X[0].copy()
        v[i] = 0.0
        variants.append(v)
    batch = torch.tensor(np.vstack(variants), dtype=torch.float32)

    with torch.no_grad():
        img_feat = mm_model.backbone(preprocess_image(image))
        clin_feat = mm_model.clinical_branch(batch)
        combined = torch.cat([img_feat.expand(batch.shape[0], -1), clin_feat], dim=1)
        probs = torch.softmax(mm_model.fusion_classifier(combined), dim=1)[:, 1].numpy()

    names = _feature_names(preprocessor, n)
    return {
        "labels": [friendly_label(nm, values) for nm in names],
        "contrib": [float(probs[0] - probs[i + 1]) for i in range(n)],
        "probability": float(probs[0]),
    }


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def contribution_chart(labels, contrib, palette: dict, xlabel: str, top: int = 10):
    """Horizontal bars, sorted by size. Orange = towards CI=1, accent blue = towards CI=0."""
    order = np.argsort(np.abs(contrib))[::-1][:top][::-1]
    vals = np.array(contrib)[order]
    labs = [labels[i] for i in order]
    pos_color = "#F59E0B" if palette.get("dark") else "#C2630A"
    colors = [pos_color if v >= 0 else palette["accent"] for v in vals]

    fig, ax = plt.subplots(figsize=(7, max(2.2, 0.42 * len(vals) + 0.9)))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.barh(range(len(vals)), vals, color=colors, height=0.62)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labs, color=palette["text"], fontsize=10)
    ax.axvline(0, color=palette["muted"], linewidth=0.8)
    ax.tick_params(axis="x", colors=palette["muted"], labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, color=palette["muted"], fontsize=9)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(palette["border"])
    span = max(abs(vals).max(), 1e-6)
    for y, v in enumerate(vals):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), y, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", color=palette["text"], fontsize=9)
    ax.set_xlim(-span * 1.3, span * 1.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# One call for everything
# ---------------------------------------------------------------------------
def explain_eye(models: dict, image: Image.Image, values: dict) -> dict:
    """Each part is independent: if one fails, the others still show."""
    out = {}
    jobs = {
        "shap": lambda: shap_structured(models["rf"], models["preprocessor"], values),
        "gradcam_oct": lambda: gradcam_oct(models["oct"], image),
        "gradcam_mm": lambda: gradcam_multimodal(models["multimodal"], models["preprocessor"], image, values),
        "ablation": lambda: clinical_ablation(models["multimodal"], models["preprocessor"], image, values),
    }
    for key, fn in jobs.items():
        try:
            out[key] = fn()
        except ImportError as e:
            out[key] = {"error": f"Missing package: {e.name}. Install it with: pip install {e.name}"}
        except Exception as e:
            out[key] = {"error": f"{type(e).__name__}: {e}"}
    return out
