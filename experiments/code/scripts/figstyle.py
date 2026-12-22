"""Shared figure style for every paper figure.

Colors follow the entity, never its rank: each explainer has one fixed color in
every figure. Categorical hues are the validated default order (blue, orange,
aqua, yellow, magenta, green); the controls are neutral grays. ERI is the
highlighted score (blue); comparator scores are neutral ink with distinct markers.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
EXPL_COL = {"SmoothGrad": "#2a78d6", "GradientSHAP": "#eb6834", "IG": "#1baf7a",
            "Saliency": "#eda100", "GradxInput": "#e87ba4", "DeepLIFT": "#008300",
            "DeepSHAP": "#6250d6", "FeatureAblation": "#e34948",
            "Random": "#9a9993", "Constant": "#c9c8c2"}
EXPL_MARK = {"SmoothGrad": "o", "GradientSHAP": "s", "IG": "D", "Saliency": "^",
             "GradxInput": "v", "DeepLIFT": "P", "DeepSHAP": "X", "FeatureAblation": "h",
             "Random": "x", "Constant": "+"}
LABEL = {"GradxInput": "Grad×Input", "FeatureAblation": "Occlusion"}
SCORE_COL = {"ERI": "#2a78d6", "relative": "#52514e", "raw": "#a8a7a1"}
MODEL_NAME = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-T",
              "swin_t": "Swin-T", "vit_b_16": "ViT-B/16", "CIFAR-10": "CIFAR-10 · ResNet-18"}
FULL, COLW = 6.75, 3.25          # full and half figure widths (inches)


def lab(e):
    return LABEL.get(e, e)


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 4,
        "lines.linewidth": 1.6, "lines.markersize": 4, "legend.frameon": False,
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "pdf.fonttype": 42, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
