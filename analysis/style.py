"""Shared matplotlib style: ordinal blue ramp for width, fixed categorical order for arms/precisions.

Every analysis module takes its colours, display labels and orderings from here, so that one arm
or precision has the same colour and position in all figures. Typical use:

    from . import style
    style.apply()                                   # rcParams for all figures of the script
    colors = style.width_colors(widths)             # narrow = light blue ... wide = dark blue
    label = style.ARM_LABEL.get(arm, arm)           # LaTeX label of an arm
    color = style.arm_color(arm)                    # colour of an arm (position in ARM_ORDER)

Arm i of ARM_ORDER gets CATEGORICAL[i], wrapping around after the 9 hues (arm_color); precision i of
PRECISION_ORDER likewise (precision_colors). New arms / precisions are therefore appended at the end
of the lists, which keeps all existing colours unchanged.
"""
import matplotlib as mpl

# ordinal ramp (light -> dark = narrow -> wide), steps 250..700 of the reference blue ramp
WIDTH_RAMP = ["#86b6ef", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
              "#0d366b"]
# distinct hues for categories (arms, precisions); colours repeat modulo the list length
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
               "#7a5c1e"]   # 9th: for the 9-arm order (umup+norm)
# canonical order of the arms (parametrisations) in legends and panels
ARM_ORDER = ["sp", "sp_sqrtD", "mup", "umup", "umup_fo", "mup_u", "umup_m", "mup+norm", "umup+norm",
             "mup+norm+wd", "umup+norm+wd"]
ARM_ORDER += ["std_lecun", "std_glorot", "std_torch"]   # side project: framework-default init
# display labels (matplotlib mathtext); arms without an entry are shown by their raw name
ARM_LABEL = {"sp": "SP", "sp_sqrtD": r"SP, $\eta_0\sqrt{d_{base}/D}$", "mup": r"$\mu$P", "umup": r"u-$\mu$P",
             "umup_fo": r"u-$\mu$P, input $\eta/\sqrt{\rm fan_{out}}$",
             "mup_u": r"$\mu$P stored at unit scale", "umup_m": r"u-$\mu$P stored like $\mu$P",
             "mup+norm": r"$\mu$P + norm, no bias", "umup+norm": r"u-$\mu$P + norm, no bias",
             "mup+norm+wd": r"$\mu$P + norm, no bias, WD", "umup+norm+wd": r"u-$\mu$P + norm, no bias, WD"}
# canonical order of the precisions, from full precision to the most aggressive quantisation
PRECISION_ORDER = ["fp32", "fixed8", "fixed6", "fixed4", "fixed3", "fixed2", "ternary", "binary"]
ARM_LABEL.update({"std_lecun": "Keras lecun_uniform", "std_glorot": "Keras glorot_uniform (HGQ)",
                  "std_torch": "PyTorch default"})
PRECISION_ORDER += ["fixed7", "bitnet_bin", "bitnet_tern", "hgq"]   # side project


def width_colors(widths):
    """Map each width to a colour of WIDTH_RAMP, spread evenly from lightest (narrowest) to darkest."""
    widths = sorted(widths)
    n = len(widths)
    ramp_index = [round(i * (len(WIDTH_RAMP) - 1) / max(1, n - 1)) for i in range(n)]
    return {w: WIDTH_RAMP[i] for w, i in zip(widths, ramp_index)}


def arm_color(arm):
    """Colour of `arm`: CATEGORICAL by its position in ARM_ORDER, modulo the 9 hues (arms 9, 10, ...
    reuse the colours of arms 0, 1, ...). Raises ValueError for an arm that is not in ARM_ORDER."""
    return CATEGORICAL[ARM_ORDER.index(arm) % len(CATEGORICAL)]


def precision_colors(precisions):
    """Map each precision to CATEGORICAL by its position in PRECISION_ORDER (stable across figures)."""
    return {p: CATEGORICAL[PRECISION_ORDER.index(p) % len(CATEGORICAL)] for p in precisions}


def apply():
    """Set the shared matplotlib rcParams (light background, no top/right spines, light grid)."""
    mpl.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
        "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
        "lines.linewidth": 2.0, "lines.markersize": 5, "legend.frameon": False, "font.size": 9,
        "axes.titlesize": 10, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    })
