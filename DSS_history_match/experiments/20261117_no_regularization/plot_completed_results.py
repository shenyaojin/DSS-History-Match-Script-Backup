#!/usr/bin/env python3
"""Publication-style plots of completed DSS inversions; never launches a solver.

Run from any directory in the original project, or use --root PROJECT_ROOT.
Only archived observations and final forward predictions are plotted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo
import zipfile

# Stay within the existing server budget, including libraries imported below.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dss_completed_results_mpl")
os.environ["MPLBACKEND"] = "Agg"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
from PIL import Image, ImageDraw, ImageFont


CASES = [
    ("clean_no_reg", "干净数据：无正则化", "Clean, unregularized"),
    ("clean_L1", "干净数据：L1 对照", "Clean, L1"),
    ("rfsdss_1pct_no_reg", "类 RFS-DSS 噪声：名义 1%", "Noise floor 1%"),
    ("rfsdss_2pct_no_reg", "类 RFS-DSS 噪声：名义 2%", "Noise floor 2%"),
    ("rfsdss_5pct_no_reg", "类 RFS-DSS 噪声：名义 5%", "Noise floor 5%"),
    ("rfsdss_10pct_no_reg", "类 RFS-DSS 噪声：名义 10%", "Noise floor 10%"),
    ("shift_1m_no_reg", "高渗带错位 +1 m：无正则化", "Offset +1 m, unregularized"),
    ("shift_1m_L1", "高渗带错位 +1 m：L1 对照", "Offset +1 m, L1"),
    ("shift_2m_no_reg", "高渗带错位 +2 m：无正则化", "Offset +2 m, unregularized"),
    ("shift_2m_L1", "高渗带错位 +2 m：L1 对照", "Offset +2 m, L1"),
    ("field_no_reg", "RFS-DSS 现场拟合：无正则化", "Field history match"),
]
# The six --only entries in run_batch.py, rather than every staged v6 config.
SCHEDULED_LEGACY = {
    "exact_clean", "exact_rfsdss_1pct", "exact_rfsdss_2pct",
    "exact_rfsdss_5pct", "exact_rfsdss_10pct", "pert_rfsdss_10pct",
}
BLUE = "#0076B5"
ORANGE = "#D2492A"
BLACK = "#242424"
TEAL = "#008F87"
GRAY = "#637184"
TRACE_COLORS = (TEAL, ORANGE, BLUE)
SYMMETRIC_CMAP = mpl.colormaps["RdBu_r"]
POSITIVE_CMAP = LinearSegmentedColormap.from_list(
    "positive_RdBu", SYMMETRIC_CMAP(np.linspace(0.5, 1, 256)))


def project_root(explicit: Path | None) -> Path:
    if explicit is not None:
        candidates = [explicit]
    else:
        candidates = [Path.cwd(), *Path.cwd().parents,
                      Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    for p in candidates:
        if (p / "scripts/DSS_history_match/experiments/20261117_no_regularization/suite.py").is_file():
            return p.resolve()
    raise FileNotFoundError("Use --root to specify the original project directory")


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "normal",
        "axes.linewidth": 0.65,
        "axes.edgecolor": BLACK,
        "axes.labelcolor": BLACK,
        "axes.unicode_minus": True,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.25,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
    })


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def source_record(path: Path, root: Path) -> dict:
    try:
        recorded_path = str(path.relative_to(root))
    except ValueError:
        recorded_path = str(path.resolve())
    return {"path": recorded_path, "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def native_edges(coordinates: np.ndarray, clip: bool = False) -> np.ndarray:
    """Cell edges for nonuniform native samples, without data interpolation."""
    x = np.asarray(coordinates, dtype=float)
    assert x.ndim == 1 and len(x) > 1 and np.all(np.diff(x) > 0)
    e = np.r_[x[0] - (x[1] - x[0]) / 2,
              (x[:-1] + x[1:]) / 2,
              x[-1] + (x[-1] - x[-2]) / 2]
    if clip:
        e[0], e[-1] = x[0], x[-1]
    return e


def load_synthetic(root: Path, experiment: Path, name: str) -> dict:
    folder = experiment / "runs/three_layer" / name
    assert (folder / "COMPLETE").is_file(), f"Not complete: {name}"
    cfg = read_json(folder / "config.json")
    result = read_json(folder / "result.json")
    assert result["success"] and result["n_optimized"] == 3
    inputs = [folder / x for x in ["COMPLETE", "config.json", "result.json",
                                  "observations.npz", "prediction_final.npz"]]
    truth_path = experiment / "shared_truth/prediction.npz"
    with np.load(folder / "observations.npz") as a, \
            np.load(folder / "prediction_final.npz") as b, \
            np.load(truth_path) as c:
        time, y, obs = a["time"].copy(), a["y"].copy(), a["strain"].copy()
        pred, truth = b["strain"].copy(), c["strain"].copy()
        for d in (b, c):
            np.testing.assert_allclose(d["time"], time, rtol=0, atol=1e-8)
            np.testing.assert_allclose(d["y"], y, rtol=0, atol=1e-8)
    assert obs.shape == pred.shape == truth.shape == (len(time), len(y))
    assert (len(time), len(y)) == (130, 500) and time[0] == 0
    for values in (obs, pred, truth):
        assert np.isfinite(values).all(), f"Missing data in {name}; requires masking"
    residual = pred - obs
    positive_time = time > 0
    rms = float(np.sqrt(np.mean(residual[positive_time] ** 2)) * 1e6)
    objective = float(0.5 * np.sum(residual[positive_time] ** 2))
    np.testing.assert_allclose(rms, result["rms_microstrain"], rtol=1e-10)
    np.testing.assert_allclose(objective, result["data_objective"], rtol=1e-10, atol=1e-25)
    np.testing.assert_allclose(10 ** np.array(result["theta_log10_Kxx"]),
                               result["Kxx_m2"], rtol=1e-12)
    assert np.array_equal(cfg["truth_band_m"], [-3, 3])
    assert np.array_equal(cfg["assumed_band_m"], np.array([-3, 3]) + cfg["shift_m"])
    truth_k = 10 ** np.asarray(cfg["truth"])
    recovered = np.asarray(result["Kxx_m2"])
    is_noise = "noise_case" in cfg
    if not is_noise:
        np.testing.assert_array_equal(obs, truth)
    signal_reference = float(np.median(np.max(np.abs(truth[positive_time]), axis=0)))
    noise_rms = float(np.sqrt(np.mean((obs[positive_time] - truth[positive_time]) ** 2)))
    map_limit = 90.0 if is_noise else 40.0
    residual_limit = 80.0 if is_noise else {0.0: 0.002, 1.0: 6.0, 2.0: 12.0}[cfg["shift_m"]]
    assert max(np.max(np.abs(obs)), np.max(np.abs(pred))) * 1e6 <= map_limit
    assert np.max(np.abs(residual)) * 1e6 <= residual_limit
    metrics = {
        "case": name, "kind": "three_layer_Kxx", "regularization_beta": cfg["beta"],
        "geometry_offset_m": cfg["shift_m"], "n_optimized": 3,
        "rms_microstrain": rms, "data_objective": objective,
        "regularization_objective": result["regularization"],
        "Kxx_lower_m2": float(recovered[0]), "Kxx_fracture_m2": float(recovered[1]),
        "Kxx_upper_m2": float(recovered[2]),
        "fracture_Kxx_error_pct": float((recovered[1] / truth_k[1] - 1) * 100),
        "nominal_noise_floor_pct": int(cfg["noise_case"].split("_")[1][:-3]) if is_noise else 0,
        "realized_noise_rms_pct": noise_rms / signal_reference * 100,
        "noise_rms_microstrain": noise_rms * 1e6,
        "prediction_vs_clean_truth_rms_microstrain": float(
            np.sqrt(np.mean((pred[positive_time] - truth[positive_time]) ** 2)) * 1e6),
        "strain_color_min_microstrain": -map_limit,
        "strain_color_max_microstrain": map_limit,
        "residual_color_min_microstrain": -residual_limit,
        "residual_color_max_microstrain": residual_limit,
        "time_min_s": float(time[0]), "time_max_s": float(time[-1]),
        "n_times": len(time), "n_channels": len(y),
        "observed_min_microstrain": float(obs.min() * 1e6),
        "observed_max_microstrain": float(obs.max() * 1e6),
        "residual_max_abs_microstrain": float(np.max(np.abs(residual)) * 1e6),
        "iterations": result["iterations"], "optimizer_success": True,
    }
    return dict(config=cfg, result=result, time=time, y=y, obs=obs, pred=pred,
                residual=residual, metrics=metrics,
                sources=[source_record(x, root) for x in inputs])


def load_field(root: Path, experiment: Path) -> dict:
    folder = experiment / "runs/field_phase7_no_reg/fixed_geometry_inversion"
    assert (folder / "COMPLETE").is_file()
    cfg = read_json(folder / "config.json")
    result = read_json(folder / "optimizer_result.json")
    assert result["success"] and cfg["beta_l1"] == 0
    assert cfg["optimized_parameters"] == ["alpha_xx", "alpha_yy"]
    data = np.genfromtxt(folder / "strain_final.csv", delimiter=",", names=True)
    order = np.lexsort((data["measurement_ycoord"], data["measurement_time"]))
    data = data[order]
    time, y = np.unique(data["measurement_time"]), np.unique(data["measurement_ycoord"])
    assert len(data) == len(time) * len(y) == 130 * 18
    np.testing.assert_array_equal(data["measurement_time"], np.repeat(time, len(y)))
    np.testing.assert_array_equal(data["measurement_ycoord"], np.tile(y, len(time)))
    matrices = {key: data[key].reshape(len(time), len(y)) for key in [
        "measurement_values", "simulation_values", "physical_simulation_values", "objective_weight"]}
    obs, pred = matrices["measurement_values"], matrices["simulation_values"]
    weights = matrices["objective_weight"]
    assert np.isfinite(obs).all() and np.isfinite(pred).all()
    assert obs.min() >= 0 and pred.min() >= 0
    # The saved prediction already includes the originally optimized coupling.
    # Do not normalize, shift, rescale, or re-fit it for the figure.
    np.testing.assert_allclose(pred, matrices["physical_simulation_values"] * result["results"]["fitted_C"],
                               rtol=1e-10, atol=1e-22)
    residual = pred - obs
    use = time > 0
    rms = float(np.sqrt(np.mean(residual[use] ** 2)) * 1e6)
    weighted_rms = float(np.sqrt(np.sum(weights[use] * residual[use] ** 2) / np.sum(weights[use])) * 1e6)
    objective = float(0.5 * np.sum(weights[use] * residual[use] ** 2))
    np.testing.assert_allclose(rms, result["results"]["unweighted_rms_after_microstrain"], rtol=1e-10)
    np.testing.assert_allclose(weighted_rms, result["results"]["weighted_rms_after_microstrain"], rtol=1e-10)
    np.testing.assert_allclose(objective, result["results"]["weighted_objective_after"], rtol=1e-10)
    md = 14376 + (y - 50) / 0.3048
    requested = np.array([14375.943359375, 14376.61328125, 14376.947265625])
    channel_indices = [int(np.argmin(np.abs(md - depth))) for depth in requested]
    np.testing.assert_allclose(md[channel_indices], requested, rtol=0, atol=1e-7)
    assert max(obs.max(), pred.max()) * 1e6 <= 2
    metrics = {
        "case": "field_no_reg", "kind": "field_Kxx_Kyy_profiled_amplitude",
        "regularization_beta": 0, "n_optimized": 2,
        "rms_microstrain": rms, "weighted_rms_microstrain": weighted_rms,
        "data_objective": objective, "regularization_objective": 0,
        "zone_Kxx_m2": 10 ** result["theta"][0],
        "zone_Kyy_m2": 10 ** result["theta"][1],
        "saved_amplitude_factor": result["results"]["fitted_C"],
        "geometry_lo_md_ft": cfg["geometry"]["lo_ft"],
        "geometry_hi_md_ft": cfg["geometry"]["hi_ft"],
        "time_min_s": float(time[0]), "time_max_s": float(time[-1]),
        "n_times": len(time), "n_channels": len(y),
        "strain_color_min_microstrain": 0, "strain_color_max_microstrain": 2,
        "observed_min_microstrain": float(obs.min() * 1e6),
        "observed_max_microstrain": float(obs.max() * 1e6),
        "residual_max_abs_microstrain": float(np.max(np.abs(residual)) * 1e6),
        "iterations": result["iterations"], "optimizer_success": True,
    }
    inputs = [folder / x for x in ["COMPLETE", "config.json", "optimizer_result.json", "strain_final.csv"]]
    return dict(config=cfg, result=result, time=time, y=y, md=md, obs=obs, pred=pred,
                residual=residual, indices=channel_indices, metrics=metrics,
                sources=[source_record(x, root) for x in inputs])


def heatmap(ax, time, y, values, norm, cmap):
    return ax.pcolormesh(native_edges(time / 1000, clip=True), native_edges(y, clip=True),
                         np.ma.masked_invalid(values.T * 1e6), shading="flat",
                         norm=norm, cmap=cmap, rasterized=True, antialiased=False,
                         linewidth=0, edgecolors="none")


def time_axis(ax, end_s, labels=True):
    ax.set_xlim(0, end_s / 1000)
    ax.set_xticks([0, 100, 200, 300])
    ax.tick_params(axis="x", labelbottom=labels)
    if labels:
        ax.set_xlabel("Time [1000 s]", labelpad=2)


def profile(ax, values, band, **kwargs):
    low, high = band
    ax.plot([values[0], values[0], values[1], values[1], values[2], values[2]],
            [-25, low, low, high, high, 25], **kwargs)


def synthetic_figure(data: dict) -> plt.Figure:
    cfg, result, m = data["config"], data["result"], data["metrics"]
    fig = plt.figure(figsize=(7.9, 3.45))
    rectangles = [(0.075, 0.285, 0.15, 0.635),
                  (0.305, 0.285, 0.19, 0.635),
                  (0.535, 0.285, 0.19, 0.635),
                  (0.765, 0.285, 0.19, 0.635)]
    axes = [fig.add_axes(r) for r in rectangles]
    a = axes[0]
    # The geometry is explicitly included in each piecewise-constant profile.
    profile(a, 10 ** np.array(cfg["truth"]), cfg["truth_band_m"],
            color=BLACK, label="True", lw=1.5)
    profile(a, result["Kxx_m2"], cfg["assumed_band_m"],
            color=BLUE, label="Recovered", ls="--", lw=1.25)
    a.set_xscale("log")
    a.set_xlim(3e-19, 1e-14)
    a.xaxis.set_major_locator(FixedLocator([1e-18, 1e-16, 1e-14]))
    a.xaxis.set_major_formatter(LogFormatterMathtext())
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlabel(r"$K_{xx}$ [m$^2$]", labelpad=2)
    a.set_ylabel("Model coordinate, y [m]", labelpad=3)
    a.legend(loc="upper left", fontsize=7.3, labelspacing=0.4)
    a.set_title("(a) Permeability", loc="left", pad=7)
    norm = Normalize(m["strain_color_min_microstrain"], m["strain_color_max_microstrain"])
    norm_r = Normalize(m["residual_color_min_microstrain"], m["residual_color_max_microstrain"])
    maps = []
    for ax, values, title, scale in zip(
            axes[1:], (data["obs"], data["pred"], data["residual"]),
            ("(b) Synthetic data", "(c) Predicted", "(d) Residual"), (norm, norm, norm_r)):
        maps.append(heatmap(ax, data["time"], data["y"], values, scale, SYMMETRIC_CMAP))
        time_axis(ax, data["time"][-1])
        ax.set_title(title, loc="left", pad=7)
        ax.tick_params(axis="y", labelleft=False)
    for ax in axes:
        ax.set_ylim(-25, 25)
        ax.set_yticks([-20, -10, 0, 10, 20])
    cb = fig.colorbar(maps[0], cax=fig.add_axes([0.305, 0.122, 0.42, 0.028]),
                      orientation="horizontal", ticks=[norm.vmin, 0, norm.vmax])
    cb.set_label("Axial strain [με]", labelpad=2)
    cbr = fig.colorbar(maps[-1], cax=fig.add_axes([0.765, 0.122, 0.19, 0.028]),
                       orientation="horizontal", ticks=[norm_r.vmin, 0, norm_r.vmax])
    cbr.set_label("Residual [με]", labelpad=2)
    for colorbar in (cb, cbr):
        colorbar.outline.set_linewidth(0.5)
        colorbar.ax.tick_params(labelsize=7, length=2, pad=2)
    return fig


def field_figure(data: dict) -> plt.Figure:
    fig = plt.figure(figsize=(7.9, 3.85))
    map_axes = [fig.add_axes([0.10, 0.25, 0.235, 0.665]),
                fig.add_axes([0.375, 0.25, 0.235, 0.665])]
    norm = Normalize(0, 2)
    maps = []
    for ax, values, title in zip(map_axes, (data["obs"], data["pred"]),
                                ("(a) Observed", "(b) Predicted")):
        maps.append(heatmap(ax, data["time"], data["md"], values, norm, POSITIVE_CMAP))
        time_axis(ax, data["time"][-1])
        ax.set_ylim(data["md"][-1], data["md"][0])
        ax.set_yticks([14374, 14376, 14378])
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.set_title(title, loc="left", pad=8)
        for i, color in zip(data["indices"], TRACE_COLORS):
            ax.axhline(data["md"][i], color=color, lw=0.7, ls=(0, (3, 2)), alpha=0.9)
    map_axes[0].set_ylabel("Measured depth [ft]", labelpad=3)
    map_axes[1].tick_params(axis="y", labelleft=False)
    cb = fig.colorbar(maps[0], cax=fig.add_axes([0.10, 0.105, 0.51, 0.026]),
                      orientation="horizontal", ticks=[0, 1, 2])
    cb.set_label("Positive axial strain [με]", labelpad=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    for j, (i, color) in enumerate(zip(data["indices"], TRACE_COLORS)):
        ax = fig.add_axes([0.735, 0.722 - j * 0.273, 0.237, 0.193])
        ax.plot(data["time"] / 1000, data["obs"][:, i] * 1e6,
                color=BLACK, lw=1.0, label="Observed")
        ax.plot(data["time"] / 1000, data["pred"][:, i] * 1e6,
                color=color, lw=1.4, ls="--", label="Predicted")
        time_axis(ax, data["time"][-1], labels=j == 2)
        ax.set_ylim(-0.03, 2.0)
        ax.set_yticks([0, 1, 2])
        ax.set_ylabel("Strain [με]", labelpad=2, fontsize=8)
        ax.set_title(f"({chr(99 + j)}) {data['md'][i]:.3f} ft", loc="left", pad=5, color=color,
                     fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.5, pad=2)
        if j == 0:
            ax.legend(loc="upper left", ncol=1, fontsize=6.7, labelspacing=0.2,
                       handlelength=1.5, borderaxespad=0.2)
    return fig


def audit_figure(fig: plt.Figure, stem: str) -> dict:
    """Record actual artist text and detect non-English text or cropped labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text()]
    assert all(not any("\u4e00" <= ch <= "\u9fff" for ch in t.get_text()) for t in texts)
    outside = []
    bounds = fig.bbox
    for t in texts:
        bb = t.get_window_extent(renderer)
        if bb.width and bb.height and (bb.x0 < -1 or bb.y0 < -1 or
                                       bb.x1 > bounds.width + 1 or bb.y1 > bounds.height + 1):
            outside.append(t.get_text())
    assert not outside, f"Cropped labels in {stem}: {outside}"
    return {"figure": stem, "english_only": True, "cropped_labels": outside,
            "text": sorted(set(t.get_text() for t in texts)),
            "width_in": float(fig.get_figwidth()), "height_in": float(fig.get_figheight())}


def make_contact_sheet(out: Path, entries: list[dict]) -> None:
    width, height = 760, 400
    sheet = Image.new("RGB", (width * 3, height * 4), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf", 19)
    for n, entry in enumerate(entries):
        x, y = (n % 3) * width, (n // 3) * height
        image = Image.open(out / "preview" / (entry["stem"] + ".png")).convert("RGB")
        image.thumbnail((width - 20, height - 52), Image.Resampling.LANCZOS)
        sheet.paste(image, (x + (width - image.width) // 2, y + 6))
        draw.text((x + 24, y + height - 38), f"{entry['number']:02d}  {entry['english_name']}",
                  fill=BLACK, font=font)
    sheet.save(out / "all_experiments_overview.png", dpi=(200, 200))


def science(value: float) -> str:
    return f"{value:.4e}"


def explanation(entry: dict) -> tuple[str, str]:
    name, m = entry["name"], entry["metrics"]
    if name == "field_no_reg":
        return (
            "这张图展示固定最新几何后的现场无正则化拟合。左侧两幅热图在完全相同的求解器采样时间、测量井深和色标下比较观测与预测；"
            "右侧三条通道曲线对应热图中的有色虚线，分别为 14375.943、14376.613、14376.947 ft。"
            f"全部 18 通道、t > 0 的未加权 RMS 为 **{m['rms_microstrain']:.4f} με**，原目标的加权 RMS 为 {m['weighted_rms_microstrain']:.4f} με。"
            "本实验沿用已有的正半波处理，不能用于解释负应变或完整应变符号。预测直接读取已保存结果，包含原反演的解析幅值因子，出图时没有重新缩放。"
            "现场实验实际优化的是高渗区 Kxx、Kyy，幅值因子在每次评价中解析计算；它与前述三层各一个 Kxx 的合成实验参数化不同。"
            f"固定高渗区范围为 {m['geometry_lo_md_ft']:.6f}–{m['geometry_hi_md_ft']:.6f} ft，"
            f"结果 Kxx = {science(m['zone_Kxx_m2'])} m²，Kyy = {science(m['zone_Kyy_m2'])} m²。"
            "原配置记录的压力过冲问题仍是模型解释的限制，较小应变误差不能消除这个限制。",
            "Unregularized RFS-DSS history match with the previously selected geometry. "
            "(a,b) Observed and predicted positive axial strain on the saved solver sampling grid. "
            "(c–e) Channel histories at the measured depths marked by colored dashed lines. "
            "The saved prediction includes the amplitude factor from the inversion. "
            "Negative strain is excluded by the existing positive-part processing."
        )
    base = (f"中央高渗带 Kxx 恢复为 **{science(m['Kxx_fracture_m2'])} m²**，相对真值偏差为 "
            f"**{m['fracture_Kxx_error_pct']:+.3f}%**；下部和上部基质分别为 "
            f"{science(m['Kxx_lower_m2'])}、{science(m['Kxx_upper_m2'])} m²。"
            f"观测拟合 RMS 为 **{m['rms_microstrain']:.6f} με**。")
    if name.startswith("clean"):
        if name.endswith("no_reg"):
            text = ("这是论文三参数主线的干净数据恢复：几何正确，只优化三层各自的 Kxx，不加正则项。"
                    "真值与恢复曲线几乎重合，残差降至数值误差量级。" + base +
                    "它检验同网格、同正演设置下的实现一致性，不等同于独立网格验证或现场唯一性证明。")
        else:
            text = ("这是图 01 的 L1 成对对照，观测、几何、初值与边界相同，只加入既定的三参数平滑 L1 惩罚。"
                    "与无正则结果相比，恢复剖面与拟合误差变化很小。" + base +
                    "本例支持在这一干净三参数设置下关闭该强度的惩罚，不代表所有条件下都不需要正则化。")
        context = "Noise-free three-layer recovery with correct geometry"
    elif name.startswith("rfsdss"):
        level = m["nominal_noise_floor_pct"]
        text = (f"该实验在共同干净真值上加入名义噪声底 {level}% 的固定类 RFS-DSS 噪声实现，然后进行三 Kxx 无正则化反演。"
                f"名义档位并非总噪声 RMS；实际总噪声 RMS 为 {m['noise_rms_microstrain']:.4f} με，"
                f"相对于干净信号通道峰值中位数为 **{m['realized_noise_rms_pct']:.3f}%**。" + base +
                f"预测相对干净真值的 RMS 为 {m['prediction_vs_clean_truth_rms_microstrain']:.4f} με。"
                "热图残差保留噪声和尖峰，未为改善外观而平滑。这里只是一份固定噪声实现，不能作为统计置信区间。")
        context = (f"Three-layer recovery with an RFS-DSS-like synthetic noise model "
                   f"at a nominal {level}% noise floor (realized total noise RMS: "
                   f"{m['realized_noise_rms_pct']:.3f}% of the median clean channel peak)")
    else:
        shift = int(m["geometry_offset_m"])
        no_reg = name.endswith("no_reg")
        text = (f"真值高渗带仍为 y = [−3, 3] m，反演假设整体沿 +y 偏移 {shift} m，"
                f"即 y = [{-3 + shift}, {3 + shift}] m；只优化三个 Kxx，几何不再优化。"
                + ("本图不加正则项。" if no_reg else "本图为同一错位条件的 L1 成对对照。") + base +
                "剖面面板同时保留真实与假设边界的位置，残差热图显示几何错位不能完全靠调整渗透率补偿。"
                + ("与对应无正则结果的残差相近，说明这一强度的正则项没有修复错误几何。" if not no_reg else
                   "与正确几何的干净恢复相比，误差增大且中央高渗带渗透率向下偏移。"))
        context = (f"Three-layer recovery with the assumed high-permeability band shifted by +{shift} m "
                   f"along the model y coordinate")
    reg = "without regularization" if m["regularization_beta"] == 0 else "with the three-parameter smoothed L1 penalty"
    caption = (f"{context}, {reg}. "
               "(a) True and recovered layer permeabilities, including their boundary positions. "
               "(b,c) Synthetic observations and final forward prediction. "
               "(d) Prediction minus observation. Both strain signs are retained. "
               "The residual uses the separately labeled color scale.")
    return text, caption


def write_document(out: Path, entries: list[dict], root: Path, experiment: Path,
                   timestamp: str, pending: list[dict], prepared_only: list[str]) -> None:
    e = str(experiment.relative_to(root))
    rows = []
    for item in entries:
        m = item["metrics"]
        rms = f"{m['rms_microstrain']:.6f}"
        noise = f"{m['realized_noise_rms_pct']:.3f}%" if m.get("nominal_noise_floor_pct", 0) else "—"
        k = science(m["Kxx_fracture_m2"]) if "Kxx_fracture_m2" in m else "见图 11"
        rows.append(f"| {item['number']:02d} | {item['chinese_name']} | {k} | {rms} | {noise} |")
    lines = [
        "# DSS History Match：已完成实验图件说明", "",
        f"整理时间：{timestamp}（America/Denver）。本包包含 **11 组已完成反演，各一张独立图**。",
        "以本轮独立运行目录中的 `COMPLETE` 和优化器成功结果为准，不把单次正演完成或仅有配置文件视为反演完成。",
        "",
        "## 文件与阅读方式", "",
        "- `png/`：600 dpi、白底 PNG，适合直接放入 PPT。",
        "- `pdf/`、`svg/`：独立矢量文档，文字与曲线保留为矢量，热图以 600 dpi 栅格嵌入。",
        "- [全部实验 PDF](all_experiments.pdf)：每页一组实验，共 11 页。",
        "- [总览图](all_experiments_overview.png)：仅供快速选图，正式使用请选独立文件。",
        "- `metrics.csv`：由最终保存数组复算、并与优化器记录核对的指标；`manifest.json`：输入文件路径、SHA-256 和实验设置。",
        "- `plot_completed_results.py`：本次绘图脚本；`quality_checks.json`：数据、单位、图中文字和裁切检查记录。",
        "",
        "图面沿用既有白底、细轴线、渗透率剖面与应变热图风格，使用 Liberation Sans；无大标题、解释段落或页脚。",
        "图中只保留英文面板名、坐标、图例和色标；下列英文图注可直接用于稿件，未写进图片。",
        "",
        "## 实验索引", "",
        "| 图号 | 实验 | 中央高渗带 Kxx [m²] | 拟合 RMS [με] | 实际总噪声 RMS / 参考幅度 |",
        "|---|---|---:|---:|---:|", *rows, "",
        "RMS 均排除 t = 0；合成实验按全部通道、t > 0 的保存样本等权计算；现场表内列出未加权 RMS。",
        "现场与合成实验的数据、自由参数和处理流程不同，不能直接按 RMS 数字比较方法优劣。",
        "",
        "## 统一绘图口径", "",
        "1. **数据与时间。** 直接读取已完成反演的观测数组和最终正演数组；保留原有相对时间零点。横轴为保存秒数除以 1000，不进行时移或峰值对齐。合成数据为 130 个原生时间、500 个观测点，0–384288 s；现场为 130 个求解器采样时间、18 个测量通道，0–384301.087267 s。时间间距非均匀，热图使用实际时间坐标构造单元，不将输出序号当作等间距时间。",
        "2. **单位与符号。** 保存的无量纲应变乘 10⁶ 得到 με；合成模型坐标 y 以 m 表示。现场井深按既有映射 `MD_ft = 14376 + (y_m − 50) / 0.3048` 恢复，ft 为 measured depth，深度向下增大。渗透率保持 m²，剖面横轴为对数坐标。",
        "3. **处理流程。** 本次仅出图，不重算基线或温度校正，不做额外平滑、插值重采样或正负翻转。合成数据保留全部正负值；现场沿用原反演已保存的正半波观测及预测，色标明确标为 `Positive axial strain`。没有把缺测值填为零：本批保存矩阵经检查均为完整有限值。热图单元边界取相邻原生坐标中点，边缘截于首末保存坐标。",
        "4. **色标。** 全部色标均无数值截断。图 01–02、07–10 的观测/预测共用 −40 至 +40 με；图 03–06 共用 −90 至 +90 με。合成应变与残差均使用以零为中心的蓝—白—红发散色标。残差定义为预测减观测，图 01–02 为 ±0.002 με，图 03–06 为 ±80 με，图 07–08 为 ±6 με，图 09–10 为 ±12 με。同一对照组的范围相同；不同组不能直接按残差颜色饱和度比较误差。图 11 的观测/预测为 0–2 με。",
        "5. **三参数定义。** 三层从下到上为下部基质—中央高渗带—上部基质，真值 Kxx = [1e−18, 3e−15, 1e−18] m²，高渗带 y = [−3, 3] m。每层各优化一个 Kxx；Kyy = Kzz = 1e−18 m² 固定。200×200 是正演网格，不是 200 变量的逐层反演。无正则化仍保留原参数边界。",
        "6. **L1 对照。** 三层 L1 对照保留 `beta = 2e−11`，恰好对三个 `theta = log10(Kxx / m²)` 参数施加原平滑 L1：`beta × Σ[sqrt((theta + 18)² + 0.05²) − 0.05]`；其余合成设置不变。该惩罚与早期逐层参数展开的 L1 不同，不能直接比较惩罚数值。",
        "7. **噪声来源。** 图 03–06 使用历史代码构造的**类 RFS-DSS 合成噪声模型**，不是从实测 RFS-DSS 背景中直接提取的噪声。组成包括通道白噪声底、通道漂移、共模漂移和稀疏重尾尖峰。复用旧观测减旧干净数据得到的固定噪声实现，并按新旧干净响应的通道峰值中位数比例缩放；本次未重新抽样。1/2/5/10% 是名义噪声底档位，实际总噪声 RMS 更大，见上表。参考幅度 `median_channel(max_t>0(abs(clean_strain))) = 13.5893426934 με`。",
        "8. **现场口径。** 图 11 读取保存的求解器采样观测与预测，既有采样过程已在反演前完成，本次没有对原生现场数据再插值。图用于展示该目标函数下的结果，不是原始 RFS-DSS QC 图。未将相对时间重新解释为关井或恢复生产时刻，也未添加由曲线猜测的操作线。",
        "",
        "## 逐图说明与英文图注", "",
    ]
    for item in entries:
        stem = item["stem"]
        text, caption = explanation(item)
        lines += [f"### 图 {item['number']:02d}｜{item['chinese_name']}", "",
                  f"[PNG](png/{stem}.png) · [PDF](pdf/{stem}.pdf) · [SVG](svg/{stem}.svg)", "",
                  text, "", f"**English caption:** {caption}", ""]
    lines += [
        "## 数据来源与复现", "",
        f"- 本轮合成观测与最终预测：`{e}/runs/three_layer/<case>/observations.npz`、`prediction_final.npz`；最终参数：同目录 `result.json`；完整设置：`config.json`。",
        f"- 共同干净真值：`{e}/shared_truth/prediction.npz`。",
        f"- 现场结果：`{e}/runs/field_phase7_no_reg/fixed_geometry_inversion/strain_final.csv`、`optimizer_result.json`、`config.json`。",
        "- 噪声实现：`scripts/DSS_history_match/optimizer_input_file_test/perm5layer_100_v5strain_zonal2p/noise_data/measurement_data_rfsdss_<n>pct.csv` 与 `measurement_data_clean.csv` 之差；构造说明见 `optimizer_input_file_test/perm5layer_100_v4strain_rfsdss/README_rfsdss_workflow.md`。",
        "- 风格参考：`second_comp_figures/slide15_clean_recovery_preview.png`、`second_comp_revision_20261029/assets/S19_marked_channels.png`。保留科研内容布局，删去旧演示稿的大标题及额外注释。",
        "",
        "在原项目环境中运行（只读结果，不启动模拟）：", "", "```bash",
        f"python {e}/plot_completed_results.py --root /path/to/bakken_mariner --out /path/to/output",
        "```", "",
        "可使用 `--only clean_no_reg field_no_reg` 单独重导出指定图；全量运行同时更新总览、11 页 PDF、说明及打包文件。",
        "需要 Python、NumPy、Matplotlib、Pillow 与 Liberation Sans；输入文件均按 `manifest.json` 中相对项目路径定位。",
        "",
        "## 尚未纳入", "",
        "本包针对本轮已完成的三层主线及最终现场对照，不重复收录旧的逐层反演图。以下本轮旧两区兼容对照在整理快照时尚无完整反演成功结果，未用中间迭代冒充最终图：", "",
    ]
    for p in pending:
        lines.append(f"- `{p['case']}`：{p['state']}。")
    lines += ["", f"另有 {len(prepared_only)} 组旧 v6 网格配置只做了准备，未加入本轮自动运行队列，不计入上述待完成实验。",
              "", "这些案例完成后可另加图号；当前 11 幅图与本说明对应的完成状态和指标均已冻结记录。", ""]
    (out / "图件说明.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", nargs="+", choices=[c[0] for c in CASES])
    parser.add_argument("--documentation-only", action="store_true",
                        help="Refresh the documentation/manifest/archive, preserving existing figure exports")
    args = parser.parse_args()
    root = project_root(args.root)
    experiment = root / "scripts/DSS_history_match/experiments/20261117_no_regularization"
    out = (args.out or root / "figs/DSS_completed_experiments_20261130").resolve()
    for d in ("png", "pdf", "svg", "preview"):
        (out / d).mkdir(parents=True, exist_ok=True)
    configure_style()
    entries = []
    for number, (name, chinese, english) in enumerate(CASES, 1):
        data = load_field(root, experiment) if name == "field_no_reg" else load_synthetic(root, experiment, name)
        stem = f"{number:02d}_{name}"
        entries.append(dict(number=number, name=name, stem=stem, chinese_name=chinese,
                            english_name=english, metrics=data["metrics"], sources=data["sources"], data=data))
    timestamp = datetime.now(ZoneInfo("America/Denver")).isoformat(timespec="seconds")
    if args.documentation_only:
        assert not args.only, "--documentation-only and --only cannot be combined"
        audits = read_json(out / "quality_checks.json")["figures"]
        assert len(audits) == len(entries)
        for item in entries:
            for fmt in ("png", "pdf", "svg"):
                assert (out / fmt / (item["stem"] + "." + fmt)).is_file()
    else:
        audits = []
    pages = PdfPages(out / "all_experiments.pdf", metadata={"Title": "DSS History Match: completed experiments"}) if not (args.only or args.documentation_only) else None
    try:
        for item in entries:
            if args.documentation_only:
                continue
            if args.only and item["name"] not in args.only:
                continue
            fig = field_figure(item["data"]) if item["name"] == "field_no_reg" else synthetic_figure(item["data"])
            audits.append(audit_figure(fig, item["stem"]))
            for fmt in ("png", "pdf", "svg"):
                metadata = {"Title": item["english_name"]} if fmt in ("pdf", "svg") else None
                fig.savefig(out / fmt / (item["stem"] + "." + fmt), dpi=600, metadata=metadata)
            fig.savefig(out / "preview" / (item["stem"] + ".png"), dpi=160)
            if pages:
                pages.savefig(fig, dpi=600)
            plt.close(fig)
            print(json.dumps({"figure": item["stem"], "rms_microstrain": item["metrics"]["rms_microstrain"]}), flush=True)
    finally:
        if pages:
            pages.close()
    if args.only:
        (out / "partial_quality_checks.json").write_text(json.dumps(audits, indent=2))
        return
    (out / "partial_quality_checks.json").unlink(missing_ok=True)
    pending, prepared_only = [], []
    for f in sorted((experiment / "runs/legacy_two_zone").glob("*/*/config.json")):
        folder = f.parent
        if folder.name not in SCHEDULED_LEGACY:
            prepared_only.append(str(folder.relative_to(experiment / "runs")))
            continue
        if (folder / "COMPLETE").exists() and (folder / "result.json").exists():
            continue
        status = read_json(folder / "status.json") if (folder / "status.json").exists() else {}
        state = "运行中（尚未完成）" if status.get("stage") == "forward" else "排队，尚未启动"
        if status.get("stage") == "failed":
            state = "中止，未获得成功结果"
        pending.append({"case": str(folder.relative_to(experiment / "runs")), "state": state})
    fieldnames = list(dict.fromkeys(k for entry in entries for k in entry["metrics"]))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(item["metrics"] for item in entries)
    source_refs = [experiment / "shared_truth/prediction.npz", experiment / "suite.py",
                   experiment / "run_field_no_reg.py", experiment / "run_batch.py", Path(__file__).resolve()]
    noise_dir = root / "scripts/DSS_history_match/optimizer_input_file_test/perm5layer_100_v5strain_zonal2p/noise_data"
    source_refs += [noise_dir / "measurement_data_clean.csv"]
    source_refs += [noise_dir / f"measurement_data_rfsdss_{i}pct.csv" for i in [1, 2, 5, 10]]
    source_refs += [root / "second_comp_figures/slide15_clean_recovery_preview.png",
                    root / "second_comp_revision_20261029/assets/S19_marked_channels.png"]
    common_sources = [source_record(f, root) for f in source_refs]
    manifest = {"created_local": timestamp, "timezone": "America/Denver", "project_root": str(root),
                "n_figures": len(entries), "completed_inversions_only": True,
                "script": str(Path(__file__).resolve()), "figure_font": "Liberation Sans",
                "png_dpi": 600, "rasterized_heatmaps": True,
                "residual_definition": "prediction minus observation",
                "additional_smoothing": False, "additional_time_shift": False,
                "missing_filled_with_zero": False, "nonuniform_time_preserved": True,
                "noise_origin": "Synthetic RFS-DSS-like model, reused fixed realization, not measured noise",
                "common_sources": common_sources,
                "experiments": [{k: v for k, v in item.items() if k != "data"} for item in entries],
                "incomplete_legacy_controls": pending, "prepared_only_legacy_configs": prepared_only}
    # Guard against accidental input changes during plotting.
    for record in [*common_sources, *(r for item in entries for r in item["sources"])]:
        assert source_record(root / record["path"], root)["sha256"] == record["sha256"]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (out / "quality_checks.json").write_text(json.dumps({
        "final_arrays_match_saved_objectives": True, "time_and_channel_coordinates_checked": True,
        "field_saved_scaling_checked": True, "finite_data_no_zero_fill": True,
        "color_limits_cover_all_values": True, "input_hashes_unchanged": True,
        "n_figures": len(entries), "n_pdf_pages_written": len(entries), "figures": audits,
    }, indent=2))
    write_document(out, entries, root, experiment, timestamp, pending, prepared_only)
    make_contact_sheet(out, entries)
    script_copy = out / "plot_completed_results.py"
    if Path(__file__).resolve() != script_copy:
        shutil.copy2(__file__, script_copy)
    bundle = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                archive.write(f, arcname=str(Path(out.name) / f.relative_to(out)))
    print(json.dumps({"output": str(out), "bundle": str(bundle), "figures": len(entries)}), flush=True)


if __name__ == "__main__":
    main()
