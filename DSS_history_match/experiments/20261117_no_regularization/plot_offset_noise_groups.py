#!/usr/bin/env python3
"""Export completed unregularized three-Kxx inversions in two report folders.

Each case is an independent figure. Category and combined PDFs have one figure
per page. This script reads archived results and never starts an inversion.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
import zipfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

GROUPS = {
    "offset": {
        "title": "Offset：高渗带位置敏感性",
        "map_limit": 40.0,
        "residual_limit": 12.0,
        "cases": [
            ("clean_no_reg", "offset_0m", "Offset = 0 m", "正确几何的干净基准"),
            ("shift_1m_no_reg", "offset_1m", "Offset = +1 m", "高渗带沿 +y 错位 1 m"),
            ("shift_2m_no_reg", "offset_2m", "Offset = +2 m", "高渗带沿 +y 错位 2 m"),
        ],
    },
    "noise_floor": {
        "title": "Noise floor：噪声敏感性",
        "map_limit": 90.0,
        "residual_limit": 80.0,
        "cases": [
            ("clean_no_reg", "noise_floor_0pct", "Noise floor = 0%", "无噪声基准"),
            ("rfsdss_1pct_no_reg", "noise_floor_1pct", "Noise floor = 1%", "名义噪声底 1%"),
            ("rfsdss_2pct_no_reg", "noise_floor_2pct", "Noise floor = 2%", "名义噪声底 2%"),
            ("rfsdss_5pct_no_reg", "noise_floor_5pct", "Noise floor = 5%", "名义噪声底 5%"),
            ("rfsdss_10pct_no_reg", "noise_floor_10pct", "Noise floor = 10%", "名义噪声底 10%"),
        ],
    },
}


def find_root(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    for path in candidates:
        if (path / "scripts/DSS_history_match/experiments/20261117_no_regularization/plot_completed_results.py").exists():
            return path.resolve()
    raise FileNotFoundError("Provide --root /path/to/bakken_mariner")


def load_plot_support(root: Path):
    path = root / "scripts/DSS_history_match/experiments/20261117_no_regularization/plot_completed_results.py"
    spec = importlib.util.spec_from_file_location("dss_report_support", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, records: list[dict]) -> None:
    keys = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def english_caption(group: str, item: dict) -> str:
    m = item["metrics"]
    if group == "offset":
        context = (f"Three-layer permeability recovery with the assumed high-permeability band "
                   f"shifted by {m['geometry_offset_m']:+g} m along y, using noise-free data.")
    else:
        context = (f"Three-layer permeability recovery with correct geometry and a nominal "
                   f"{m['nominal_noise_floor_pct']:g}% noise floor.")
        if m["nominal_noise_floor_pct"]:
            context += (f" The RFS-DSS-like synthetic noise realization has a total RMS of "
                        f"{m['realized_noise_rms_pct']:.3f}% of the median clean channel peak.")
    return (context + " All three layer Kxx values are inverted without regularization. "
            "(a) True and recovered permeability profiles. "
            "(b,c) Synthetic observations and final forward prediction. "
            "(d) Prediction minus observation. Native sampling and both strain signs are retained. "
            "Color limits are identical within this category.")


def group_document(group: str, items: list[dict], prefix: str = "") -> list[str]:
    cfg = GROUPS[group]
    lines = [f"## {cfg['title']}", ""]
    if group == "offset":
        lines += [
            "这组实验使用同一份无噪声观测。真实高渗带为 y = [−3, 3] m，反演假设位置分别为 [−3, 3]、[−2, 4]、[−1, 5] m。"
            "几何位置固定，只优化三层各自的 Kxx，用于观察错误位置怎样影响渗透率恢复。",
            "",
            "位置从 0 增至 +1、+2 m 后，中央高渗带 Kxx 分别低估约 16.5%、48.5%，拟合 RMS 由约 0.000675 增至 0.926、1.802 με。"
            "这表明本组实验中的位置误差不能完全靠改变三个渗透率补偿。", "",
        ]
    else:
        lines += [
            "这组实验保持几何正确，使用名义噪声底 0%、1%、2%、5%、10% 的观测进行三 Kxx 反演。"
            "噪声来自历史代码的类 RFS-DSS 合成模型，包含通道白噪声底、漂移、共模项和重尾尖峰；不是直接从实测背景中提取的噪声。"
            "复用原有固定噪声实现，本次没有重新抽样。", "",
            "名义档位表示噪声底，不等于总噪声 RMS。1%、2%、5%、10% 对应的实际总噪声 RMS / 参考幅度约为 "
            "2.466%、4.960%、11.942%、25.824%；参考幅度为干净信号通道峰值中位数 13.5893426934 με。"
            "最高噪声档下，中央高渗带 Kxx 偏高约 47%；这些结果只对应已有的固定噪声实现，不是统计置信区间。", "",
        ]
    lines += [
        f"本类观测与预测统一色标为 ±{cfg['map_limit']:g} με，残差统一为 ±{cfg['residual_limit']:g} με；均以零为中心，无值截断。",
        "组内可直接比较颜色强弱。干净基准残差在这一共同尺度上接近白色；其非零数值仍完整保留在指标中。", "",
        f"[本类逐页 PDF]({prefix}{group}_results.pdf)：每页一组实验。", "",
        "| 独立图 | 中央高渗带 Kxx [m²] | 相对真值偏差 | 拟合 RMS [με] | 实际噪声 RMS / 参考幅度 |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in items:
        m = item["metrics"]
        lines.append(f"| [{item['condition']} ]({prefix}png/{item['file_stem']}.png) | "
                     f"{m['Kxx_fracture_m2']:.4e} | {m['fracture_Kxx_error_pct']:+.3f}% | "
                     f"{m['rms_microstrain']:.6f} | {m['realized_noise_rms_pct']:.3f}% |")
    lines += [""]
    for item in items:
        m = item["metrics"]
        stem = item["file_stem"]
        lines += [f"### {item['condition']}｜{item['chinese_label']}", "",
                  f"[PNG]({prefix}png/{stem}.png) · [PDF]({prefix}pdf/{stem}.pdf) · [SVG]({prefix}svg/{stem}.svg)", "",
                  f"中央高渗带 Kxx = {m['Kxx_fracture_m2']:.4e} m²（真值 3e−15 m²），"
                  f"相对偏差 {m['fracture_Kxx_error_pct']:+.3f}%；观测拟合 RMS = {m['rms_microstrain']:.6f} με。",
                  "", f"**English caption:** {english_caption(group, item)}", ""]
    return lines


def common_notes() -> list[str]:
    return [
        "## 数据与出图口径", "",
        "- 全部图对应已完成、优化成功且正则化系数为 0、惩罚项为 0 的三层 Kxx 实验。",
        "- 真值从下到上为 Kxx = [1e−18, 3e−15, 1e−18] m²，Kyy = Kzz = 1e−18 m² 固定。网格为正演离散，未使用逐层多参数反演。",
        "- 横轴是原保存秒数除以 1000，保留原时间零点及非均匀时间坐标；130 个时间、500 个观测点，0–384288 s。",
        "- 无量纲应变乘 10⁶ 转为 με。保留正负符号、原有基线和全部原生采样，不增加平滑或时移，缺测不填零；当前保存矩阵均通过有限值检查。",
        "- 残差为预测减观测；RMS 按所有通道的 t > 0 保存样本等权计算。由绘图数组复算后，与保存的优化器指标核对一致。",
        "- 0 m offset 与 0% noise floor 来自同一组干净无正则化基准。为使两类包各自完整，基准在两类各放一份；仅组内统一色标不同，数据和拟合结果相同。",
        "- PNG 为 600 dpi；PDF、SVG 的文字与曲线为矢量，热图按 600 dpi 嵌入。图内为英文，中文解释及英文图注独立保存在本文档。",
        "- 合成观测与预测来自原项目 `scripts/DSS_history_match/experiments/20261117_no_regularization/runs/three_layer/<case>/observations.npz`、`prediction_final.npz`；参数和设置见相同目录的 `result.json`、`config.json`。输入哈希和对应关系保留在 `manifest.json`。",
        "- `plot_offset_noise_groups.py` 为分类导出脚本，复用原项目 `plot_completed_results.py` 的读取、指标校验和绘图函数；在原项目环境中使用 `--root /path/to/bakken_mariner` 运行即可复现，不启动数值模拟。", "",
    ]


def archive_directory(source: Path, target: Path) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(source.rglob("*")):
            if file.is_file():
                archive.write(file, arcname=str(Path(source.name) / file.relative_to(source)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--group", choices=list(GROUPS), help="Export only one category")
    args = parser.parse_args()
    root = find_root(args.root)
    experiment = root / "scripts/DSS_history_match/experiments/20261117_no_regularization"
    out = (args.out or root / "figs/DSS_offset_noise_floor_no_reg_20261130").resolve()
    out.mkdir(parents=True, exist_ok=True)
    support = load_plot_support(root)
    support.configure_style()
    plt = support.plt
    PdfPages = support.PdfPages
    selected = [args.group] if args.group else list(GROUPS)
    names = set(case[0] for key in selected for case in GROUPS[key]["cases"])
    cache = {name: support.load_synthetic(root, experiment, name) for name in names}
    for name, data in cache.items():
        assert name.endswith("no_reg")
        assert data["config"]["beta"] == data["result"]["beta"] == 0
        assert data["result"]["regularization"] == 0
        assert data["result"]["n_optimized"] == 3
    now = datetime.now(ZoneInfo("America/Denver")).isoformat(timespec="seconds")
    common_sources = [support.source_record(experiment / "shared_truth/prediction.npz", root),
                      support.source_record(experiment / "plot_completed_results.py", root),
                      support.source_record(Path(__file__).resolve(), root)]
    all_items, all_audits, group_manifests = [], [], {}
    combined_path = out / "offset_and_noise_floor_results.pdf"
    with PdfPages(combined_path, metadata={"Title": "Offset and noise floor: unregularized results"}) as combined:
        for group in selected:
            cfg = GROUPS[group]
            folder = out / group
            for fmt in ("png", "pdf", "svg"):
                (folder / fmt).mkdir(parents=True, exist_ok=True)
            items, audits = [], []
            with PdfPages(folder / f"{group}_results.pdf", metadata={"Title": f"{group}: unregularized results"}) as category_pdf:
                for name, stem, condition, chinese in cfg["cases"]:
                    original = cache[name]
                    data = dict(original)
                    data["metrics"] = dict(original["metrics"])
                    data["metrics"].update(
                        strain_color_min_microstrain=-cfg["map_limit"],
                        strain_color_max_microstrain=cfg["map_limit"],
                        residual_color_min_microstrain=-cfg["residual_limit"],
                        residual_color_max_microstrain=cfg["residual_limit"])
                    assert support.np.max(support.np.abs(data["residual"])) * 1e6 <= cfg["residual_limit"]
                    assert max(support.np.max(support.np.abs(data["obs"])),
                               support.np.max(support.np.abs(data["pred"]))) * 1e6 <= cfg["map_limit"]
                    item = dict(group=group, case=name, file_stem=stem, condition=condition,
                                chinese_label=chinese, metrics=data["metrics"], sources=data["sources"])
                    fig = support.synthetic_figure(data)
                    audits.append(support.audit_figure(fig, stem))
                    for fmt in ("png", "pdf", "svg"):
                        metadata = {"Title": condition} if fmt != "png" else None
                        fig.savefig(folder / fmt / f"{stem}.{fmt}", dpi=600, metadata=metadata)
                    preview = out / "preview"
                    preview.mkdir(exist_ok=True)
                    fig.savefig(preview / f"{stem}.png", dpi=160)
                    category_pdf.attach_note(english_caption(group, item))
                    category_pdf.savefig(fig, dpi=600)
                    combined.attach_note(english_caption(group, item))
                    combined.savefig(fig, dpi=600)
                    plt.close(fig)
                    items.append(item)
                    print(json.dumps({"group": group, "figure": stem, "beta": 0}), flush=True)
            group_manifest = dict(created_local=now, group=group, all_unregularized=True,
                                  n_figures=len(items), common_sources=common_sources, experiments=items)
            (folder / "manifest.json").write_text(json.dumps(group_manifest, ensure_ascii=False, indent=2))
            (folder / "quality_checks.json").write_text(json.dumps({
                "all_beta_zero": True, "all_penalties_zero": True, "n_pdf_pages_written": len(items),
                "final_arrays_match_saved_objectives": True, "native_time_preserved": True,
                "color_limits_common_within_category": True, "all_values_within_color_limits": True,
                "figures": audits}, indent=2))
            group_doc = [f"# {cfg['title']}", "", f"整理时间：{now}。每个实验为一张独立图，全部使用无正则化结果。", ""]
            group_doc += group_document(group, items) + common_notes()
            (folder / "图件说明.md").write_text("\n".join(group_doc), encoding="utf-8")
            write_csv(folder / "metrics.csv", [item["metrics"] for item in items])
            copy = folder / "plot_offset_noise_groups.py"
            if copy.resolve() != Path(__file__).resolve():
                shutil.copy2(__file__, copy)
            group_manifests[group] = group_manifest
            all_items += items
            all_audits += audits
    unique_names = {item["case"] for item in all_items}
    manifest = dict(created_local=now, timezone="America/Denver", all_unregularized=True,
                    n_figure_files=len(all_items), n_unique_experiments=len(unique_names),
                    common_baseline_repeated=(len(selected) == 2), groups=group_manifests)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    root_doc = ["# Offset 与 Noise floor：无正则化结果分类", "",
                f"整理时间：{now}。仅整理现有已完成实验。", "",
                f"共 {len(all_items)} 张独立图，对应 {len(unique_names)} 组不同实验；干净基准在两类各放一份。", "",
                "- `offset/`：Offset = 0、+1、+2 m。",
                "- `noise_floor/`：名义 Noise floor = 0%、1%、2%、5%、10%。",
                "- 每类目录均含 `png/`、`pdf/`、`svg/`、中文说明、指标与绘图脚本。",
                "- [两类合并逐页 PDF](offset_and_noise_floor_results.pdf)：每页一个实验，不拼成跨实验大图。", ""]
    for group in selected:
        root_doc += group_document(group, group_manifests[group]["experiments"], prefix=f"{group}/")
    root_doc += common_notes()
    (out / "图件说明.md").write_text("\n".join(root_doc), encoding="utf-8")
    write_csv(out / "metrics.csv", [dict(category=x["group"], **x["metrics"]) for x in all_items])
    script_copy = out / "plot_offset_noise_groups.py"
    if script_copy.resolve() != Path(__file__).resolve():
        shutil.copy2(__file__, script_copy)
    for record in common_sources + [s for item in all_items for s in item["sources"]]:
        assert digest(root / record["path"]) == record["sha256"]
    (out / "quality_checks.json").write_text(json.dumps({
        "n_figures": len(all_items), "n_unique_experiments": len(unique_names),
        "all_beta_zero": True, "all_penalties_zero": True, "input_hashes_unchanged": True,
        "n_combined_pdf_pages_written": len(all_items), "figures": all_audits}, indent=2))
    for group in selected:
        target = out.parent / f"DSS_{group}_no_reg_20261130.zip"
        archive_directory(out / group, target)
    archive_directory(out, out.with_suffix(".zip"))
    print(json.dumps({"output": str(out), "figures": len(all_items), "unique_experiments": len(unique_names)}), flush=True)


if __name__ == "__main__":
    main()
