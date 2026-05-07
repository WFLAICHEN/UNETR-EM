from __future__ import annotations

import io
import os
import sys
import uuid
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from flask import Flask, jsonify, request, Response, send_file, abort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


# ============================================================
# 1) 本地路径配置：先只改这里
# ============================================================
BASE_DIR = Path(r"C:\Users\CHEN\Desktop\BS")

# ---------- ITK-SNAP ----------
# 只用于“查看预测结果”，不参与模型推理。
ITKSNAP_EXE = Path(r"C:\Program Files\ITK-SNAP 4.2\bin\ITK-SNAP.exe")

# ---------- ACDC ----------
ACDC_RESULTS_FOLDER = Path(r"C:\Users\CHEN\Desktop\BS\output_acdc\output_acdc")
ACDC_PREPROCESSED = Path(r"C:\Users\CHEN\Desktop\BS\DATASET_Acdc\unetr_pp_raw\unetr_pp_raw_data\Task01_ACDC")
ACDC_RAW_DATA_BASE = Path(r"C:\Users\CHEN\Desktop\BS\DATASET_Acdc\unetr_pp_raw")

# ---------- Synapse ----------
# 注意：下面三个 Synapse 路径需要按你电脑中的真实路径修改
SYNAPSE_RESULTS_FOLDER = Path(r"C:\Users\CHEN\Desktop\BS\output_synapse\output_synapse")
SYNAPSE_PREPROCESSED = Path(r"C:\Users\CHEN\Desktop\BS\DATASET_Synapse\unetr_pp_raw\unetr_pp_raw_data\Task02_Synapse")
SYNAPSE_RAW_DATA_BASE = Path(r"C:\Users\CHEN\Desktop\BS\DATASET_Synapse\unetr_pp_raw")


# ============================================================
# 2) 数据集配置：以后加新数据集只需要继续加 DatasetConfig
# ============================================================
@dataclass(frozen=True)
class DatasetConfig:
    key: str
    display_name: str
    task_name: str
    trainer_name: str
    model_name: str
    fold: str
    checkpoint_name: str
    results_folder: Path
    preprocessed: Path
    raw_data_base: Path
    infer_dir: Path
    output_dir: Path
    class_names: dict[int, str]


DATASETS: dict[str, DatasetConfig] = {
    "acdc": DatasetConfig(
        key="acdc",
        display_name="ACDC 心脏分割",
        task_name="Task001_ACDC",
        trainer_name="unetr_pp_trainer_acdc",
        model_name="3d_fullres",
        fold="0",
        checkpoint_name="model_final_checkpoint",
        results_folder=ACDC_RESULTS_FOLDER,
        preprocessed=ACDC_PREPROCESSED,
        raw_data_base=ACDC_RAW_DATA_BASE,
        infer_dir=BASE_DIR / "unetr_pp" / "inference" / "inferTs_acdc",
        output_dir=BASE_DIR / "output_pred" / "acdc",
        class_names={
            0: "background",
            1: "right ventricle",
            2: "myocardium",
            3: "left ventricle",
        },
    ),
    "synapse": DatasetConfig(
        key="synapse",
        display_name="Synapse 腹部多器官分割",
        task_name="Task002_Synapse",
        trainer_name="unetr_pp_trainer_synapse",
        model_name="3d_fullres",
        fold="0",
        checkpoint_name="model_final_checkpoint",
        results_folder=SYNAPSE_RESULTS_FOLDER,
        preprocessed=SYNAPSE_PREPROCESSED,
        raw_data_base=SYNAPSE_RAW_DATA_BASE,
        infer_dir=BASE_DIR / "unetr_pp" / "inference" / "inferTs_synapse",
        output_dir=BASE_DIR / "output_pred" / "synapse",
        class_names={
            0: "background",
            1: "spleen",
            2: "right kidney",
            3: "left kidney",
            4: "gallbladder",
            5: "liver",
            6: "stomach",
            7: "aorta",
            8: "pancreas",
        },
    ),
}

STATIC_RESULTS_DIR = Path(__file__).resolve().parent / "static" / "results"
STATIC_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")


# ============================================================
# 3) 基础工具函数
# ============================================================
def get_config(dataset_key: str) -> DatasetConfig:
    dataset_key = (dataset_key or "acdc").strip().lower()
    if dataset_key not in DATASETS:
        raise ValueError(f"不支持的数据集: {dataset_key}")
    return DATASETS[dataset_key]


def ensure_dirs(cfg: DatasetConfig | None = None) -> None:
    STATIC_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if cfg is not None:
        cfg.infer_dir.mkdir(parents=True, exist_ok=True)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)


def clean_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink(missing_ok=True)
        elif item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


def build_env(cfg: DatasetConfig) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BASE_DIR)
    env["RESULTS_FOLDER"] = str(cfg.results_folder)
    env["unetr_pp_preprocessed"] = str(cfg.preprocessed)
    env["unetr_pp_raw_data_base"] = str(cfg.raw_data_base)
    return env


def expected_output_file(cfg: DatasetConfig) -> Path:
    return cfg.output_dir / "case001.nii.gz"


def save_uploaded_case(uploaded_file, cfg: DatasetConfig) -> Path:
    clean_folder(cfg.infer_dir)
    case_path = cfg.infer_dir / "case001_0000.nii.gz"
    uploaded_file.save(str(case_path))
    return case_path


def checkpoint_hint(cfg: DatasetConfig) -> Path:
    # 这里不强制依赖该路径，只用于日志提示。
    return (
        cfg.results_folder
        / "unetr_pp"
        / cfg.model_name
        / cfg.task_name
        / f"{cfg.trainer_name}__unetr_pp_Plansv2.1"
        / f"fold_{cfg.fold}"
        / f"{cfg.checkpoint_name}.model"
    )


def run_inference(cfg: DatasetConfig) -> tuple[bool, str]:
    cmd = [
        sys.executable,
        str(BASE_DIR / "unetr_pp" / "inference" / "predict_simple.py"),
        "-i", str(cfg.infer_dir),
        "-o", str(cfg.output_dir),
        "-t", cfg.task_name,
        "-tr", cfg.trainer_name,
        "-m", cfg.model_name,
        "-f", cfg.fold,
        "-chk", cfg.checkpoint_name,
        "--disable_tta",
    ]

    prelog = [
        f"[Dataset] {cfg.display_name}",
        f"[Command] {' '.join(cmd)}",
        f"[BASE_DIR] {BASE_DIR}",
        f"[RESULTS_FOLDER] {cfg.results_folder}",
        f"[unetr_pp_preprocessed] {cfg.preprocessed}",
        f"[unetr_pp_raw_data_base] {cfg.raw_data_base}",
        f"[Expected checkpoint] {checkpoint_hint(cfg)}",
        "",
    ]

    if not (BASE_DIR / "unetr_pp" / "inference" / "predict_simple.py").exists():
        prelog.append("[路径检查] predict_simple.py 不存在，请检查 BASE_DIR 是否正确。")
    if not cfg.results_folder.exists():
        prelog.append("[路径检查] RESULTS_FOLDER 不存在，请检查模型结果路径。")
    if not cfg.preprocessed.exists():
        prelog.append("[路径检查] unetr_pp_preprocessed 不存在，请检查预处理数据路径。")
    if not cfg.raw_data_base.exists():
        prelog.append("[路径检查] unetr_pp_raw_data_base 不存在，请检查原始数据根目录。")

    proc = subprocess.run(
        cmd,
        cwd=str(BASE_DIR),
        env=build_env(cfg),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    ok = proc.returncode == 0
    return ok, "\n".join(prelog) + "\n" + proc.stdout


def normalize_slice(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if vmax - vmin < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - vmin) / (vmax - vmin)


def best_slice(mask_3d: np.ndarray, plane: str) -> int:
    if mask_3d.ndim != 3:
        return 0

    if plane == "axial":
        length = mask_3d.shape[2]
        scores = [np.sum(mask_3d[:, :, i] > 0) for i in range(length)]
    elif plane == "coronal":
        length = mask_3d.shape[1]
        scores = [np.sum(mask_3d[:, i, :] > 0) for i in range(length)]
    elif plane == "sagittal":
        length = mask_3d.shape[0]
        scores = [np.sum(mask_3d[i, :, :] > 0) for i in range(length)]
    else:
        return 0

    if max(scores) <= 0:
        return length // 2
    return int(np.argmax(scores))


def volume_dims(shape: tuple[int, int, int]) -> dict:
    return {
        "sagittal": int(shape[0]),
        "coronal": int(shape[1]),
        "axial": int(shape[2]),
    }


def copy_run_files(input_nii: Path, pred_nii: Path, cfg: DatasetConfig) -> dict:
    run_id = uuid.uuid4().hex[:8]
    run_dir = STATIC_RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    input_copy = run_dir / "input.nii.gz"
    pred_copy = run_dir / "prediction.nii.gz"

    shutil.copy2(input_nii, input_copy)
    shutil.copy2(pred_nii, pred_copy)

    input_data = nib.load(str(input_copy)).get_fdata()
    pred_data = nib.load(str(pred_copy)).get_fdata()

    if input_data.ndim != 3 or pred_data.ndim != 3:
        raise ValueError(f"仅支持 3D NIfTI 展示，当前维度: input={input_data.ndim}, pred={pred_data.ndim}")

    present_labels = sorted(int(v) for v in np.unique(pred_data) if int(v) > 0)
    label_text = [
        {"id": label, "name": cfg.class_names.get(label, f"class {label}")}
        for label in present_labels
    ]

    dims = volume_dims(input_data.shape)
    initial = {
        "axial": best_slice(pred_data, "axial"),
        "coronal": best_slice(pred_data, "coronal"),
        "sagittal": best_slice(pred_data, "sagittal"),
    }

    # 保存一张传统三联预览图，兼容之前的展示方式
    save_static_preview(run_dir, input_data, pred_data, initial["axial"])

    return {
        "run_id": run_id,
        "dims": dims,
        "initial_slices": initial,
        "labels": label_text,
        "download_url": f"/download/{run_id}",
        "raw_png": f"/static/results/{run_id}/raw.png",
        "mask_png": f"/static/results/{run_id}/mask.png",
        "overlay_png": f"/static/results/{run_id}/overlay.png",
    }


def segmentation_cmap() -> ListedColormap:
    # 0 透明不用显示；后面颜色用于不同器官/类别区分
    colors = [
        (0, 0, 0, 0),
        (0.90, 0.10, 0.10, 1),
        (0.10, 0.70, 0.20, 1),
        (0.10, 0.30, 0.90, 1),
        (0.95, 0.65, 0.10, 1),
        (0.70, 0.20, 0.85, 1),
        (0.10, 0.75, 0.75, 1),
        (0.95, 0.20, 0.60, 1),
        (0.50, 0.80, 0.10, 1),
        (0.95, 0.95, 0.20, 1),
    ]
    return ListedColormap(colors)


def get_plane_slice(data: np.ndarray, plane: str, idx: int) -> np.ndarray:
    if data.ndim != 3:
        raise ValueError("仅支持 3D 数据")

    if plane == "axial":
        idx = int(np.clip(idx, 0, data.shape[2] - 1))
        slc = data[:, :, idx]
    elif plane == "coronal":
        idx = int(np.clip(idx, 0, data.shape[1] - 1))
        slc = data[:, idx, :]
    elif plane == "sagittal":
        idx = int(np.clip(idx, 0, data.shape[0] - 1))
        slc = data[idx, :, :]
    else:
        raise ValueError(f"未知切面: {plane}")

    return np.rot90(slc)


def render_slice_png(input_data: np.ndarray, pred_data: np.ndarray, plane: str, idx: int, mode: str, opacity: float) -> bytes:
    img_slice = normalize_slice(get_plane_slice(input_data, plane, idx))
    mask_slice = get_plane_slice(pred_data, plane, idx)

    fig = plt.figure(figsize=(5.2, 5.2), dpi=130)
    ax = plt.gca()

    if mode == "raw":
        ax.imshow(img_slice, cmap="gray")
    elif mode == "mask":
        masked = np.ma.masked_where(mask_slice <= 0, mask_slice)
        ax.imshow(masked, cmap=segmentation_cmap(), interpolation="nearest", vmin=0, vmax=9)
    else:
        ax.imshow(img_slice, cmap="gray")
        masked = np.ma.masked_where(mask_slice <= 0, mask_slice)
        ax.imshow(masked, cmap=segmentation_cmap(), interpolation="nearest", alpha=float(opacity), vmin=0, vmax=9)

    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def save_static_preview(run_dir: Path, input_data: np.ndarray, pred_data: np.ndarray, axial_idx: int) -> None:
    img_slice = normalize_slice(get_plane_slice(input_data, "axial", axial_idx))
    mask_slice = get_plane_slice(pred_data, "axial", axial_idx)
    masked = np.ma.masked_where(mask_slice <= 0, mask_slice)

    raw_png = run_dir / "raw.png"
    mask_png = run_dir / "mask.png"
    overlay_png = run_dir / "overlay.png"

    fig = plt.figure(figsize=(6, 6), dpi=120)
    plt.imshow(img_slice, cmap="gray")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(raw_png, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 6), dpi=120)
    plt.imshow(masked, cmap=segmentation_cmap(), interpolation="nearest", vmin=0, vmax=9)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(mask_png, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 6), dpi=120)
    plt.imshow(img_slice, cmap="gray")
    plt.imshow(masked, cmap=segmentation_cmap(), interpolation="nearest", alpha=0.45, vmin=0, vmax=9)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(overlay_png, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# ============================================================
# 4) Flask 接口
# ============================================================
@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "base_dir": str(BASE_DIR),
        "available_datasets": {
            key: {
                "display_name": cfg.display_name,
                "task_name": cfg.task_name,
                "trainer_name": cfg.trainer_name,
                "results_folder": str(cfg.results_folder),
                "preprocessed": str(cfg.preprocessed),
                "raw_data_base": str(cfg.raw_data_base),
            }
            for key, cfg in DATASETS.items()
        }
    })


@app.get("/download/<run_id>")
def download_prediction(run_id: str):
    pred_file = STATIC_RESULTS_DIR / run_id / "prediction.nii.gz"
    if not pred_file.exists():
        abort(404)
    return send_file(
        pred_file,
        as_attachment=True,
        download_name=f"prediction_{run_id}.nii.gz",
        mimetype="application/gzip",
    )


@app.get("/viewer_slice/<run_id>")
def viewer_slice(run_id: str):
    run_dir = STATIC_RESULTS_DIR / run_id
    input_file = run_dir / "input.nii.gz"
    pred_file = run_dir / "prediction.nii.gz"

    if not input_file.exists() or not pred_file.exists():
        abort(404)

    plane = request.args.get("plane", "axial").lower()
    mode = request.args.get("mode", "overlay").lower()
    idx = int(request.args.get("idx", "0"))
    opacity = float(request.args.get("opacity", "0.45"))

    input_data = nib.load(str(input_file)).get_fdata()
    pred_data = nib.load(str(pred_file)).get_fdata()

    png_bytes = render_slice_png(input_data, pred_data, plane, idx, mode, opacity)
    return Response(png_bytes, mimetype="image/png")



@app.get("/open_itksnap/<run_id>")
def open_itksnap(run_id: str):
    """
    用本机 ITK-SNAP 打开当前分割结果。
    该接口只负责查看，不影响 /predict 推理流程。
    """
    run_dir = STATIC_RESULTS_DIR / run_id
    input_file = run_dir / "input.nii.gz"
    pred_file = run_dir / "prediction.nii.gz"

    if not ITKSNAP_EXE.exists():
        return jsonify({
            "error": "未找到 ITK-SNAP 程序，请检查 ITKSNAP_EXE 路径。",
            "itksnap_path": str(ITKSNAP_EXE),
        }), 500

    if not input_file.exists() or not pred_file.exists():
        return jsonify({
            "error": "未找到原图或预测结果，请先完成一次分割。",
            "input_file": str(input_file),
            "prediction_file": str(pred_file),
        }), 404

    cmd = [
        str(ITKSNAP_EXE),
        "-g", str(input_file),
        "-s", str(pred_file),
    ]

    try:
        subprocess.Popen(
            cmd,
            cwd=str(ITKSNAP_EXE.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
    except Exception as e:
        return jsonify({
            "error": "调用 ITK-SNAP 失败。",
            "detail": str(e),
            "command": " ".join(cmd),
        }), 500

    return jsonify({
        "message": "已调用 ITK-SNAP 打开当前预测结果。可以回到系统页面继续操作。",
        "command": " ".join(cmd),
    })


@app.post("/predict")
def predict():
    dataset_key = request.form.get("dataset", "acdc")

    try:
        cfg = get_config(dataset_key)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    ensure_dirs(cfg)

    if "file" not in request.files:
        return jsonify({"error": "没有收到上传文件"}), 400

    uploaded = request.files["file"]
    if uploaded.filename is None or uploaded.filename.strip() == "":
        return jsonify({"error": "文件名为空"}), 400

    clean_folder(cfg.output_dir)
    saved_input = save_uploaded_case(uploaded, cfg)

    ok, log_text = run_inference(cfg)
    pred_file = expected_output_file(cfg)

    if (not ok) or (not pred_file.exists()):
        return jsonify({
            "error": "推理失败或未生成预测文件",
            "dataset": cfg.display_name,
            "log": log_text,
            "expected_prediction": str(pred_file),
        }), 500

    try:
        run_info = copy_run_files(saved_input, pred_file, cfg)
    except Exception as e:
        return jsonify({
            "message": "推理成功，但生成可视化文件失败",
            "error": str(e),
            "dataset": cfg.display_name,
            "log": log_text,
            "prediction_nii": str(pred_file),
        }), 200

    return jsonify({
        "message": "推理成功",
        "dataset": cfg.display_name,
        "log": log_text,
        "itksnap_url": f"/open_itksnap/{run_info['run_id']}",
        **run_info,
    })


@app.get("/")
def index():
    html = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>医学图像分割系统</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: Arial, "Microsoft YaHei", sans-serif;
      margin: 24px;
      background: #fafafa;
      color: #222;
    }
    .box { max-width: 1180px; margin: 0 auto; }
    .card {
      background: #fff;
      border: 1px solid #ddd;
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 18px;
      box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    }
    .row {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    select, input[type="file"] {
      padding: 8px;
      border: 1px solid #bbb;
      border-radius: 6px;
      background: #fff;
    }
    .btn {
      padding: 9px 16px;
      cursor: pointer;
      border: 1px solid #333;
      border-radius: 6px;
      background: #111;
      color: #fff;
    }
    .btn:disabled {
      background: #aaa;
      border-color: #aaa;
      cursor: not-allowed;
    }
    .btn-light {
      padding: 9px 16px;
      border: 1px solid #aaa;
      border-radius: 6px;
      background: #fff;
      color: #222;
      text-decoration: none;
      display: inline-block;
    }
    .grid3 {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }
    .viewer-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 14px;
      margin-top: 12px;
    }
    .viewer-panel {
      border: 1px solid #ddd;
      border-radius: 10px;
      padding: 10px;
      background: #fcfcfc;
    }
    .viewer-panel img, .grid3 img {
      width: 100%;
      max-height: 360px;
      object-fit: contain;
      border: 1px solid #ccc;
      border-radius: 8px;
      background: #000;
      display: block;
      user-select: none;
    }
    .viewer-panel h4 {
      margin: 4px 0 8px 0;
    }
    .slider {
      width: 100%;
      margin-top: 8px;
    }
    pre {
      background: #111;
      color: #eee;
      padding: 12px;
      border-radius: 8px;
      white-space: pre-wrap;
      word-break: break-word;
      height: 260px;
      overflow-y: auto;
      overflow-x: hidden;
      box-sizing: border-box;
      font-size: 12px;
    }
    .muted { color: #666; }
    .hidden { display: none; }
    .tag {
      display: inline-block;
      padding: 3px 8px;
      margin: 3px;
      background: #f1f1f1;
      border-radius: 999px;
      font-size: 13px;
    }
    .control-line {
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      align-items: center;
      margin: 10px 0;
    }
    @media (max-width: 900px) {
      .grid3, .viewer-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="box">
    <h1>医学图像分割系统</h1>

    <div class="card">
      <p>上传一个 <strong>.nii.gz</strong> 文件，系统会调用 UNETR-EM推理流程。</p>
      <div class="row">
        <label>
          数据集 / 模型：
          <select id="datasetSelect">
            <option value="acdc">ACDC 心脏分割</option>
            <option value="synapse">Synapse 腹部多器官分割</option>
          </select>
        </label>
        <input type="file" id="fileInput" accept=".nii,.gz,.nii.gz" />
        <button id="predictBtn" class="btn" type="button">开始分割</button>
      </div>
      <p class="muted">提示：ACDC 是心脏 MRI；Synapse 是腹部 CT。请上传与所选模型对应的数据。</p>
    </div>

    <div class="card">
      <h3>运行日志</h3>
      <pre id="logBox">等待运行...</pre>
    </div>

    <div class="card hidden" id="previewCard">
      <h3>二维结果预览</h3>
      <p id="meta"></p>
      <div id="labelsBox"></div>
      <div class="grid3">
        <div><h4>原图</h4><img id="rawImg" /></div>
        <div><h4>预测掩膜</h4><img id="maskImg" /></div>
        <div><h4>叠加图</h4><img id="overlayImg" /></div>
      </div>
      <p>
        <a id="downloadLink" class="btn-light" target="_blank">下载预测结果 NIfTI</a>
        <a id="itksnapLink" class="btn-light" target="_blank">用 ITK-SNAP 查看</a>
      </p>
    </div>

    <div class="card hidden" id="viewerCard">
      <h3>三平面医学影像查看器</h3>
      <p class="muted">鼠标滚轮可切换当前切面；也可以拖动滑块查看 Axial / Coronal / Sagittal 方向的分割结果。</p>

      <div class="control-line">
        <label>
          显示模式：
          <select id="viewMode">
            <option value="overlay">原图 + 掩膜</option>
            <option value="raw">仅原图</option>
            <option value="mask">仅掩膜</option>
          </select>
        </label>
        <label>
          掩膜透明度：
          <input id="opacityRange" type="range" min="0" max="1" step="0.05" value="0.45" />
          <span id="opacityText">0.45</span>
        </label>
      </div>

      <div class="viewer-grid">
        <div class="viewer-panel">
          <h4>Axial 横断面：<span id="axialText">-</span></h4>
          <img id="axialImg" data-plane="axial" />
          <input class="slider" id="axialSlider" type="range" min="0" max="0" value="0" />
        </div>

        <div class="viewer-panel">
          <h4>Coronal 冠状面：<span id="coronalText">-</span></h4>
          <img id="coronalImg" data-plane="coronal" />
          <input class="slider" id="coronalSlider" type="range" min="0" max="0" value="0" />
        </div>

        <div class="viewer-panel">
          <h4>Sagittal 矢状面：<span id="sagittalText">-</span></h4>
          <img id="sagittalImg" data-plane="sagittal" />
          <input class="slider" id="sagittalSlider" type="range" min="0" max="0" value="0" />
        </div>
      </div>
    </div>
  </div>

  <script>
    let currentRunId = null;
    let currentDims = null;

    const $ = (id) => document.getElementById(id);

    function setLog(text) {
      const logBox = $("logBox");
      logBox.textContent = text;
      logBox.scrollTop = logBox.scrollHeight;
    }

    function appendLog(text) {
      const logBox = $("logBox");
      logBox.textContent += "\\n" + text;
      logBox.scrollTop = logBox.scrollHeight;
    }

    function setViewerPlane(plane, idx, maxLen) {
      const slider = $(plane + "Slider");
      const text = $(plane + "Text");
      slider.min = 0;
      slider.max = Math.max(0, maxLen - 1);
      slider.value = idx;
      text.textContent = `${idx} / ${Math.max(0, maxLen - 1)}`;
    }

    function updateSlice(plane) {
      if (!currentRunId || !currentDims) return;

      const slider = $(plane + "Slider");
      const img = $(plane + "Img");
      const text = $(plane + "Text");
      const mode = $("viewMode").value;
      const opacity = $("opacityRange").value;

      let idx = parseInt(slider.value || "0", 10);
      const maxIdx = Math.max(0, currentDims[plane] - 1);
      idx = Math.max(0, Math.min(maxIdx, idx));
      slider.value = idx;
      text.textContent = `${idx} / ${maxIdx}`;

      img.src = `/viewer_slice/${currentRunId}?plane=${plane}&idx=${idx}&mode=${mode}&opacity=${opacity}&t=${Date.now()}`;
    }

    function updateAllSlices() {
      ["axial", "coronal", "sagittal"].forEach(updateSlice);
    }

    async function runPredict() {
      const fileInput = $("fileInput");
      const predictBtn = $("predictBtn");
      const dataset = $("datasetSelect").value;

      if (!fileInput.files.length) {
        setLog("[提示] 请先选择一个 .nii.gz 文件。");
        return;
      }

      $("previewCard").classList.add("hidden");
      $("viewerCard").classList.add("hidden");
      predictBtn.disabled = true;
      predictBtn.textContent = "推理中...";

      const formData = new FormData();
      formData.append("dataset", dataset);
      formData.append("file", fileInput.files[0]);

      setLog(`[前端] 已点击开始分割。\\n[前端] 当前数据集：${dataset}\\n[前端] 正在上传文件并调用 /predict，请稍候...`);

      try {
        const resp = await fetch("/predict", { method: "POST", body: formData });
        const rawText = await resp.text();

        let data;
        try {
          data = JSON.parse(rawText);
        } catch (e) {
          setLog(`[前端] 后端没有返回 JSON。HTTP ${resp.status}\\n\\n${rawText}`);
          return;
        }

        setLog(data.log || "(无日志输出)");

        if (!resp.ok) {
          appendLog("\\n[错误] " + (data.error || "推理失败"));
          return;
        }

        currentRunId = data.run_id;
        currentDims = data.dims;

        $("previewCard").classList.remove("hidden");
        $("viewerCard").classList.remove("hidden");

        $("meta").textContent = `推理成功：${data.dataset}。`;

        $("rawImg").src = data.raw_png + "?t=" + Date.now();
        $("maskImg").src = data.mask_png + "?t=" + Date.now();
        $("overlayImg").src = data.overlay_png + "?t=" + Date.now();

        $("downloadLink").href = data.download_url;
        $("downloadLink").textContent = "下载预测结果 NIfTI";

        $("itksnapLink").href = data.itksnap_url;
        $("itksnapLink").textContent = "用 ITK-SNAP 查看";

        const labelsBox = $("labelsBox");
        if (data.labels && data.labels.length) {
          labelsBox.innerHTML = "预测到的类别：" + data.labels.map(x => `<span class="tag">${x.id}: ${x.name}</span>`).join("");
        } else {
          labelsBox.innerHTML = "<span class='muted'>未检测到非背景类别。</span>";
        }

        setViewerPlane("axial", data.initial_slices.axial, data.dims.axial);
        setViewerPlane("coronal", data.initial_slices.coronal, data.dims.coronal);
        setViewerPlane("sagittal", data.initial_slices.sagittal, data.dims.sagittal);

        updateAllSlices();

      } catch (e) {
        setLog("[前端错误] " + String(e));
      } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "开始分割";
      }
    }

    document.addEventListener("DOMContentLoaded", function () {
      $("predictBtn").addEventListener("click", runPredict);

      ["axial", "coronal", "sagittal"].forEach(function (plane) {
        $(plane + "Slider").addEventListener("input", function () {
          updateSlice(plane);
        });

        $(plane + "Img").addEventListener("wheel", function (event) {
          event.preventDefault();
          const slider = $(plane + "Slider");
          const delta = event.deltaY > 0 ? 1 : -1;
          slider.value = parseInt(slider.value || "0", 10) + delta;
          updateSlice(plane);
        }, { passive: false });
      });

      $("viewMode").addEventListener("change", updateAllSlices);
      $("opacityRange").addEventListener("input", function () {
        $("opacityText").textContent = $("opacityRange").value;
        updateAllSlices();
      });
    });
  </script>
</body>
</html>
"""
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    for cfg in DATASETS.values():
        ensure_dirs(cfg)
    app.run(host="127.0.0.1", port=5000, debug=True)
