import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage import measure
import plotly.graph_objects as go
import gradio as gr

from models import UNet, TransUNet, DiffusionTransUNet, IMG_SIZE

# ── Тохиргоо ─────────────────────────────────────────────────────────────────
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CPU дээр inference-ийг хурдасгах — бүх цөмийг ашиглах
if device.type == "cpu":
    torch.set_num_threads(os.cpu_count() or 4)

MODEL_DIR = "models"
DATA_DIR  = "data"
CSV_PATH  = os.path.join(DATA_DIR, "Dataset_df.csv")

LIVER_THR = 127
TUMOR_THR = 127
M_BG, M_LIVER, M_TUMOR = 0, 1, 2

# ── CSV ачаалах ──────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
print(f"Датасет ачаалагдлаа — {len(df)} мөр, "
      f"{df['Study_number'].nunique()} study")

# ── Гурван загварыг .pth-аас ачаалах ─────────────────────────────────────────
CHECKPOINTS = {
    "UNet":               (os.path.join(MODEL_DIR, "unet.pth"),       UNet()),
    "TransUNet":          (os.path.join(MODEL_DIR, "trans_unet.pth"),  TransUNet()),
    "DiffusionTransUNet": (os.path.join(MODEL_DIR, "diff_unet.pth"),   DiffusionTransUNet()),
}

loaded_models = {}
for model_name, (pth_path, arch) in CHECKPOINTS.items():
    if not os.path.exists(pth_path):
        print(f"[Анхаар] {pth_path} олдсонгүй — {model_name} алгасав.")
        continue
    ckpt  = torch.load(pth_path, map_location=device)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    arch.load_state_dict(state)
    arch.to(device).eval()
    loaded_models[model_name] = arch
    print(f"  {model_name:<22} ачаалагдлаа.")

if not loaded_models:
    raise RuntimeError("Ямар ч загвар ачаалагдсангүй. models/ хавтсыг шалгана уу.")

# ── Z_spacing-ийг study бүрээр унших ─────────────────────────────────────────
if "Z_spacing" in df.columns:
    _z_map = df.groupby("Study_number")["Z_spacing"].first().to_dict()
else:
    _z_map = {}


def _z_scale(study_number):
    """Тухайн study-ийн Z тэнхлэгийн харьцангуй сунгалт."""
    return float(_z_map.get(int(study_number), 1.0))


# ── CSV доторх замыг компьютер дээрх бодит зам болгон хувиргана ───────────────
def _resolve(rel_path):
    rel_path = str(rel_path).replace("\\", "/").lstrip("/")

    candidates = [
        os.path.join(DATA_DIR, rel_path),                      
        os.path.join(DATA_DIR, "Thesis_data", rel_path),       
    ]
    if rel_path.startswith("Thesis_data/"):
        stripped = rel_path[len("Thesis_data/"):]
        candidates.append(os.path.join(DATA_DIR, stripped))
    parts = rel_path.split("/")
    if len(parts) >= 2:
        candidates.append(os.path.join(DATA_DIR, parts[-2], parts[-1]))

    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0] 


# ── Ground-truth 3D эзлэхүүн босгох ──────────────────────────────────────────
def build_gt_volume(study_number):
    sub = df[df["Study_number"] == study_number].sort_values("Instance_number")
    liver_slices, tumor_slices = [], []
    for _, row in sub.iterrows():
        lm = np.array(Image.open(_resolve(row["Liver_mask_path"])).convert("L")
                      .resize((IMG_SIZE, IMG_SIZE), Image.NEAREST))
        tm = np.array(Image.open(_resolve(row["Tumor_mask_path"])).convert("L")
                      .resize((IMG_SIZE, IMG_SIZE), Image.NEAREST))
        liver_slices.append((lm > LIVER_THR).astype(np.uint8))
        tumor_slices.append((tm > TUMOR_THR).astype(np.uint8))
    liver = np.stack(liver_slices, axis=2)
    tumor = np.stack(tumor_slices, axis=2)
    seg = np.where(liver > 0, M_LIVER, M_BG)
    seg = np.where(tumor > 0, M_TUMOR, seg)
    return seg, len(sub)


# ── Загвараар predict хийж 3D эзлэхүүн босгох ────────────────────────────────
INFER_BATCH = 8     # нэг дор хэдэн зүсэлтийг багцалж боловсруулах

@torch.no_grad()
def build_pred_volume(study_number, model_name):
    model = loaded_models[model_name]
    sub = df[df["Study_number"] == study_number].sort_values("Instance_number")

    # 1. Бүх зүсэлтийн зургийг урьдчилан уншиж array болгох
    arrs = []
    for _, row in sub.iterrows():
        img = Image.open(_resolve(row["Image_path"])).convert("L")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arrs.append(np.array(img, dtype=np.float32) / 255.0)

    # 2. Багц багцаар нь нэг дор inference хийх (CPU дээр ихээхэн хурдан)
    preds = []
    for i in range(0, len(arrs), INFER_BATCH):
        batch = np.stack(arrs[i:i + INFER_BATCH])              # (B, H, W)
        x = torch.from_numpy(batch).unsqueeze(1).to(device)    # (B, 1, H, W)
        p = model(x).argmax(1).cpu().numpy().astype(np.uint8)  # (B, H, W)
        preds.extend(list(p))

    return np.stack(preds, axis=2), len(sub)


# ── Класс эзлэхүүнийг 3D mesh болгох ─────────────────────────────────────────
def _mesh_traces(seg_vol, z_scale):
    traces = []
    specs = [
        (seg_vol >= M_LIVER, "rgb(240,180,190)", "Элэг",   0.30),
        (seg_vol == M_TUMOR, "rgb(220,30,30)",   "Хавдар", 1.00),
    ]
    for binary, color, name, opacity in specs:
        binary = binary.astype(np.float32)
        if binary.sum() < 10:
            continue
        try:
            verts, faces, _, _ = measure.marching_cubes(binary, level=0.5)
        except (ValueError, RuntimeError):
            continue
        verts[:, 2] *= z_scale
        x, y, z = verts.T
        i, j, k = faces.T
        traces.append(go.Mesh3d(
            x=x, y=y, z=z, i=i, j=j, k=k,
            color=color, opacity=opacity, name=name,
            showscale=False, flatshading=True, hoverinfo="name",
        ))
    return traces


def _figure(seg_vol, title, z_scale):
    if seg_vol is None:
        return go.Figure()
    fig = go.Figure(data=_mesh_traces(seg_vol, z_scale))
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=13)),
        scene=dict(aspectmode="data",
                   xaxis=dict(visible=False),
                   yaxis=dict(visible=False),
                   zaxis=dict(visible=False)),
        margin=dict(l=0, r=0, t=30, b=0),
        showlegend=True, height=420,
    )
    return fig


# ── Хавдрын voxel харьцуулалт ────────────────────────────────────────────────
def _summary(study_number, gt, preds, z_sp):
    gt_t = int((gt == M_TUMOR).sum())
    lines = [f"### Study {study_number} — хавдрын эзлэхүүн",
             f"_Z_spacing = {z_sp:.2f} (харьцангуй)_\n",
             f"- **Ground Truth:** {gt_t:,} voxel"]
    for name, vol in preds.items():
        n = int((vol == M_TUMOR).sum())
        d = n - gt_t
        lines.append(f"- **{name}:** {n:,} voxel  "
                     f"({'+' if d >= 0 else ''}{d:,} GT-ээс)")
    lines += ["", "---",
              "_Voxel тоо нь харьцангуй хэмжүүр. X, Y нь 256×256 resize хийгдсэн._"]
    return "\n".join(lines)


# ── Үндсэн callback ──────────────────────────────────────────────────────────
def render_3d(study_number):
    if study_number is None:
        e = go.Figure()
        return e, e, e, e, "Study сонгоно уу."
    s = int(study_number)
    z_sp  = _z_scale(s)
    gt, n = build_gt_volume(s)
    preds = {name: build_pred_volume(s, name)[0] for name in loaded_models}

    fig_gt = _figure(gt, f"Ground Truth ({n} зүсэлт)", z_sp)
    fig_u  = _figure(preds.get("UNet"),               "UNet", z_sp)
    fig_t  = _figure(preds.get("TransUNet"),          "TransUNet", z_sp)
    fig_d  = _figure(preds.get("DiffusionTransUNet"), "DiffusionTransUNet", z_sp)
    return fig_gt, fig_u, fig_t, fig_d, _summary(s, gt, preds, z_sp)


# ── Gradio интерфэйс ─────────────────────────────────────────────────────────
_studies = sorted(df["Study_number"].unique().tolist())

with gr.Blocks(title="3D элэг-хавдар харьцуулалт") as demo:
    gr.Markdown("# Элэг ба хавдрын 3D сегментчлэлийн харьцуулалт")
    gr.Markdown(
        "Нэг өвчтөний (study) бүх 2D CT зүсэлтийг давхарлаж 3D эзлэхүүн болгон, "
        "Ground Truth болон гурван гүн сургалтын загварын таамаглалыг "
        "зэрэгцүүлэн харуулна."
    )
    with gr.Row():
        study_dd = gr.Dropdown(choices=_studies,
                               value=_studies[0] if _studies else None,
                               label="Study (өвчтөн) сонгох")
        run_btn  = gr.Button("3D гаргах", variant="primary")
    with gr.Row():
        plot_gt = gr.Plot(label="Ground Truth")
        plot_u  = gr.Plot(label="UNet")
    with gr.Row():
        plot_t  = gr.Plot(label="TransUNet")
        plot_d  = gr.Plot(label="DiffusionTransUNet")
    summary_md = gr.Markdown()

    run_btn.click(render_3d, inputs=[study_dd],
                  outputs=[plot_gt, plot_u, plot_t, plot_d, summary_md])


if __name__ == "__main__":
    demo.launch()