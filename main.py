# Cell duy nhất chạy trên Kaggle: clone, patch, tải weights, detect, save coords + crops + UI với checkbox ngang
import os, sys, shutil, subprocess, json, time
from collections import OrderedDict
import torch, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

# --- 0) Cài gradio nếu chưa có ---
try:
    import gradio as gr
except Exception:
    print("Cài gradio...")
    !pip
    install - q
    gradio
    import gradio as gr

# --- 1) Clone repo nếu chưa có ---
REPO_DIR = "/kaggle/working/CRAFT-pytorch"
if not os.path.exists(REPO_DIR):
    print("Cloning repo CRAFT-pytorch...")
    !git
    clone
    https: // github.com / clovaai / CRAFT - pytorch.git $REPO_DIR
else:
    print("Repo đã tồn tại:", REPO_DIR)
os.chdir(REPO_DIR)

# --- 2) Patch nhẹ (vgg16_bn.py) ---
bn_path = os.path.join(REPO_DIR, "basenet", "vgg16_bn.py")
if os.path.exists(bn_path):
    with open(bn_path, "r", encoding="utf-8") as f:
        txt = f.read()
    if ("from torchvision.models.vgg import model_urls" in txt or ("model_urls" in txt and "VGG16_Weights" not in txt)):
        patched = txt.replace(
            "from torchvision.models.vgg import model_urls",
            "from torchvision.models import VGG16_Weights\nmodel_urls = {'vgg16_bn': VGG16_Weights.IMAGENET1K_FEATURES.url}"
        )
        with open(bn_path, "w", encoding="utf-8") as f:
            f.write(patched)
        print("-> Đã patch model_urls thành VGG16_Weights.")
    else:
        print("-> Không cần patch hoặc đã patch.")

# --- 3) Tải pretrained weights ---
WEIGHT = os.path.join(REPO_DIR, "craft_mlt_25k.pth")
if not os.path.exists(WEIGHT) or os.path.getsize(WEIGHT) < 10_000:
    print("Tải trọng số CRAFT (khoảng 80MB)...")
    !wget - q - O
    craft_mlt_25k.pth
    https: // github.com / faustomorales / keras - ocr / releases / download / v0
    .8
    .4 / craft_mlt_25k.pth
else:
    print("Weights đã tồn tại.")

# --- 4) Import modules ---
sys.modules.pop("craft", None)
sys.modules.pop("basenet.vgg16_bn", None)
import craft, craft_utils, imgproc
from craft import CRAFT


# --- 5) Helper multi-gpu ---
def copyStateDict(state_dict):
    if list(state_dict.keys())[0].startswith("module."):
        new_state = OrderedDict()
        for k, v in state_dict.items():
            new_state[k[7:]] = v
        return new_state
    else:
        return state_dict


# --- 6) Load model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
net = CRAFT()
state = torch.load("craft_mlt_25k.pth", map_location=device)
state = copyStateDict(state)
net.load_state_dict(state)
net.to(device)
net.eval()
print("Model loaded.")

# --- 7) Load input image ---
INPUT_IMG = "/kaggle/working/form2.jpg"
if not os.path.exists(INPUT_IMG):
    possible = "/kaggle/input"
    found = None
    for root, _, files in os.walk(possible):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                found = os.path.join(root, fn)
                break
        if found: break
    if found:
        INPUT_IMG = found
    else:
        raise SystemExit("Không tìm thấy ảnh demo.")

image = imgproc.loadImage(INPUT_IMG)
orig_image = image.copy()
img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(image, 1280, interpolation=cv2.INTER_LINEAR,
                                                                      mag_ratio=1.5)
ratio_h = ratio_w = 1 / target_ratio
x = imgproc.normalizeMeanVariance(img_resized)
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)

# --- 8) Forward + post-process ---
with torch.no_grad():
    y, _ = net(x)
score_text = y[0, :, :, 0].cpu().numpy()
score_link = y[0, :, :, 1].cpu().numpy()
boxes, polys = craft_utils.getDetBoxes(score_text, score_link, text_threshold=0.7, link_threshold=0.4, low_text=0.4)
boxes = craft_utils.adjustResultCoordinates(boxes, ratio_w, ratio_h)
print("Detected boxes:", len(boxes))

# --- 9) Lưu coords + crops ---
out_dir = "/kaggle/working/crops"
os.makedirs(out_dir, exist_ok=True)
coords = []
vis = orig_image.copy()
for i, box in enumerate(boxes):
    pts = np.array(box).astype(np.int32).reshape((-1, 2))
    x_min, y_min = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
    x_max, y_max = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
    w, h = x_max - x_min, y_max - y_min
    coords.append((i, x_min, y_min, w, h))
    m = 5
    x0, y0 = max(0, x_min - m), max(0, y_min - m)
    x1, y1 = min(orig_image.shape[1], x_max + m), min(orig_image.shape[0], y_max + m)
    roi = orig_image[y0:y1, x0:x1]
    cv2.imwrite(os.path.join(out_dir, f"crop_{i}.png"), roi)
    cv2.polylines(vis, [pts.reshape((-1, 1, 2))], True, (0, 255, 0), 2)

coords_df = pd.DataFrame(coords, columns=["id", "x", "y", "w", "h"])
coords_df.to_csv("/kaggle/working/coords.csv", index=False)
det_path = "/kaggle/working/detected.jpg"
cv2.imwrite(det_path, vis)

# --- 10) Gradio UI checkbox ngang ---
vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
pil_vis = Image.fromarray(vis_rgb)
ids = [str(int(r[0])) for r in coords]
id2box = {str(r[0]): (int(r[1]), int(r[2]), int(r[3]), int(r[4])) for r in coords}
selected_ids = []


def render_selected(selected_ids_in):
    global selected_ids
    selected_ids = selected_ids_in or []
    im = pil_vis.copy()
    draw = ImageDraw.Draw(im)
    try:
        fnt = ImageFont.truetype("DejaVuSans.ttf", 14)
    except:
        fnt = None
    rows = []
    for sid in selected_ids:
        bx, by, w, h = id2box[sid]
        draw.rectangle([bx, by, bx + w, by + h], outline="red", width=3)
        if fnt:
            draw.text((bx, max(by - 18, 0)), sid, font=fnt, fill="red")
        rows.append((int(sid), bx, by, w, h))
    df = pd.DataFrame(rows, columns=["id", "x", "y", "w", "h"])
    status = f"Selected {len(selected_ids)} boxes."
    return im, df, status


def save_selected():
    out_coords = "/kaggle/working/coords_handwriting.csv"
    out_crop_dir = "/kaggle/working/crops_handwriting"
    os.makedirs(out_crop_dir, exist_ok=True)
    df_rows = []
    for sid in selected_ids:
        bx, by, w, h = id2box[sid]
        df_rows.append((int(sid), bx, by, w, h))
        fn = f"crop_{sid}.png"
        src = os.path.join("/kaggle/working/crops", fn)
        dst = os.path.join(out_crop_dir, fn)
        shutil.copy(src, dst)
    df = pd.DataFrame(df_rows, columns=["id", "x", "y", "w", "h"])
    df.to_csv(out_coords, index=False)
    status = f"Saved {len(df)} coords to {out_coords} and crops to {out_crop_dir}"
    return df, status


def reload_ui():
    global selected_ids
    selected_ids = []
    return pil_vis, pd.DataFrame(columns=["id", "x", "y", "w", "h"]), "UI reset."


# --- Blocks UI ---
with gr.Blocks() as demo:
    gr.Markdown(
        "## Select handwriting boxes and save coords/crops\n- Tick boxes that are handwriting. - Preview to see result. - Save to disk. - Reload to reset selection.")

    # Checkbox ngang
    with gr.Row():
        checkbox_group = gr.CheckboxGroup(choices=ids, label="Select handwriting boxes",
                                          info="Tick IDs corresponding to detected boxes")

    with gr.Row():
        preview_btn = gr.Button("Preview")
        save_btn = gr.Button("Save")
        reload_btn = gr.Button("Reload")

    with gr.Row():
        img_out = gr.Image(type="pil", label="Preview image with selected boxes")
        df_out = gr.Dataframe(label="Selected coords (id,x,y,w,h)")
        status_out = gr.Textbox(label="Status")

    preview_btn.click(fn=render_selected, inputs=checkbox_group, outputs=[img_out, df_out, status_out])
    save_btn.click(fn=save_selected, inputs=[], outputs=[df_out, status_out])
    reload_btn.click(fn=reload_ui, inputs=[], outputs=[img_out, df_out, status_out])

print("Launching Gradio UI...")
demo.launch(share=True)
