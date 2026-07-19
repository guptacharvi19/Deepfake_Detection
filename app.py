#importing libraries
from huggingface_hub import hf_hub_download #to download the trained models from other repo
import os
import cv2
import torch
import timm
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use('Agg')   #non-interactive backend — works without a display server
import matplotlib.pyplot as plt
import io
from PIL import Image  #image handling
import torch.nn as nn
from torchvision import transforms, models
import warnings
warnings.filterwarnings('ignore')

#HuggingFace Spaces run on CPU by default unless a GPU Space is enabled
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

#Downloading our trained models from HuggingFace Hub
#It only downloads the first time and reuses the cached files after that
model1_path = hf_hub_download(repo_id="Charvig1905/Deepfake_models", filename="efficientnet_b0_deepfake.pth")
model2_path = hf_hub_download(repo_id="Charvig1905/Deepfake_models", filename="resnet50_deepfake.pth")
model3_path = hf_hub_download(repo_id="Charvig1905/Deepfake_models", filename="vit_base_deepfake.pth")
model4_path = hf_hub_download(repo_id="Charvig1905/Deepfake_models", filename="xceptionnet_deepfake.pth")

#Mapping filenames
MODEL_PATHS = {
    "efficientnet_b0_deepfake.pth": model1_path,
    "resnet50_deepfake.pth":        model2_path,
    "vit_base_deepfake.pth":        model3_path,
    "xceptionnet_deepfake.pth":     model4_path,
}

#Model architecture
class GenericClassifier(nn.Module):
    def __init__(self, backbone, num_features):
        super().__init__()
        self.backbone   = backbone
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(num_features, 2))

    def forward(self, x):
        return self.classifier(self.backbone(x))

def build_efficientnet():
    bb = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
    return GenericClassifier(bb, bb.num_features).to(DEVICE)

def build_vit():
    bb = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
    return GenericClassifier(bb, bb.num_features).to(DEVICE)

def build_xception():
    bb = timm.create_model('xception', pretrained=False, num_classes=0)
    return GenericClassifier(bb, bb.num_features).to(DEVICE)

def build_resnet():
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 2))
    return m.to(DEVICE)

#model registry to keep all the models organised in one place
MODEL_REGISTRY = {
    'EfficientNet-B0': {
        'builder':       build_efficientnet,
        'ckpt':          'efficientnet_b0_deepfake.pth',
        'img_size':      224,
        'gradcam_layer': 'backbone.conv_head',
    },
    'ViT-Base': {
        'builder':       build_vit,
        'ckpt':          'vit_base_deepfake.pth',
        'img_size':      224,
        'gradcam_layer': None,   #transformer — using attention rollout instead of GradCAM
    },
    'XceptionNet': {
        'builder':       build_xception,
        'ckpt':          'xceptionnet_deepfake.pth',
        'img_size':      299,
        'gradcam_layer': 'backbone.conv4',
    },
    'ResNet50': {
        'builder':       build_resnet,
        'ckpt':          'resnet50_deepfake.pth',
        'img_size':      224,
        'gradcam_layer': 'layer4',
    },
}

print('Model architectures defined.')

#loading the checkpoints
loaded_models = {}

for name, cfg in MODEL_REGISTRY.items():
    ckpt_path = MODEL_PATHS[cfg['ckpt']]

    if not os.path.exists(ckpt_path):
        print(f'  [SKIP] {name} — checkpoint not found at: {ckpt_path}')
        continue

    model = cfg['builder']()

    #Stripping DataParallel 'module.' prefixes that may have been saved at training
    state       = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    clean_state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(clean_state, strict=False)
    model.eval()
    loaded_models[name] = model
    print(f'  [OK]   {name} loaded.')

print(f'\nReady: {len(loaded_models)} / {len(MODEL_REGISTRY)} models loaded.')

#Image Preprocessing -using the standard values
Mean = [0.485, 0.456, 0.406]
Std  = [0.229, 0.224, 0.225]

def make_transform(img_size: int):
    """Converts input image into model-ready tensor.
    Steps:
    1. Resize
    2. Convert to tensor
    3. Normalize
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=Mean, std=Std),
    ])
    
def preprocess_image(pil_img: Image.Image, img_size: int) -> torch.Tensor:
    """ Takes a PIL Image and runs it through our transformation pipeline. """
    return make_transform(img_size)(pil_img.convert('RGB')).unsqueeze(0).to(DEVICE)

def extract_middle_frame(video_path: str) -> Image.Image:
    """ Extracts the middle frame from a video file.
     Steps performed:
    1. Opens the video using OpenCV.
    2. Retrieves total frame count.
    3. Seeks to the middle frame.
    4. Reads and converts the frame to RGB format.
    5. Returns a fallback black image if extraction fails. """
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
    ret, frame = cap.read()
    cap.release()
    if ret:
         #OpenCV uses BGR, but we need RGB
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return Image.new('RGB', (224, 224), color=(0, 0, 0))

print('Preprocessing helpers ready.')

#GradCAM
class GradCAM:
    def __init__(self, model: nn.Module, target_layer_name: str):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._hooks      = []
        self._attach(target_layer_name)

    def _attach(self, layer_name: str):
        """Walk the dotted module path and register forward + backward hooks."""
        layer = self.model
        for part in layer_name.split('.'):
            layer = getattr(layer, part)

        self._hooks.append(
            layer.register_forward_hook(
                lambda _, __, out: setattr(self, 'activations', out.detach())
            )
        )
        self._hooks.append(
            layer.register_full_backward_hook(
                lambda _, __, grad_out: setattr(self, 'gradients', grad_out[0].detach())
            )
        )

    def generate(self, input_tensor: torch.Tensor, target_class: int = 0) -> np.ndarray:
        """ Forward + backward pass to produce a (H, W) float32 heatmap in [0, 1].
        target_class=0 - highlight regions that push the model toward FAKE. """
        self.model.zero_grad()
        output = self.model(input_tensor)
        score  = output[0, target_class]
        score.backward()

        #Weight each activation channel by its mean gradient (global avg pool)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self.activations).sum(dim=1).squeeze(0)
        cam     = torch.relu(cam).cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

def vit_attention_map(model: nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """ Using Attention rollout for ViT: accumulate per-layer attention across all heads,
    then read off the CLS-token's attention over the 14×14 patch grid.
    """
    attentions = []

    def _hook(_, __, output):
        if isinstance(output, tuple) and len(output) > 1:
            attentions.append(output[1].detach())

    hooks = [block.attn.register_forward_hook(_hook)
             for block in model.backbone.blocks]

    with torch.no_grad():
        model(input_tensor)

    for h in hooks:
        h.remove()

    if not attentions:
        return np.ones((14, 14), dtype=np.float32)

    rollout = torch.eye(attentions[0].shape[-1])
    for attn in attentions:
        mean_attn = attn.mean(dim=1)
        mean_attn = mean_attn + torch.eye(mean_attn.shape[-1])
        mean_attn = mean_attn / mean_attn.sum(dim=-1, keepdim=True)
        rollout   = torch.mm(rollout, mean_attn[0].cpu())

    mask = rollout[0, 1:].reshape(14, 14).numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask

print('GradCAM engine ready.')

#Overlay renderer
def render_gradcam_overlay(pil_img, cam, title='', verdict='', conf=0.0):
    """ Resize CAM - jet colourmap - 50% blend with original.
    Returns an RGB uint8 numpy array for Gradio's Image component. """
    img_np = np.array(pil_img.convert('RGB'))
    h, w   = img_np.shape[:2]
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_uint8   = np.uint8(255 * cam_resized)
    heatmap_rgb = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_rgb, cv2.COLOR_BGR2RGB)
    overlay     = cv2.addWeighted(img_np, 0.5, heatmap_rgb, 0.5, 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.patch.set_facecolor('#0a1628')
    for ax in axes:
        ax.set_facecolor('#0a1628')
        ax.axis('off')

    axes[0].imshow(img_np)
    axes[0].set_title('Input Frame', color='#c8d8f0', fontsize=11, fontweight='bold', pad=8)

    verdict_colour = '#ff4d6d' if verdict == 'FAKE' else '#4dffb4'
    axes[1].imshow(overlay)
    axes[1].set_title(f'GradCAM  |  {verdict}  ({conf:.1%})',
                       color=verdict_colour, fontsize=11, fontweight='bold', pad=8)

    fig.suptitle(title, color='#e8f0ff', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout(pad=1.5)

    #Use BytesIO + PIL
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
    buf.seek(0)
    result = np.array(Image.open(buf).convert('RGB'))
    buf.close()
    plt.close(fig)
    return result

print('Overlay renderer ready.')

#Per-model inference
def run_single_model(model_name: str, pil_img: Image.Image):
    cfg   = MODEL_REGISTRY[model_name]
    model = loaded_models[model_name]

    with torch.no_grad():
        inp    = preprocess_image(pil_img, cfg['img_size'])
        logits = model(inp)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    conf_fake = float(probs[0])   #class 0 = Fake
    conf_real = float(probs[1])   #class 1 = Real
    verdict   = 'FAKE' if conf_fake >= 0.5 else 'REAL'
    conf_show = conf_fake if verdict == 'FAKE' else conf_real

    #GradCAM / attention rollout
    if cfg['gradcam_layer'] is not None:
        # Fresh tensor with gradient tracking — outside any no_grad context
        inp_grad = preprocess_image(pil_img, cfg['img_size'])
        inp_grad.requires_grad_(True)
        gcam = GradCAM(model, cfg['gradcam_layer'])
        try:
            cam = gcam.generate(inp_grad, target_class=0)
        except Exception as e:
            print(f'GradCAM failed for {model_name}: {e}')
            cam = np.zeros((7, 7), dtype=np.float32)
        finally:
            gcam.remove_hooks()
    else:
        inp_vit = preprocess_image(pil_img, cfg['img_size'])
        cam = vit_attention_map(model, inp_vit)

    cam_img = render_gradcam_overlay(pil_img, cam, title=model_name,
                                      verdict=verdict, conf=conf_show)

    return {'verdict': verdict, 'conf_fake': conf_fake,
            'conf_real': conf_real, 'cam_image': cam_img}

print('Per-model inference function ready.')

#Known test-set accuracies from the training notebook
TRAINING_ACCURACIES = {
    'EfficientNet-B0': 0.9045,
    'ViT-Base':        0.8552,
    'XceptionNet':     0.9432,
    'ResNet50':        0.9357,
}

#Comparison chart
def build_comparison_chart(results: dict) -> np.ndarray:
    names     = list(results.keys())
    fake_p    = [results[n]['conf_fake'] for n in names]
    verdicts  = [results[n]['verdict']   for n in names]
    train_acc = [TRAINING_ACCURACIES.get(n, 0.0) for n in names]
    best_model = max(TRAINING_ACCURACIES, key=TRAINING_ACCURACIES.get)

    fig, (ax_bar, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0a1628')

    for ax in (ax_bar, ax_acc):
        ax.set_facecolor('#0d1f3c')
        ax.tick_params(colors='#c8d8f0', labelsize=10)
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e3a5f')

    #Left — P(fake) per model on the current input
    colours = ['#ff4d6d' if v == 'FAKE' else '#4dffb4' for v in verdicts]
    bars = ax_bar.bar(names, fake_p, color=colours, width=0.55,
                       edgecolor='#1a3a5c', linewidth=1.2)
    ax_bar.axhline(0.5, color='#ffd166', linewidth=1.5,
                    linestyle='--', label='Decision Boundary (0.50)')
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel('P (Fake)', color='#c8d8f0', fontsize=11)
    ax_bar.set_title('Fake Probability — Current Input', color='#e8f0ff',
                      fontsize=12, fontweight='bold', pad=12)
    ax_bar.set_xticklabels(names, color='#c8d8f0', fontsize=9)
    ax_bar.legend(facecolor='#0a1628', edgecolor='#1e3a5f',
                   labelcolor='#ffd166', fontsize=9)
    for bar, val, v in zip(bars, fake_p, verdicts):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                    f'{val:.2%}\n{v}', ha='center', va='bottom',
                    color='white', fontsize=9, fontweight='bold')

    #Right — training test-set accuracy; best model highlighted
    bar_colours_acc = ['#ffd166' if n == best_model else '#4fc3f7' for n in names]
    bars_acc = ax_acc.bar(names, [a * 100 for a in train_acc],
                           color=bar_colours_acc, width=0.55,
                           edgecolor='#1a3a5c', linewidth=1.2)
    ax_acc.set_ylim(80, 100)
    ax_acc.set_ylabel('Test Accuracy (%)', color='#c8d8f0', fontsize=11)
    ax_acc.set_title('Training-Set Test Accuracy', color='#e8f0ff',
                      fontsize=12, fontweight='bold', pad=12)
    ax_acc.set_xticklabels(names, color='#c8d8f0', fontsize=9)
    for bar, val, n in zip(bars_acc, train_acc, names):
        label = f'{val:.2%}' + ('  BEST' if n == best_model else '')
        ax_acc.text(bar.get_x() + bar.get_width() / 2, val * 100 + 0.15,
                    label, ha='center', va='bottom',
                    color='#ffd166' if n == best_model else 'white',
                    fontsize=9, fontweight='bold')

    fig.suptitle(
        f'Best Model by Accuracy:  {best_model}  ({TRAINING_ACCURACIES[best_model]:.2%})',
        color='#ffd166', fontsize=13, fontweight='bold', y=1.02
    )
    plt.tight_layout(pad=2)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
    buf.seek(0)
    arr = np.array(Image.open(buf).convert('RGB'))
    buf.close()
    plt.close(fig)
    return arr

print('Comparison chart builder ready.')

#Main pipeline
def analyse_media(file_input):
    if file_input is None:
        empty = np.zeros((300, 600, 3), dtype=np.uint8)
        return empty, empty, empty, empty, empty, '**No file uploaded.**'

    # Gradio on HF Spaces returns a plain string path; locally it may be a dict
    if isinstance(file_input, dict):
        file_path = file_input.get('name', '') or file_input.get('path', '')
    elif hasattr(file_input, 'name'):
        file_path = file_input.name
    else:
        file_path = str(file_input)

    ext = os.path.splitext(file_path)[-1].lower()
    if ext in ('.mp4', '.avi', '.mov', '.mkv', '.webm'):
        pil_img    = extract_middle_frame(file_path)
        media_type = 'Video (mid-frame extracted)'
    else:
        pil_img    = Image.open(file_path).convert('RGB')
        media_type = 'Image'

    results = {}
    for name in MODEL_REGISTRY:
        if name in loaded_models:
            results[name] = run_single_model(name, pil_img)
        else:
            placeholder = np.zeros((300, 600, 3), dtype=np.uint8)
            results[name] = {'verdict': 'N/A', 'conf_fake': 0.0,
                              'conf_real': 0.0, 'cam_image': placeholder}

    chart      = build_comparison_chart({n: r for n, r in results.items() if n in loaded_models})
    best_model = max(TRAINING_ACCURACIES, key=TRAINING_ACCURACIES.get)

    lines = [
        f'**Media type:** {media_type}',
        f'**File:** `{os.path.basename(file_path)}`',
        '',
        '| Model | Verdict | P(Fake) | P(Real) | Test Accuracy |',
        '|---|---|---|---|---|',
    ]
    for name, r in results.items():
        acc   = TRAINING_ACCURACIES.get(name, 0.0)
        crown = '  **[BEST]**' if name == best_model else ''
        lines.append(
            f'| **{name}**{crown} | {r["verdict"]} '
            f'| {r["conf_fake"]:.2%} | {r["conf_real"]:.2%} | {acc:.2%} |'
        )

    votes      = [r['verdict'] for r in results.values() if r['verdict'] != 'N/A']
    fake_votes = votes.count('FAKE')
    real_votes = votes.count('REAL')
    ensemble   = 'FAKE' if fake_votes > real_votes else 'REAL'

    lines += [
        '',
        f'**Best Model by Test Accuracy:** {best_model} ({TRAINING_ACCURACIES[best_model]:.2%})',
        '',
        f'**Ensemble Verdict (majority vote):** **{ensemble}** '
        f'({fake_votes} FAKE vs {real_votes} REAL)',
    ]

    return (
        results['EfficientNet-B0']['cam_image'],
        results['ViT-Base']['cam_image'],
        results['XceptionNet']['cam_image'],
        results['ResNet50']['cam_image'],
        chart,
        '\n'.join(lines),
    )

print('Main inference pipeline ready.')

#Navy Theme 
NAVY_CSS = """
:root {
    --navy-900: #050d1a; --navy-800: #0a1628; --navy-700: #0d1f3c;
    --navy-600: #112952; --navy-500: #1a3a6e; --navy-400: #1e4a8a;
    --accent-cyan: #4fc3f7; --accent-gold: #ffd166;
    --accent-red: #ff4d6d; --accent-green: #4dffb4;
    --text-primary: #e8f0ff; --text-secondary: #9ab0cc;
    --border: #1e3a5f; --radius: 10px;
}
body, .gradio-container {
    background: var(--navy-900) !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    color: var(--text-primary);
}
#header {
    background: linear-gradient(135deg, var(--navy-700), var(--navy-600));
    border-bottom: 2px solid var(--accent-cyan);
    padding: 24px 32px;
    border-radius: var(--radius) var(--radius) 0 0;
}
#header h1 { font-size: 1.8rem; font-weight: 800; color: var(--text-primary); letter-spacing: 0.04em; margin: 0; }
#header p  { color: var(--text-secondary); margin: 6px 0 0; font-size: 0.95rem; }
#header span.badge {
    display: inline-block; background: var(--navy-500);
    border: 1px solid var(--accent-cyan); color: var(--accent-cyan);
    padding: 2px 10px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 700; margin-right: 6px; letter-spacing: 0.05em;
}
.gr-box, .gr-panel, .gr-form, .gradio-block, .block, .panel {
    background: var(--navy-800) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
.upload-zone {
    border: 2px dashed var(--navy-500) !important;
    background: var(--navy-700) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.3s;
}
.upload-zone:hover { border-color: var(--accent-cyan) !important; }
button.primary {
    background: linear-gradient(135deg, var(--navy-500), var(--accent-cyan)) !important;
    color: var(--navy-900) !important; font-weight: 800 !important;
    letter-spacing: 0.08em !important; border: none !important;
    border-radius: 8px !important; padding: 12px 28px !important;
    font-size: 0.95rem !important; transition: opacity 0.2s, transform 0.15s;
}
button.primary:hover { opacity: 0.9; transform: translateY(-1px); }
button.secondary {
    background: var(--navy-600) !important; color: var(--text-secondary) !important;
    border: 1px solid var(--border) !important; border-radius: 8px !important;
}
.tab-nav button {
    background: var(--navy-700) !important; color: var(--text-secondary) !important;
    border-bottom: 2px solid transparent !important; border-radius: 6px 6px 0 0 !important;
    font-weight: 600; font-size: 0.88rem; letter-spacing: 0.04em;
    transition: color 0.2s, border-color 0.2s;
}
.tab-nav button.selected {
    color: var(--accent-cyan) !important;
    border-bottom-color: var(--accent-cyan) !important;
    background: var(--navy-800) !important;
}
.gr-markdown, .markdown-text {
    color: var(--text-primary) !important; background: var(--navy-700) !important;
    border-radius: var(--radius) !important; padding: 16px !important; font-size: 0.9rem;
}
.gr-markdown table { width: 100%; border-collapse: collapse; }
.gr-markdown th { background: var(--navy-600); color: var(--accent-cyan); padding: 8px 12px; text-align: left; font-size: 0.85rem; letter-spacing: 0.05em; }
.gr-markdown td { padding: 7px 12px; border-bottom: 1px solid var(--border); color: var(--text-primary); }
.gr-markdown tr:hover td { background: var(--navy-600); }
.gr-label, label, .label-wrap span { color: var(--text-secondary) !important; font-size: 0.82rem; letter-spacing: 0.05em; text-transform: uppercase; font-weight: 700; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--navy-800); }
::-webkit-scrollbar-thumb { background: var(--navy-500); border-radius: 3px; }
"""

#Gradio interface
with gr.Blocks(css=NAVY_CSS, title='Deepfake Detection Tool') as demo:

    gr.HTML("""
    <div id="header">
        <h1>Deepfake Detection Tool</h1>
        <p>All four models run in parallel. GradCAM highlights which facial regions triggered the deepfake signal.</p>
        <div style="margin-top:12px">
            <span class="badge">EfficientNet-B0</span>
            <span class="badge">ViT-Base</span>
            <span class="badge">XceptionNet</span>
            <span class="badge">ResNet50</span>
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1, min_width=280):
            gr.Markdown('### Upload Media')
            file_input = gr.File(
                label='Image or Video',
                file_types=['image', 'video'],
                elem_classes=['upload-zone'],
            )
            gr.Markdown(
                '_Supported: JPG, PNG, BMP, TIFF, MP4, AVI, MOV, MKV.  '
                'For videos, the frame at the temporal midpoint is analysed._'
            )
            analyse_btn = gr.Button('Run Analysis', variant='primary')
            clear_btn   = gr.Button('Clear',        variant='secondary')
            gr.Markdown('---')
            gr.Markdown(
                '**How to read the results:**\n'
                '- Red bars / labels — model detected **FAKE**\n'
                '- Green bars / labels — model detected **REAL**\n'
                '- GradCAM overlay highlights the facial regions that drove the decision\n'
                '- Gold bar in the accuracy chart marks the **best model** by test-set accuracy'
            )

        with gr.Column(scale=3):
            gr.Markdown('### Analysis Results')
            with gr.Tabs():

                with gr.TabItem('GradCAM Overlays'):
                    with gr.Row():
                        out_eff = gr.Image(label='EfficientNet-B0', type='numpy')
                        out_vit = gr.Image(label='ViT-Base',        type='numpy')
                    with gr.Row():
                        out_xcp = gr.Image(label='XceptionNet',     type='numpy')
                        out_res = gr.Image(label='ResNet50',         type='numpy')

                with gr.TabItem('Model Comparison'):
                    out_chart = gr.Image(label='Accuracy and Confidence Comparison',
                                          type='numpy')

                with gr.TabItem('Summary'):
                    out_summary = gr.Markdown(
                        value='_Upload a file and click **Run Analysis** to see results._'
                    )

    analyse_btn.click(
        fn      = analyse_media,
        inputs  = [file_input],
        outputs = [out_eff, out_vit, out_xcp, out_res, out_chart, out_summary],
    )

    clear_btn.click(
        fn      = lambda: (None, None, None, None, None, None,
                           '_Upload a file and click **Run Analysis** to see results._'),
        inputs  = [],
        outputs = [file_input, out_eff, out_vit, out_xcp, out_res, out_chart, out_summary],
    )

print('Gradio interface assembled — launching!')

demo.launch(
    server_name = '0.0.0.0',
    server_port = 7860,
    show_error  = True,
    quiet       = False,
)