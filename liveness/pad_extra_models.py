"""Offline-only PAD adapters. No downloads, live imports or threshold changes.

DeepPixBiS uses Bob's documented FaceCropBoundingBox resize path because the
frozen SCRFD cache has no eyes. This is NOT the eye-aligned OULU benchmark crop.
See models/pad_extra/SOURCES.json for provenance and this limitation.
"""
from pathlib import Path
import math

BASE = Path(__file__).resolve().parent / 'models/pad_extra'
WEIGHTS = {
    'anti_spoof_mn3': BASE / 'anti_spoof_mn3/anti-spoof-mn3.onnx',
    'deeppixbis_oulu': BASE / 'deeppixbis_oulu/deep_pix_bis_OULU_Protocol_1_model_0_0-24844429.pth',
    # Hyp-OC (FG 2024, MIT): ONE-CLASS, trained on OULU-NPU real faces only (+ pseudo-negatives).
    'hypoc_oulu': BASE / 'hypoc_oulu/best_epoch_oulu.pth',
    # Same weights, NON-UPSTREAM input: pixels 0-255 minus mean. Upstream (0-1 minus ~129) made
    # every image score ~0.645 real (black image 0.641) on 12-07 robot frames.
    'hypoc_oulu_x255': BASE / 'hypoc_oulu/best_epoch_oulu.pth',
    # Same method, weights trained on other datasets (cross-domain on robot), same 0-255 input.
    'hypoc_replay_x255': BASE / 'hypoc_oulu/best_epoch_replayattack.pth',
    'hypoc_casia_x255': BASE / 'hypoc_oulu/best_epoch_casia_mfsd.pth',
    # Zero-shot CLIP ViT-B/32 (openai): never trained on any PAD data; text prompts only.
    'clip_zeroshot': BASE / 'clip_zeroshot/models--timm--vit_base_patch32_clip_224.openai/snapshots/a6f597a30f7b82c51704746581f9a4e41421e878/open_clip_model.safetensors',
}
CLIP_REAL = ['a photo of a real human face', 'a live photo of a human face']
CLIP_SPOOF = ['a photo of a printed photograph of a face', 'a photo of a face shown on a phone or tablet screen',
              'a photo of a paper print of a face']


def probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('PAD output must be a finite REAL probability')
    return value


def prepare(frame_bgr, scrfd_bbox, name):
    import cv2
    import numpy as np
    box = np.asarray(scrfd_bbox, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Expected finite SCRFD xyxy box')
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Empty SCRFD box')
    if name == 'anti_spoof_mn3':
        # OMZ interactive demo default: square, 1.2x, dx=dy=1, then clip.
        x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
        side = int(1.2 * max(w, h))
        x1, y1 = x + w // 2 - side // 2, y + h // 2 - side // 2
        x2, y2 = x1 + side, y1 + side
        size, mean, std = 128, [151.2405, 119.5950, 107.8395], [63.0105, 56.4570, 55.0035]
    elif name.startswith('hypoc_') or name == 'clip_zeroshot':
        return _prepare_pil(frame_bgr, box, name)
    elif name == 'deeppixbis_oulu':
        # Bob FaceCropBoundingBox.transform(resize=True): no margin, bilinear.
        size, mean, std = 224, [.485, .456, .406], [.229, .224, .225]
    else:
        raise ValueError('Unknown PAD model: ' + name)
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Box outside frame')
    rgb = cv2.cvtColor(cv2.resize(frame_bgr[y1:y2, x1:x2], (size, size),
                                 interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32)
    if name == 'deeppixbis_oulu':
        rgb /= 255.
    normalized = (rgb - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=np.float32)


def _prepare_pil(frame_bgr, box, name):
    """Hyp-OC: upstream dataloader on a no-margin SCRFD crop (Resize 224 bicubic, ToTensor,
    Normalize(mean=VGG-Face*255 means, std=1) -- reproduced exactly, incl. 0-1 minus ~129).
    CLIP: 1.5x square crop (keeps print/screen border context), open_clip preprocess."""
    import cv2
    import numpy as np
    from PIL import Image
    x1, y1, x2, y2 = box
    if name == 'clip_zeroshot':
        cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, 1.5 * max(x2 - x1, y2 - y1)
        x1, y1, x2, y2 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Box outside frame')
    img = Image.fromarray(cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    if name == 'clip_zeroshot':
        return img  # backend applies open_clip preprocess
    arr = np.asarray(img.resize((224, 224), Image.BICUBIC), np.float32)
    if name == 'hypoc_oulu':
        arr /= 255.
    arr = arr - np.asarray([129.186279296875, 104.76238250732422, 93.59396362304688], np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)


class ExtraPAD:
    """score(BGR uint8 image, SCRFD xyxy box) -> REAL probability.

    A callable backend permits tests without loading real weights. Its input is
    float32 NCHW; its output is the native ONNX probabilities or pixel map.
    """
    def __init__(self, name, backend=None):
        if name not in WEIGHTS:
            raise ValueError('Unknown PAD model: ' + name)
        self.name = name
        self.paths = {name: WEIGHTS[name]}
        self.backend = backend
        if backend is not None:
            return
        path = WEIGHTS[name]
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; see robot_eval_20261207/pad_extra_urls.txt')
        if name == 'anti_spoof_mn3':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), sess_options=options,
                                               providers=['CPUExecutionProvider'])
            self.backend = lambda batch: self.session.run(None, {self.session.get_inputs()[0].name: batch})[0]
        elif name.startswith('hypoc_'):
            import sys
            import torch
            sys.path.insert(0, str(path.parent))
            torch.set_num_threads(2)
            from hypoc_arch import Vgg_face_dag, hyp_classifier
            import numpy as np
            # Checkpoint stores numpy scalars (epoch/metrics); allowlist only those, still weights_only.
            safe = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype] + [type(np.dtype(c)) for c in 'dfil?']
            with torch.serialization.safe_globals(safe):
                checkpoint = torch.load(str(path), map_location='cpu', weights_only=True)
            self.enc, self.cls = Vgg_face_dag('fc6'), hyp_classifier(c=0.1)
            self.enc.load_state_dict(checkpoint['encoder_state_dict'], strict=True)
            self.cls.load_state_dict(checkpoint['classifier_state_dict'], strict=True)
            del checkpoint
            self.enc.eval(); self.cls.eval()
            def forward(batch):
                with torch.inference_mode():
                    return torch.softmax(self.cls(self.enc(torch.from_numpy(batch)))[1], 1).numpy()
            self.backend = forward
        elif name == 'clip_zeroshot':
            import torch
            import open_clip
            torch.set_num_threads(2)
            model, _, pre = open_clip.create_model_and_transforms(
                'ViT-B-32', pretrained=str(path))  # local openai weights, no download
            tok = open_clip.get_tokenizer('ViT-B-32')
            model.eval()
            with torch.inference_mode():
                t = model.encode_text(tok(CLIP_REAL + CLIP_SPOOF))
                t = t / t.norm(dim=-1, keepdim=True)
            def forward(img):
                with torch.inference_mode():
                    f = model.encode_image(pre(img)[None])
                    f = f / f.norm(dim=-1, keepdim=True)
                    p = torch.softmax(100. * f @ t.T, 1)
                return torch.stack([p[:, :len(CLIP_REAL)].sum(1), p[:, len(CLIP_REAL):].sum(1)], 1).numpy()
            self.backend = forward
        else:
            import torch
            from torch import nn
            from torchvision.models import densenet161
            torch.set_num_threads(1)
            # Minimal upstream architecture; no ImageNet weight download.
            class DeepPixBiS(nn.Module):
                def __init__(self):
                    super().__init__()
                    dense = densenet161(weights=None)
                    self.enc = nn.Sequential(*list(dense.features.children())[:8])
                    self.dec = nn.Conv2d(384, 1, kernel_size=1, padding=0)
                    self.linear = nn.Linear(14 * 14, 1)

                def forward(self, x):
                    dec = torch.sigmoid(self.dec(self.enc(x)))
                    return dec, torch.sigmoid(self.linear(dec.view(-1, 14 * 14)))
            # Official checkpoints are tensor state dictionaries, never execute pickle globals.
            checkpoint = torch.load(str(path), map_location='cpu', weights_only=True)
            self.model = DeepPixBiS()
            self.model.load_state_dict(checkpoint['state_dict'], strict=True)
            del checkpoint
            self.model.eval()
            def forward(batch):
                with torch.inference_mode():
                    return self.model(torch.from_numpy(batch))[0].numpy()
            self.backend = forward

    def score(self, frame_bgr, scrfd_bbox):
        import numpy as np
        output = np.asarray(self.backend(prepare(frame_bgr, scrfd_bbox, self.name)))
        if self.name.startswith('hypoc_') or self.name == 'clip_zeroshot':
            if output.shape != (1, 2) or not np.isfinite(output).all() or abs(float(output.sum()) - 1) > .001:
                raise ValueError('Expected two probabilities')
            return probability(output[0, 0])  # Hyp-OC label 0 = real (upstream dataloader); CLIP col 0 = real prompts
        if self.name == 'anti_spoof_mn3':
            if output.shape != (1, 2) or not np.isfinite(output).all() or not np.all((0 <= output) & (output <= 1)) or abs(float(output.sum()) - 1) > .001:
                raise ValueError('Expected two native softmax probabilities')
            return probability(output[0, 0])  # class 0 REAL; do not apply softmax twice
        if output.shape != (1, 1, 14, 14) or not np.isfinite(output).all() or not np.all((0 <= output) & (output <= 1)):
            raise ValueError('Expected sigmoid pixel map 1x1x14x14')
        return probability(output.mean())  # upstream default scoring_method=pixel_mean
