# tile encoders
from pathlib import Path

import torch
import torch.nn.functional as F


def fetch_encoder(cfg):
    if cfg["name"] == "resnet50":
        import torchvision

        model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        model.fc = torch.nn.Identity()
        return model
    if cfg["name"] == "debug":
        return _DebugEncoder(cfg["dim"])

    import timm

    kwargs = {"pretrained": True}
    if cfg["name"] == "h_optimus_0":
        kwargs.update(init_values=1e-5, dynamic_img_size=False)
    elif cfg["name"] == "uni2_h":
        kwargs.update(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                      embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                      mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8,
                      dynamic_img_size=True)
    elif cfg["name"] == "uni":
        kwargs.update(init_values=1e-5, dynamic_img_size=True)
    elif cfg["name"] == "conch":
        return ConchEmbedding.fetch(cfg)
    elif cfg["name"] == "virchow2":
        kwargs.update(mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
        return Virchow2Embedding(timm.create_model(cfg["hub_id"], **kwargs))
    return timm.create_model(cfg["hub_id"], **kwargs)


def save_encoder(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)


def load_encoder(cfg, weights_path=None, device="cpu"):
    if cfg["name"] == "debug":
        model = _DebugEncoder(cfg["dim"])
    elif weights_path is not None:
        model = torch.load(weights_path, map_location="cpu", weights_only=False)
    else:
        model = fetch_encoder(cfg)
    return model.eval().to(device)


def gpu_preprocess(tiles, cfg):
    x = tiles.permute(0, 3, 1, 2).float().div_(255)
    size = cfg["input_size"]
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor(cfg["mean"], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class Virchow2Embedding(torch.nn.Module):

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        tokens = self.vit(x)
        return torch.cat([tokens[:, 0], tokens[:, 5:].mean(1)], dim=-1)


class ConchEmbedding(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    @classmethod
    def fetch(cls, cfg):
        import os

        from conch.open_clip_custom import create_model_from_pretrained

        model, _ = create_model_from_pretrained("conch_ViT-B-16", cfg["hub_id"],
                                                hf_auth_token=os.environ.get("HF_TOKEN"))
        enc = cls(model.eval())
        with torch.inference_mode():
            dim = enc(torch.zeros(1, 3, cfg["input_size"], cfg["input_size"])).shape[-1]
        if dim != cfg["dim"]:
            raise ValueError(f"CONCH embedding has {dim} numbers, configs/encoder/conch.yaml says {cfg['dim']}")
        return enc

    def forward(self, x):
        return self.model.encode_image(x, proj_contrast=False, normalize=False)


class _DebugEncoder(torch.nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 7, stride=4),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(16, dim),
        )

    def forward(self, x):
        return self.net(x)
