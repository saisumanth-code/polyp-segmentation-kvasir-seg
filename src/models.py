"""Model zoo: U-Net (CNN encoder-decoder) and SegFormer-B0 (hierarchical transformer + MLP decoder)."""
import time, torch, torch.nn as nn, torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class UNet(nn.Module):
    def __init__(self, encoder="resnet18", pretrained=True, attn="none"):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.m = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=1,
                          decoder_attention_type=None if attn == "none" else attn)  # attn='scse' -> B-2 module
    def forward(self, x): return self.m(x)
    def encoder_params(self): return list(self.m.encoder.parameters())
    def decoder_params(self):
        e = {id(p) for p in self.m.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in e]


class SegFormer(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:   # MiT-B0 encoder pretrained on ImageNet-1k, decode head random
            self.m = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=1)
        else:            # default config == B0 architecture
            self.m = SegformerForSemanticSegmentation(SegformerConfig(num_labels=1))
    def forward(self, x):
        z = self.m(pixel_values=x).logits                      # 1/4 resolution
        return F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
    def encoder_params(self): return list(self.m.segformer.parameters())
    def decoder_params(self): return list(self.m.decode_head.parameters())


def build_model(name, encoder="resnet18", pretrained=True, attn="none"):
    return UNet(encoder, pretrained, attn) if name == "unet" else SegFormer(pretrained)


def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def count_flops(model, size):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval(); x = torch.randn(1, 3, size, size)
    with FlopCounterMode(display=False) as fc:
        model.cpu()(x)
    return fc.get_total_flops()          # FLOPs (multiply+add = 2 FLOPs), counts conv/matmul


@torch.no_grad()
def inference_time_ms(model, size, device="cpu", n=20):
    model.eval().to(device); x = torch.randn(1, 3, size, size, device=device)
    for _ in range(3): model(x)
    if device == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(n): model(x)
    if device == "cuda": torch.cuda.synchronize()
    return (time.time() - t) / n * 1000
