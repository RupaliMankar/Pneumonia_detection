import pytest
import torch

from pneumonia.explain import gradcam_heatmap
from pneumonia.models import ARCHITECTURES, REGISTRY, get_model, keep_frozen_bn_eval, set_trainable


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_every_model_outputs_one_logit(arch):
    model = get_model(arch, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)


def test_unknown_architecture_and_vit_size():
    with pytest.raises(ValueError):
        get_model("Nope", pretrained=False)
    with pytest.raises(ValueError):
        get_model("ViT_B16", pretrained=False, img_size=256)


@pytest.mark.parametrize("arch", list(REGISTRY))
def test_freezing_stages(arch):
    model = get_model(arch, pretrained=False)
    count = lambda: sum(p.numel() for p in model.parameters() if p.requires_grad)  # noqa: E731
    total = sum(p.numel() for p in model.parameters())

    set_trainable(model, "head", arch)
    head_only = count()
    set_trainable(model, "finetune", arch)
    finetune = count()
    set_trainable(model, "finetune", arch, unfreeze="all")
    everything = count()

    assert 0 < head_only < finetune < everything == total


def test_frozen_batchnorm_stays_in_eval_mode():
    model = get_model("ResNet18", pretrained=False)
    set_trainable(model, "head", "ResNet18")
    model.train()
    keep_frozen_bn_eval(model)
    assert not model.bn1.training            # frozen: statistics must not drift
    set_trainable(model, "finetune", "ResNet18")
    model.train()
    keep_frozen_bn_eval(model)
    assert model.layer4[0].bn1.training      # unfrozen: normal training behaviour


@pytest.mark.parametrize("arch", ["SimpleCNN", "ResNet18", "EfficientNetB0", "ViT_B16"])
def test_gradcam_works_even_when_backbone_is_frozen(arch):
    """Regression test for the v3 error: 'NoneType' object has no attribute 'shape'."""
    model = get_model(arch, pretrained=False)
    set_trainable(model, "head", arch)       # frozen backbone
    heat = gradcam_heatmap(model, arch, torch.randn(1, 3, 224, 224))
    assert heat.shape == (224, 224)
    assert 0.0 <= heat.min() and heat.max() <= 1.0
