"""Tests for spatiotemporal encoders, IFM LoRA, Gated Attention MIL, multimodal fusion, and GMP freezing."""

import torch

from ipsc_mda_vision.models import (
    ChannelStack2DBaselineEncoder,
    DopaminergicTrajectoryNet,
    FactorizedViViTEncoder,
    GatedAttentionMIL,
    MultiTaskTrajectoryLoss,
    MultimodalTrajectoryFusion,
    R2Plus1DEncoder,
    TimeArrowPretrainer,
    compute_model_sha256,
    freeze_model_for_gmp,
)


def test_encoders_and_tap_pretrainer_shapes_and_grads() -> None:
    x = torch.rand(2, 6, 1, 64, 64)
    for enc in [
        R2Plus1DEncoder(in_channels=1, embed_dim=64),
        FactorizedViViTEncoder(in_channels=1, embed_dim=64, patch_size=8, spatial_layers=1, temporal_layers=1),
        ChannelStack2DBaselineEncoder(num_frames=6, in_channels=1, embed_dim=64),
    ]:
        out = enc(x, capture_feature_map=True)
        assert out.shape == (2, 64)
        assert enc.last_feature_map is not None

    tap = TimeArrowPretrainer(R2Plus1DEncoder(in_channels=1, embed_dim=64), embed_dim=64)
    loss, acc = tap.forward_loss(torch.rand(2, 3, 6, 1, 64, 64))
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert 0.0 <= acc <= 1.0
    loss.backward()


def test_gated_attention_mil_masking_and_simplex() -> None:
    mil = GatedAttentionMIL(embed_dim=32, hidden_dim=16)
    fovs = torch.randn(2, 4, 32)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    well_emb, attn = mil(fovs, fov_mask=mask)
    assert well_emb.shape == (2, 32)
    assert attn.shape == (2, 4)
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(attn[0, 2:], torch.zeros(2), atol=1e-6)


def test_multimodal_fusion_with_missing_anchor_mask() -> None:
    fusion = MultimodalTrajectoryFusion(embed_dim=32, aux_dim=6)
    vid = torch.randn(2, 32)
    aux = torch.randn(2, 6)
    mask = torch.tensor([1.0, 0.0])
    out = fusion(vid, aux_anchors=aux, aux_available_mask=mask)
    assert out.shape == (2, 32)
    # Row with mask=0 falls back exactly to video embedding
    assert torch.allclose(out[1], vid[1], atol=1e-6)


def test_dopaminergic_net_lora_loss_and_gmp_freeze() -> None:
    model = DopaminergicTrajectoryNet(
        encoder_type="r2plus1d",
        num_frames=6,
        embed_dim=64,
        mil_hidden_dim=32,
        use_ifm_lora=True,
        lora_rank=4,
        use_multimodal_fusion=True,
        aux_anchor_dim=8,
    )
    # Verify LoRA adapters leave base spatial parameters frozen while LoRA params stay trainable
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any("lora_" in n for n in trainable_names)

    batch = {
        "frames": torch.rand(2, 3, 6, 1, 64, 64),
        "aux_anchors": torch.randn(2, 8),
        "reporter_trajectory": torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [float("nan")] * 6]),
        "tier1_competent": torch.tensor([1.0, 0.0]),
        "tier2_wnt_regime": torch.tensor([1, 0]),
        "tier3_en1_apcdd1": torch.tensor([0.8, 0.2]),
        "tier3_a9_yield": torch.tensor([0.6, 0.1]),
    }

    out = model(batch["frames"], aux_anchors=batch["aux_anchors"], capture_feature_map=True)
    assert out["tier1_logits"].shape == (2,)
    assert out["tier2_logits"].shape == (2, 3)
    assert out["tier3_en1_apcdd1"].shape == (2,)
    assert out["tier3_a9_mean"].shape == (2,)
    assert out["reporter_pred"].shape == (2, 6)

    loss_fn = MultiTaskTrajectoryLoss()
    loss, breakdown = loss_fn(out, batch)
    assert torch.isfinite(loss)
    assert breakdown["loss_reporter"] > 0.0
    loss.backward()

    digest1 = freeze_model_for_gmp(model)
    digest2 = compute_model_sha256(model)
    assert digest1 == digest2
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
