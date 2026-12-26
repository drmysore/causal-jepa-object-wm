"""Unit tests for ObjectSlotEncoder, CausalJEPAPredictor, PatchTokenJEPA, masking, and SIGReg."""

import numpy as np
import torch

from cjepa.env import NUM_OBJECTS, ArenaState, MultiObjectCollisionEnv
from cjepa.model import (
    CausalJEPAPredictor,
    ObjectSlotEncoder,
    PatchTokenEncoder,
    PatchTokenPredictor,
    sigreg_loss,
)
from cjepa.train import sample_object_context_mask


def test_sigreg_distinguishes_isotropic_vs_collapsed() -> None:
    """SIGReg is small on standard normal embeddings and large on collapsed embeddings."""
    torch.manual_seed(0)
    z_iso = torch.randn(512, 16)
    z_collapsed = torch.ones(512, 16) * 0.5 + 1e-3 * torch.randn(512, 16)

    loss_iso = float(sigreg_loss(z_iso, num_slices=32, num_knots=17).item())
    loss_col = float(sigreg_loss(z_collapsed, num_slices=32, num_knots=17).item())

    assert loss_iso >= 0.0
    assert loss_col > loss_iso * 10.0


def test_slot_encoder_presence_and_removal_detection() -> None:
    """ObjectSlotEncoder outputs K=4 tokens and detects removed objects via presence drop."""
    env = MultiObjectCollisionEnv()
    pos = np.array(
        [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]], dtype=np.float32
    )
    full_st = ArenaState(pos, np.zeros_like(pos), np.ones(NUM_OBJECTS, dtype=bool))
    removed_st = full_st.copy()
    removed_st.active_mask[1] = False

    f_full = torch.from_numpy(env.render(full_st)).unsqueeze(0)
    f_rem = torch.from_numpy(env.render(removed_st)).unsqueeze(0)

    enc = ObjectSlotEncoder(num_objects=NUM_OBJECTS, slot_dim=16)
    enc.eval()
    with torch.no_grad():
        s_full, p_full, masks = enc.encode_with_details(f_full)
        s_rem, p_rem, _ = enc.encode_with_details(f_rem)
        recon = enc.decode(s_full)

    assert s_full.shape == (1, NUM_OBJECTS, 16)
    assert masks.shape == (1, NUM_OBJECTS + 1, 16, 16)
    assert recon.shape == (1, 3, 32, 32)
    # Present objects have high presence; removed object 1 drops sharply
    assert float(p_full[0, 1].item()) > 0.75
    assert float(p_rem[0, 1].item()) < 0.25
    assert float(p_rem[0, 2].item()) > 0.75


def test_cjepa_masking_and_removal_invariance() -> None:
    """CausalJEPAPredictor supports object masking, active_obj_mask removal, and attention extraction."""
    torch.manual_seed(1)
    pred = CausalJEPAPredictor(slot_dim=16, num_objects=4, context_len=3, d_model=32, n_layers=2, n_heads=4)
    pred.eval()

    ctx = torch.randn(4, 3, 4, 16)
    act = torch.randn(4, 2)
    gen = torch.Generator().manual_seed(42)
    ctx_mask = sample_object_context_mask(4, 3, 4, mask_prob=1.0, generator=gen)
    assert ctx_mask.shape == (4, 3, 4)
    assert bool(ctx_mask.any())
    # Frame 0 (t-2) is preserved as anchor
    assert not bool(ctx_mask[:, 0, :].any())

    out_masked = pred.predict_next(ctx, act, context_mask=ctx_mask)
    assert out_masked.shape == (4, 4, 16)
    assert torch.isfinite(out_masked).all()

    # Latent object removal: perturbing removed slot 1 must have ZERO effect on other objects!
    active = torch.ones(4, 4, dtype=torch.bool)
    active[:, 1] = False
    ctx_perturbed = ctx.clone()
    ctx_perturbed[:, :, 1, :] += 50.0

    with torch.no_grad():
        out_a = pred.predict_next(ctx, act, active_obj_mask=active)
        out_b = pred.predict_next(ctx_perturbed, act, active_obj_mask=active)
        attn = pred.extract_object_attention(ctx, act)

    # Objects 0, 2, 3 are strictly invariant to perturbations of removed object 1
    assert torch.allclose(out_a[:, [0, 2, 3]], out_b[:, [0, 2, 3]], atol=1e-5)
    assert attn.shape == (4, 4, 4)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(4, 4), atol=1e-4)


def test_patch_token_jepa_shapes() -> None:
    """PatchTokenEncoder & PatchTokenPredictor produce 64 spatial patch tokens cleanly."""
    enc = PatchTokenEncoder(patch_size=4, token_dim=16)
    pred = PatchTokenPredictor(num_tokens=64, token_dim=16, context_len=2, d_model=32, n_layers=2, n_heads=4)

    frames = torch.rand(2, 3, 32, 32)
    tokens = enc(frames)
    recon = enc.decode(tokens)
    assert tokens.shape == (2, 64, 16)
    assert recon.shape == (2, 3, 32, 32)

    ctx = torch.randn(2, 2, 64, 16)
    actions = torch.randn(2, 3, 2)
    roll = pred.rollout(ctx, actions)
    assert roll.shape == (2, 3, 64, 16)
    assert torch.isfinite(roll).all()


def test_masked_frame_zero_leakage() -> None:
    """Perturbing a masked context slot must not change CausalJEPAPredictor output."""
    torch.manual_seed(7)
    pred = CausalJEPAPredictor(slot_dim=8, num_objects=4, context_len=3, d_model=24, n_layers=1, n_heads=4)
    pred.eval()
    ctx = torch.randn(3, 3, 4, 8)
    act = torch.randn(3, 2)
    mask = torch.zeros(3, 3, 4, dtype=torch.bool)
    mask[:, -1, 2] = True  # Mask object 2 at final context frame t

    ctx_pert = ctx.clone()
    ctx_pert[:, -1, 2, :] += 100.0
    with torch.no_grad():
        out_a = pred.predict_next(ctx, act, context_mask=mask)
        out_b = pred.predict_next(ctx_pert, act, context_mask=mask)
    assert torch.allclose(out_a, out_b, atol=1e-5)


def test_unsupervised_slot_encoder_and_cjepa_training_smoke() -> None:
    """Unsupervised slot encoder achieves >0.95 probe R^2 and C-JEPA predictor trains cleanly."""
    from cjepa.env import generate_factual_dataset
    from cjepa.train import (
        TrainingConfig,
        encode_episodes_slots,
        train_object_predictor,
        train_position_probe,
        train_slot_encoder,
    )

    env = MultiObjectCollisionEnv()
    eps = generate_factual_dataset(env, n_episodes=14, episode_len=8, seed=123)
    cfg = TrainingConfig(
        seed=123,
        slot_dim=8,
        d_model=24,
        n_layers=1,
        n_heads=4,
        context_len=3,
        rollout_steps=2,
        slot_epochs=3,
        pred_epochs=3,
        batch_size=16,
    )
    enc, s_hist = train_slot_encoder(eps, cfg)
    assert len(s_hist["recon_mse"]) == 3

    slots, pres = encode_episodes_slots(enc, eps)
    assert float(pres.mean().item()) > 0.90

    positions = np.stack([e.positions for e in eps], axis=0)
    probe, r2 = train_position_probe(slots, positions)
    assert r2 > 0.95
    assert probe(slots[:1]).shape == (1, 9, 4, 2)

    actions = torch.from_numpy(np.stack([e.actions for e in eps], axis=0))
    pred_cj, h_cj = train_object_predictor(slots, actions, cfg, object_masking=True, seed_offset=1)
    pred_un, h_un = train_object_predictor(slots, actions, cfg, object_masking=False, seed_offset=2)
    assert h_cj["pred_mse"][-1] < h_cj["pred_mse"][0]
    assert h_un["pred_mse"][-1] < h_un["pred_mse"][0]
    assert isinstance(pred_cj, CausalJEPAPredictor) and isinstance(pred_un, CausalJEPAPredictor)

