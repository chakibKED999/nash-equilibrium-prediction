"""Tests unitaires pour les 4 architectures neuronales (formes, masques, équivariance, pertes)."""

import pytest
import torch

from src.models.axial import AxialNashTransformer
from src.models.axial_refine import AxialRefineNash
from src.models.common import compute_nash_loss
from src.models.gnn import BipartiteGNNNash
from src.models.mlp import MLPNashBaseline


def _make_random_batch(b: int, m: int, n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    A = torch.rand((b, m, n), generator=g)
    B = torch.rand((b, m, n), generator=g)
    return A, B


@pytest.mark.parametrize(
    "model_cls",
    [MLPNashBaseline, BipartiteGNNNash, AxialNashTransformer, AxialRefineNash],
)
def test_models_forward_backward_and_simplex(model_cls):
    kwargs = {"d_model": 32, "n_layers": 2} if model_cls is not MLPNashBaseline else {"max_size": 12, "hidden_dim": 64}
    if model_cls in (AxialNashTransformer, AxialRefineNash):
        kwargs["n_heads"] = 4
    if model_cls is AxialRefineNash:
        kwargs["n_refine"] = 3
    model = model_cls(**kwargs)

    for m, n in [(2, 3), (5, 4), (10, 10)]:
        A, B = _make_random_batch(3, m, n, seed=m * 10 + n)
        x, y = model(A, B)
        assert x.shape == (3, m)
        assert y.shape == (3, n)
        assert torch.all(x >= 0.0) and torch.all(y >= 0.0)
        assert torch.allclose(x.sum(dim=1), torch.ones(3), atol=1e-5)
        assert torch.allclose(y.sum(dim=1), torch.ones(3), atol=1e-5)

        loss, info = compute_nash_loss(A, B, x, y, loss_mode="exploitability")
        assert torch.isfinite(loss)
        loss.backward()
        assert info["eps_mean"] >= 0.0
        model.zero_grad()


@pytest.mark.parametrize(
    "model_cls",
    [BipartiteGNNNash, AxialNashTransformer, AxialRefineNash],
)
def test_equivariance_under_row_and_col_permutations(model_cls):
    kwargs = {"d_model": 32, "n_layers": 2}
    if model_cls in (AxialNashTransformer, AxialRefineNash):
        kwargs["n_heads"] = 4
    if model_cls is AxialRefineNash:
        kwargs["n_refine"] = 3
    model = model_cls(**kwargs).eval()

    A, B = _make_random_batch(2, 4, 5, seed=99)
    with torch.no_grad():
        x, y = model(A, B)
        rp = torch.tensor([2, 0, 3, 1])
        cp = torch.tensor([4, 1, 0, 3, 2])
        A_perm = A[:, rp][:, :, cp]
        B_perm = B[:, rp][:, :, cp]
        xp, yp = model(A_perm, B_perm)

    assert torch.allclose(xp, x[:, rp], atol=1e-5)
    assert torch.allclose(yp, y[:, cp], atol=1e-5)


@pytest.mark.parametrize(
    "model_cls",
    [BipartiteGNNNash, AxialNashTransformer, AxialRefineNash],
)
def test_padding_mask_invariance(model_cls):
    kwargs = {"d_model": 32, "n_layers": 2}
    if model_cls in (AxialNashTransformer, AxialRefineNash):
        kwargs["n_heads"] = 4
    if model_cls is AxialRefineNash:
        kwargs["n_refine"] = 3
    model = model_cls(**kwargs).eval()

    A_small, B_small = _make_random_batch(1, 3, 4, seed=7)
    A_pad = torch.full((1, 6, 7), 99.0)
    B_pad = torch.full((1, 6, 7), -50.0)
    A_pad[:, :3, :4] = A_small
    B_pad[:, :3, :4] = B_small
    rm = torch.tensor([[True, True, True, False, False, False]])
    cm = torch.tensor([[True, True, True, True, False, False, False]])

    with torch.no_grad():
        x_s, y_s = model(A_small, B_small)
        x_p, y_p = model(A_pad, B_pad, row_mask=rm, col_mask=cm)

    assert torch.allclose(x_p[:, :3], x_s, atol=1e-5)
    assert torch.allclose(y_p[:, :4], y_s, atol=1e-5)
    assert torch.allclose(x_p[:, 3:], torch.zeros(1, 3), atol=1e-6)
    assert torch.allclose(y_p[:, 4:], torch.zeros(1, 3), atol=1e-6)


def test_best_equilibrium_loss_mode():
    A, B = _make_random_batch(2, 2, 2, seed=5)
    x = torch.tensor([[0.9, 0.1], [0.2, 0.8]], requires_grad=True)
    y = torch.tensor([[0.9, 0.1], [0.8, 0.2]], requires_grad=True)
    eq_x = torch.zeros((2, 16, 2))
    eq_y = torch.zeros((2, 16, 2))
    eq_x[:, 0] = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    eq_y[:, 0] = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    eq_x[:, 1] = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    eq_y[:, 1] = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    eq_count = torch.tensor([2, 2])

    loss, info = compute_nash_loss(
        A, B, x, y, eq_x=eq_x, eq_y=eq_y, eq_count=eq_count, loss_mode="hybrid"
    )
    assert torch.isfinite(loss)
    assert info["sup_ce"] < 0.7


@pytest.mark.parametrize(
    "model_cls",
    [MLPNashBaseline, BipartiteGNNNash, AxialNashTransformer, AxialRefineNash],
)
def test_cuda_fp16_autocast_forward(model_cls):
    if not torch.cuda.is_available():
        pytest.skip("CUDA non disponible")
    kwargs = {"d_model": 32, "n_layers": 2} if model_cls is not MLPNashBaseline else {"max_size": 12, "hidden_dim": 64}
    if model_cls in (AxialNashTransformer, AxialRefineNash):
        kwargs["n_heads"] = 4
    if model_cls is AxialRefineNash:
        kwargs["n_refine"] = 3
    model = model_cls(**kwargs).cuda()
    A, B = _make_random_batch(2, 4, 5, seed=17)
    A, B = A.cuda(), B.cuda()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        x, y = model(A, B)
        loss, _ = compute_nash_loss(A, B, x.float(), y.float(), loss_mode="exploitability")
    assert torch.isfinite(loss)
    loss.backward()
