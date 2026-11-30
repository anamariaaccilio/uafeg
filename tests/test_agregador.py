"""Controles de la versión 2: grafo con detector de inpainting, codificación, gate monótono, sello del test final."""
import numpy as np
import pytest
import torch

from src.schemas.evidence import DecisionLabel, ForensicResult
from tests.test_thesis_graph import thesis_packet
from uafeg.v2.encode import GRAPH_FEATURES, encode, stack
from uafeg.v2.graph import build_graph_v2
from uafeg.v2.model import UAFEGv2
from uafeg.v2.selective import Calibrator, ltt_threshold, softmax


def v2_packet(score=0.7):
    p = thesis_packet()
    fi = ForensicResult(available=True, method="fixture", score=score, reliability=0.6, uncertainty=0.4,
                        localization_area=0.1, status="MEASURED")
    return p.model_copy(update={"forensic_inpaint": fi})


def test_inpaint_node_is_added_and_optional():
    g = build_graph_v2(v2_packet())
    assert g.inpaint_idx is not None and g.x[g.inpaint_idx, 0] == pytest.approx(0.7)
    g0 = build_graph_v2(v2_packet(), use_inpaint=False)
    assert g0.inpaint_idx is None and g0.n == g.n - 1


def test_encoding_never_reads_the_claim_record():
    p = v2_packet()
    t = p.model_copy(deep=True)
    t.claim.expected_label = DecisionLabel.SUSPICIOUS
    t.claim.condition = "C4"
    t.claim.claim_id = "otro"
    a, b = encode(build_graph_v2(p)), encode(build_graph_v2(t))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert a["graph"].shape == (len(GRAPH_FEATURES),)


def batch(n=3):
    e = stack([encode(build_graph_v2(v2_packet(s))) for s in np.linspace(0.1, 0.9, n)])
    return {k: torch.tensor(v) for k, v in e.items()}


def test_monotone_gate_never_decreases_with_quality():
    b = batch()
    m = UAFEGv2(n_resid=b["resid"].shape[1], n_graph=len(GRAPH_FEATURES), monotone=True)
    with torch.no_grad():
        m.w.normal_()
    z = torch.rand(50, 4)
    for col in range(4):
        hi = z.clone()
        hi[:, col] += 0.3
        for t in range(4):
            assert torch.all(m.gates(t, hi) >= m.gates(t, z) - 1e-7)


def test_fixed_gate_equals_product_formula():
    b = batch()
    m = UAFEGv2(n_resid=b["resid"].shape[1], n_graph=len(GRAPH_FEATURES), gate="fixed")
    z = torch.tensor([[0.5, 0.8, 0.9, 0.7]])
    assert float(m.gates(1, z)) == pytest.approx(0.5 * 0.8 * 0.9 * 0.7)


def test_variants_forward_shapes():
    b = batch()
    for kw in ({}, {"gate": "none"}, {"gate": "fixed"}, {"residual": False}, {"graph": False}, {"monotone": False}):
        m = UAFEGv2(n_resid=b["resid"].shape[1], n_graph=len(GRAPH_FEATURES), **kw)
        m.set_standardization(b)
        assert m(b).shape == (3, 3)


def test_test_final_is_sealed(monkeypatch):
    from experiments import datos
    monkeypatch.delenv("UAFEG_UNSEAL_TEST_FINAL", raising=False)
    with pytest.raises(PermissionError):
        datos.load_split("test_final")


def test_calibrators_and_ltt():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(400, 3)) * 3
    y = np.array([rng.choice(3, p=p) for p in softmax(z / 2)])
    for m in ("temperature", "vector", "dirichlet"):
        p = Calibrator(m).fit(z, y)(z)
        assert np.allclose(p.sum(1), 1)
    U = -np.sum(softmax(z) * np.log(softmax(z)), 1)
    tau, trace = ltt_threshold(U, softmax(z).argmax(1) != y, alpha=0.2, delta=0.1)
    if tau is not None:
        acc = U <= tau
        assert (softmax(z).argmax(1) != y)[acc].mean() <= 0.3
