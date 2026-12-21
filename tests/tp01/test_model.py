import copy

import pytest
import torch
from torch import nn

from labs.tp01.model import AgentBehaviourClassifier, count_trainable_parameters

SEED = 42
N_FEATURES = 4
IMPOSED_BIAS = -2.0
BIAS_SHIFT = 0.75

# Calcul manuel 17B, couche par couche : (m*d + m) paramètres.
LAYER_SCALARS = {"hidden1": 6 * 4 + 6, "hidden2": 4 * 6 + 4, "output": 1 * 4 + 1}
EXPECTED_SCALARS = sum(LAYER_SCALARS.values())  # 63


def _make_model() -> AgentBehaviourClassifier:
    """Modèle neuf, toujours la même initialisation : un test ne touche pas le suivant."""
    torch.manual_seed(SEED)
    return AgentBehaviourClassifier()


def _make_batch(batch_size: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(batch_size, N_FEATURES, generator=generator)


def _logits_with_imposed_output_bias(model: AgentBehaviourClassifier, x: torch.Tensor) -> torch.Tensor:
    """Copie indépendante dont la couche de sortie vaut 0·h + IMPOSED_BIAS."""
    probe = copy.deepcopy(model)
    with torch.no_grad():
        probe.output.weight.zero_()
        probe.output.bias.fill_(IMPOSED_BIAS)
        return probe(x)


@pytest.mark.parametrize("batch_size", [1, 32])
def test_forward_returns_one_finite_logit_per_observation(batch_size):
    model = _make_model()

    with torch.no_grad():
        logits = model(_make_batch(batch_size))

    assert logits.shape == (batch_size, 1)
    assert logits.ndim == 2
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_parameter_count_matches_manual_calculation():
    model = _make_model()

    assert len(list(model.parameters())) == 2 * len(LAYER_SCALARS)  # 6 tenseurs : poids + biais par couche
    assert count_trainable_parameters(model) == EXPECTED_SCALARS
    assert isinstance(model.output, nn.Linear)
    assert (model.output.in_features, model.output.out_features) == (N_FEATURES, 1)
    assert model.output.bias is not None


@pytest.mark.parametrize(("layer_name", "frozen_scalars"), LAYER_SCALARS.items())
def test_counter_excludes_a_frozen_layer_on_a_copy(layer_name, frozen_scalars):
    reference = _make_model()
    frozen_copy = copy.deepcopy(reference)
    for parameter in getattr(frozen_copy, layer_name).parameters():
        parameter.requires_grad_(False)

    assert count_trainable_parameters(frozen_copy) == EXPECTED_SCALARS - frozen_scalars
    assert count_trainable_parameters(reference) == EXPECTED_SCALARS


def test_imposed_output_bias_returns_the_exact_expected_logit():
    model = _make_model()
    x = _make_batch(32)
    with torch.no_grad():
        reference_logits = model(x)

    probe_logits = _logits_with_imposed_output_bias(model, x)

    torch.testing.assert_close(probe_logits, torch.full_like(probe_logits, IMPOSED_BIAS), rtol=0, atol=0)
    with torch.no_grad():
        assert torch.equal(model(x), reference_logits)  # la référence n'a jamais été modifiée


class _SigmoidInForward(AgentBehaviourClassifier):
    """Erreur simulée : une sigmoïde glissée dans forward."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(super().forward(x))


def test_imposed_bias_check_detects_a_sigmoid_inside_forward():
    faulty = _SigmoidInForward()
    faulty.load_state_dict(_make_model().state_dict())  # mêmes poids que la version correcte
    x = _make_batch(32)

    probe_logits = _logits_with_imposed_output_bias(faulty, x)
    sigmoid_of_bias = torch.sigmoid(torch.tensor(IMPOSED_BIAS)).item()

    torch.testing.assert_close(probe_logits, torch.full_like(probe_logits, sigmoid_of_bias), rtol=1e-6, atol=1e-6)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(probe_logits, torch.full_like(probe_logits, IMPOSED_BIAS), rtol=0, atol=0)


def test_backward_gives_finite_gradients_and_leaves_weights_unchanged():
    model = _make_model()
    x = _make_batch(32)
    y = (torch.arange(32) % 2).to(torch.float32).reshape(-1, 1)
    snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    loss = nn.BCEWithLogitsLoss()(model(x), y)
    loss.backward()

    assert loss.shape == ()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert p.grad.shape == p.shape
        assert torch.isfinite(p.grad).all()
        assert torch.equal(p, snapshot[name]), name


def test_output_bias_shift_moves_every_logit_and_spares_the_reference():
    reference = _make_model().eval()
    tampered = copy.deepcopy(reference).eval()
    x = _make_batch(32)
    reference_snapshot = {name: p.detach().clone() for name, p in reference.named_parameters()}
    with torch.no_grad():
        logit_ref = reference(x)
        assert torch.equal(tampered(x), logit_ref)  # même point de départ, aucune réinitialisation
        tampered.output.bias.add_(BIAS_SHIFT)
        logit_copy = tampered(x)

    torch.testing.assert_close(logit_copy - logit_ref, torch.full_like(logit_ref, BIAS_SHIFT), rtol=1e-6, atol=1e-6)

    tampered_parameters = dict(tampered.named_parameters())
    assert [name for name, p in reference.named_parameters()
            if not torch.equal(p, tampered_parameters[name])] == ["output.bias"]
    assert all(torch.equal(p, reference_snapshot[name]) for name, p in reference.named_parameters())
    with torch.no_grad():
        assert torch.equal(reference(x), logit_ref)
