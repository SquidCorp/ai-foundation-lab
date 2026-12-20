import pytest
import torch
from torch import nn
from labs.tp01.tensor_basics import (
  inspect_tensor,
  linear_forward,
  single_training_step,
  validate_features,
)

def test_tensor_basics_should_return():
  
  t = inspect_tensor(torch.zeros((3, 4), dtype=torch.float32))
  assert t["shape"] == torch.Size([3,4])
  assert t["rank"] == 2
  assert t["dtype"] == torch.float32
  assert t["device"] == torch.device("cpu")
  assert t["numel"]== 12
  assert t["requires_grad"]== False

def test_linear_forward_matches_nn_linear():
  x = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],
    [2.0, 1.0, 0.0, 3.0],
  ])
  weights = torch.tensor([
    [0.5, -1.0, 0.0, 0.5],
    [1.0, 0.0, -0.5, 1.0],
  ])
  bias = torch.tensor([0.5, -1.0])

  layer = nn.Linear(in_features=4, out_features=2)
  with torch.no_grad():
    layer.weight.copy_(weights)
    layer.bias.copy_(bias)

  expected = layer(x)
  actual = linear_forward(x, weights, bias)
  assert torch.equal(actual, expected)

def test_single_training_step_expected_values():
  out = single_training_step(x=2, w=1.5, y=10, lr=0.1)

  assert torch.allclose(out["initial_weight"], torch.tensor(1.5))
  assert torch.allclose(out["initial_prediction"], torch.tensor(3.0))
  assert torch.allclose(out["initial_loss"], torch.tensor(49.0))
  assert torch.allclose(out["gradient"], torch.tensor(-28.0))
  assert torch.allclose(out["updated_weight"], torch.tensor(4.3))
  assert torch.allclose(out["new_prediction"], torch.tensor(8.6))
  assert torch.allclose(out["new_loss"], torch.tensor(1.96))

def test_validate_features_accepts_valid_tensor():
  validate_features(torch.ones(10, 4))

def test_validate_features_rejects_wrong_feature_count():
  with pytest.raises(ValueError):
    validate_features(torch.ones(10, 5))

def test_validate_features_rejects_rank_1():
  with pytest.raises(ValueError):
    validate_features(torch.ones(10))

def test_validate_features_rejects_nan():
  x = torch.ones(10, 4)
  x[0, 0] = float("nan")
  with pytest.raises(ValueError):
    validate_features(x)

def test_validate_features_rejects_inf():
  x = torch.ones(10, 4)
  x[0, 0] = float("inf")
  with pytest.raises(ValueError):
    validate_features(x)

def test_validate_features_rejects_empty_batch():
  with pytest.raises(ValueError):
    validate_features(torch.ones(0, 4))

def test_validate_features_rejects_negatives():
  x = torch.ones(10, 4)
  x[0, 0] = -1.0
  with pytest.raises(ValueError):
    validate_features(x)