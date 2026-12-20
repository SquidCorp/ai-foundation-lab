import torch

def inspect_tensor(tensor: torch.Tensor) -> dict:
  return {
    "shape": tensor.shape,
    "rank": tensor.ndim,
    "dtype": tensor.dtype,
    "device": tensor.device,
    "numel": tensor.numel(),
    "requires_grad": tensor.requires_grad
  }

def linear_forward(
    x: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # W is (out, in); y = x @ W.T + b
    return x @ weights.T + bias

def single_training_step(x, w, y, lr) -> dict:
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    w = torch.tensor(w, dtype=torch.float32, requires_grad=True)

    initial_weight = w.detach().clone()
    initial_prediction = x * w
    initial_loss = (initial_prediction - y) ** 2

    initial_loss.backward()
    gradient = w.grad.detach().clone()

    with torch.no_grad():
        w -= lr * w.grad

    new_prediction = x * w
    new_loss = (new_prediction - y) ** 2

    return {
        "initial_weight": initial_weight,
        "initial_prediction": initial_prediction,
        "initial_loss": initial_loss,
        "gradient": gradient,
        "updated_weight": w.detach().clone(),
        "new_prediction": new_prediction,
        "new_loss": new_loss,
    }

def validate_features(
    x: torch.Tensor,
    expected_features: int = 4,
) -> None:
    if x.ndim != 2:
        raise ValueError(f"expected rank 2, got rank {x.ndim}")
    if x.shape[0] == 0:
        raise ValueError("expected at least one observation")
    if x.shape[1] != expected_features:
        raise ValueError(
            f"expected {expected_features} features, got {x.shape[1]}"
        )
    if not torch.isfinite(x).all():
        raise ValueError("features contain NaN or Inf")
    if (x < 0).any():
        raise ValueError("features must be non-negative")