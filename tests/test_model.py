# tests/test_model.py
import torch
import pytest
from digit_classifier import CNN

@pytest.fixture
def model():
    return CNN().eval()

def test_output_shape(model):
    x = torch.randn(1, 1, 28, 28)   # single image
    out = model(x)
    assert out.shape == (1, 10), f"Expected (1,10), got {out.shape}"

def test_batch_output_shape(model):
    x = torch.randn(64, 1, 28, 28)  # batch of 64
    out = model(x)
    assert out.shape == (64, 10)

def test_output_is_raw_logits(model):
    """Output should NOT be softmaxed — values shouldn't sum to 1"""
    x = torch.randn(1, 1, 28, 28)
    out = model(x)
    total = torch.softmax(out, dim=1).sum().item()
    assert abs(total - 1.0) < 1e-5   # softmax of logits sums to 1
    assert not torch.allclose(out.sum(), torch.tensor(1.0))  # raw logits don't

def test_no_nan_in_output(model):
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert not torch.isnan(out).any()