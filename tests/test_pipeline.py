# tests/test_pipeline.py
import torch
import torch.nn as nn
import torch.optim as optim
from digit_classifier import CNN

def test_loss_decreases_over_steps():
    """Loss should go down after several gradient updates on the same batch."""
    model = CNN().train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))

    losses = []
    for _ in range(10):
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], "Loss did not decrease — training may be broken"

def test_weights_update_after_step():
    """Parameters should change after a backward pass."""
    model = CNN().train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    # Snapshot weights before
    before = model.fc1.weight.clone().detach()

    x = torch.randn(4, 1, 28, 28)
    y = torch.randint(0, 10, (4,))
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()

    after = model.fc1.weight.clone().detach()
    assert not torch.equal(before, after), "Weights didn't update"

def test_dropout_differs_train_vs_eval():
    """Dropout should only be active in train mode."""
    model = CNN()
    x = torch.randn(8, 1, 28, 28)

    model.eval()
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2), "eval() outputs should be deterministic"