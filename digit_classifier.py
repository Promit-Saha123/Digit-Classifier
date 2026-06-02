# 1. Import Libraries
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# 2. Load MNIST dataset

train_data = datasets.MNIST(
    root="data",
    train=True,
    transform=ToTensor(),
    download=True
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    transform=ToTensor(),
    download=True
)


# 3. Create Data Loaders

loaders = {
    "train": DataLoader(
        train_data,
        batch_size=100,
        shuffle=True,
        num_workers=0
    ),

    "test": DataLoader(
        test_data,
        batch_size=100,
        shuffle=False,
        num_workers=0
    )
}


# 4. Build CNN Model

class CNN(nn.Module): # CNN is a children class of parent class nn.Module
    def __init__(self):
        super(CNN, self).__init__()

        # Input image shape: [batch_size, 1, 28, 28]
        # 1 = grayscale channel
        # 28 x 28 = image size

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=10,
            kernel_size=5
        )

        self.conv2 = nn.Conv2d(
            in_channels=10,
            out_channels=20,
            kernel_size=5
        )

        self.conv2_drop = nn.Dropout2d()

        # After conv1 + pool + conv2 + pool:
        # shape becomes [batch_size, 20, 4, 4]
        # 20 * 4 * 4 = 320
        self.fc1 = nn.Linear(20 * 4 * 4, 50)

        # 10 output classes because MNIST digits are 0-9
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        # Starting shape:
        # [batch_size, 1, 28, 28]

        x = self.conv1(x)
        # Shape: [batch_size, 10, 24, 24]
        # 28 - 5 + 1 = 24

        x = F.max_pool2d(x, 2)
        # Shape: [batch_size, 10, 12, 12]

        x = F.relu(x)
        # ReLU keeps positive values and turns negative values into 0

        x = self.conv2(x)
        # Shape: [batch_size, 20, 8, 8]
        # 12 - 5 + 1 = 8

        x = self.conv2_drop(x)
        # Randomly drops some feature maps during training to reduce overfitting

        x = F.max_pool2d(x, 2)
        # Shape: [batch_size, 20, 4, 4]

        x = F.relu(x)

        x = x.view(x.size(0), -1)
        # Flatten:
        # [batch_size, 20, 4, 4] -> [batch_size, 320]

        x = self.fc1(x)
        # Shape: [batch_size, 50]

        x = F.relu(x)

        x = F.dropout(x, training=self.training)
        # Dropout only happens during training, not testing

        x = self.fc2(x)
        # Shape: [batch_size, 10]
        # These are raw class scores for digits 0-9

        return x
        # Do NOT use softmax here because CrossEntropyLoss already handles it


# 5. Set up device, model, loss and optimizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)

loss_fn = nn.CrossEntropyLoss()


# 6. Training function

def train(epoch):
    model.train()

    for batch_index, (data, target) in enumerate(loaders["train"]):
        data = data.to(device)
        target = target.to(device)

        # Step 1: Clear old gradients
        optimizer.zero_grad()

        # Step 2: Make predictions
        output = model(data)

        # Step 3: Compare predictions to real answers
        loss = loss_fn(output, target)

        # Step 4: Calculate gradients
        loss.backward()

        # Step 5: Update model weights
        optimizer.step()

        # Print progress every 20 batches
        if batch_index % 20 == 0:
            images_seen = batch_index * len(data)
            total_images = len(loaders["train"].dataset)
            progress = 100.0 * batch_index / len(loaders["train"])

            print(
                f"Train Epoch: {epoch} "
                f"[{images_seen}/{total_images} "
                f"({progress:.0f}%)] "
                f"Loss: {loss.item():.6f}"
            )


# 7. Testing function

def test():
    model.eval()

    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in loaders["test"]:
            data = data.to(device)
            target = target.to(device)

            # Step 1: Make predictions
            output = model(data)

            # Step 2: Add this batch's loss
            test_loss += loss_fn(output, target).item()

            # Step 3: Pick the class with the highest score
            pred = output.argmax(dim=1)

            # Step 4: Count correct predictions
            correct += (pred == target).sum().item()

    total_batches = len(loaders["test"])
    total_images = len(loaders["test"].dataset)

    average_loss = test_loss / total_batches
    accuracy = 100.0 * correct / total_images

    print("\nTest set:")
    print(f"Average loss: {average_loss:.4f}")
    print(f"Accuracy: {correct}/{total_images} ({accuracy:.2f}%)\n")

if __name__ == "__main__": # Only runs when this file is run directly
    for epoch in range(1, 11):
        train(epoch)
        test()
    
    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("Model saved to mnist_cnn.pth")

    model.eval()

    data, target = test_data[0]
    data = data.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(data)
        prediction = output.argmax(dim=1).item()

    output = model(data)
    prediction = output.argmax(dim=1, keepdim=True).item()

    print(f"Prediction: {prediction}")

    image = data.squeeze(0).squeeze(0).cpu().numpy()

    plt.imshow(image, cmap = 'gray')
    plt.show()