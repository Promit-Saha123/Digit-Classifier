import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision.transforms import ToTensor
from digit_classifier import CNN

# Load device and model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()

# Load test data
test_data = datasets.MNIST(root="data", train=False, transform=ToTensor(), download=True)

# Change this number to see different images (0 to 9999)
index = 450

data, actual_label = test_data[index]
data = data.unsqueeze(0).to(device)

with torch.no_grad():
    output = model(data)
    prediction = output.argmax(dim=1).item()

print(f"Actual:     {actual_label}")
print(f"Predicted:  {prediction}")

image = data.squeeze(0).squeeze(0).cpu().numpy()
plt.title(f"Actual: {actual_label} | Predicted: {prediction}")
plt.imshow(image, cmap='gray')
plt.show()