import os
import torch
import torch.nn as nn

# CONFIGURABLE PARAMETERS
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'digit_model.pth')

# DEFINE CNN MODEL #
class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Linear(32 * 7 * 7, 10)  # 10 classes for digits (0-9)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# DEVICE AND INFERENCE MODEL
# Training is explicit via: python manage.py train_models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitCNN().to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
else:
    print("Digit model file not found; train it with 'python manage.py train_models --model digit'")

model.eval()
