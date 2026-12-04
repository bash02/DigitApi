import os

import torch
import torch.nn as nn
import torch.optim as optim
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from prediction.digit_model.model import DigitCNN, MODEL_PATH as DIGIT_MODEL_PATH
from prediction.alphabet_model.model import AlphabetCNN, MODEL_PATH as ALPHABET_MODEL_PATH


class Command(BaseCommand):
    help = "Train the digit or alphabet CNN model explicitly"

    def add_arguments(self, parser):
        parser.add_argument(
            "--model",
            choices=("all", "digit", "alphabet"),
            default="all",
            help="Which model to train (default: all)",
        )
        parser.add_argument("--epochs", type=int, default=5)
        parser.add_argument("--batch-size", type=int, default=64)
        parser.add_argument("--learning-rate", type=float, default=0.001)
        parser.add_argument("--digit-data", default=None)
        parser.add_argument("--alphabet-data", default=None)

    def handle(self, *args, **options):
        selected = options["model"]

        if selected in ("all", "digit"):
            data_dir = options["digit_data"] or self._find_digit_data()
            self._train_digit(
                data_dir,
                options["epochs"],
                options["batch_size"],
                options["learning_rate"],
            )

        if selected in ("all", "alphabet"):
            data_dir = options["alphabet_data"] or os.path.join(settings.BASE_DIR, "alphabet")
            self._train_alphabet(
                data_dir,
                options["epochs"],
                options["batch_size"],
                options["learning_rate"],
            )

    def _find_digit_data(self):
        candidates = (
            os.path.join(settings.BASE_DIR, "digit"),
            os.path.join(settings.BASE_DIR, "mnist_extracted"),
        )
        for candidate in candidates:
            if os.path.isdir(candidate):
                return candidate
        raise CommandError(
            "Digit dataset not found. Use --digit-data or create /digit or /mnist_extracted."
        )

    def _train_digit(self, data_dir, epochs, batch_size, learning_rate):
        if not os.path.isdir(data_dir):
            raise CommandError("Digit dataset directory does not exist: %s" % data_dir)

        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,),),
        ])
        self._train(
            DigitCNN,
            DIGIT_MODEL_PATH,
            data_dir,
            transform,
            epochs,
            batch_size,
            learning_rate,
            "digit",
        )

    def _train_alphabet(self, data_dir, epochs, batch_size, learning_rate):
        if not os.path.isdir(data_dir):
            raise CommandError("Alphabet dataset directory does not exist: %s" % data_dir)

        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,),),
        ])
        self._train(
            AlphabetCNN,
            ALPHABET_MODEL_PATH,
            data_dir,
            transform,
            epochs,
            batch_size,
            learning_rate,
            "alphabet",
        )

    def _train(self, model_class, model_path, data_dir, transform, epochs, batch_size, learning_rate, label):
        dataset = datasets.ImageFolder(root=data_dir, transform=transform)
        if len(dataset) == 0:
            raise CommandError("No training images found in: %s" % data_dir)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model_class().to(device)

        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
            self.stdout.write("Continuing from existing %s model" % label)
        else:
            self.stdout.write("Training a new %s model" % label)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            self.stdout.write(
                "Epoch %d/%d: Loss = %.4f" % (epoch + 1, epochs, total_loss)
            )

        torch.save(model.state_dict(), model_path)
        self.stdout.write(self.style.SUCCESS("Saved %s model at %s" % (label, model_path)))
