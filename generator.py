
import torch
import torch.nn as nn


class Generator(nn.Module):

    def __init__(
        self,
        latent_dim=100,
        num_classes=10,
        img_channels=3
    ):
        super(Generator, self).__init__()

        # Embedding delle etichette
        self.label_embedding = nn.Embedding(
            num_classes,
            50
        )

        # Livello fully connected
        self.fc = nn.Linear(
            latent_dim + 50,
            512 * 4 * 4
        )

        # Rete convoluzionale generativa
        self.main = nn.Sequential(

            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                512, 256,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                256, 128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                128, 64,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                64, img_channels,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            # Output nell'intervallo [-1, 1]
            nn.Tanh()
        )

    def forward(self, noise, labels):

        # Codifica delle etichette
        label_vector = self.label_embedding(labels)

        # Concatenazione rumore + classe
        input_vector = torch.cat(
            (noise, label_vector),
            dim=1
        )

        # Proiezione e reshape
        x = self.fc(input_vector)
        x = x.view(-1, 512, 4, 4)

        # Generazione immagine
        image = self.main(x)

        return image
