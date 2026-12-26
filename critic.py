
import torch
import torch.nn as nn


class Critic(nn.Module):

    def __init__(
        self,
        num_classes=10,
        img_channels=3
    ):
        super(Critic, self).__init__()

        # Embedding delle classi
        self.label_embedding = nn.Embedding(
            num_classes,
            50
        )

        # Proiezione dell'etichetta in una mappa 64x64
        self.label_projection = nn.Linear(
            50,
            64 * 64
        )

        # Rete convoluzionale del Critic
        # Input: 3 canali immagine + 1 canale classe
        self.main = nn.Sequential(

            nn.Conv2d(
                img_channels + 1,
                64,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                64, 128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LayerNorm([128, 16, 16]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                128, 256,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LayerNorm([256, 8, 8]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                256, 512,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LayerNorm([512, 4, 4]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                512, 1,
                kernel_size=4,
                stride=1,
                padding=0
            )
        )

    def forward(self, images, labels):

        batch_size = images.size(0)

        # Embedding delle etichette
        label_vector = self.label_embedding(labels)

        # Proiezione in una mappa spaziale
        label_map = self.label_projection(label_vector)

        label_map = label_map.view(
            batch_size, 1, 64, 64
        )

        # Concatenazione immagine + informazione di classe
        conditioned_input = torch.cat(
            (images, label_map),
            dim=1
        )

        # Score del Critic
        score = self.main(conditioned_input)

        return score.view(batch_size)
