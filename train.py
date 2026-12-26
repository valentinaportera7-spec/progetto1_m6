
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision.utils import make_grid

from data_pipeline import train_loader
from models.generator import Generator
from models.critic import Critic
from gradient_penalty import compute_gradient_penalty


# --------------------------------------------------
# CONFIGURAZIONE
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LATENT_DIM = 100
NUM_CLASSES = 10
IMAGE_CHANNELS = 3

EPOCHS = 10
LEARNING_RATE = 0.0001

BETA1 = 0.0
BETA2 = 0.9

CRITIC_ITERATIONS = 5
LAMBDA_GP = 10

SAMPLES_PER_CLASS = 8

RESULTS_DIR = "./results"
CHECKPOINT_DIR = "./checkpoints"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# Nomi delle classi STL-10
CLASS_NAMES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck"
]


# --------------------------------------------------
# INIZIALIZZAZIONE MODELLI
# --------------------------------------------------

generator = Generator(
    latent_dim=LATENT_DIM,
    num_classes=NUM_CLASSES,
    img_channels=IMAGE_CHANNELS
).to(DEVICE)

critic = Critic(
    num_classes=NUM_CLASSES,
    img_channels=IMAGE_CHANNELS
).to(DEVICE)


# --------------------------------------------------
# OTTIMIZZATORI
# --------------------------------------------------

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(BETA1, BETA2)
)

optimizer_C = optim.Adam(
    critic.parameters(),
    lr=LEARNING_RATE,
    betas=(BETA1, BETA2)
)


# --------------------------------------------------
# CAMPIONI FISSI PER CONFRONTARE LE EPOCHE
# --------------------------------------------------

fixed_noise = torch.randn(
    NUM_CLASSES * SAMPLES_PER_CLASS,
    LATENT_DIM,
    device=DEVICE
)

fixed_labels = torch.arange(
    NUM_CLASSES,
    device=DEVICE
).repeat_interleave(SAMPLES_PER_CLASS)


# --------------------------------------------------
# FUNZIONE PER SALVARE LA GALLERIA
# --------------------------------------------------

def save_gallery(epoch):

    generator.eval()

    with torch.no_grad():

        generated_images = generator(
            fixed_noise,
            fixed_labels
        )

    # Riporta le immagini da [-1, 1] a [0, 1]
    generated_images = (
        generated_images.clamp(-1, 1) + 1
    ) / 2

    # Griglia: 10 righe x 8 colonne
    grid = make_grid(
        generated_images,
        nrow=SAMPLES_PER_CLASS,
        padding=2
    )

    grid = grid.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(12, 14))
    plt.imshow(grid)
    plt.axis("off")

    plt.title(
        f"cWGAN-GP - Generated Images - Epoch {epoch}"
    )

    # Etichette delle righe
    for row, class_name in enumerate(CLASS_NAMES):

        y_position = (
            (row + 0.5) * 68
        )

        plt.text(
            -3,
            y_position,
            class_name,
            fontsize=9,
            ha="right",
            va="center"
        )

    plt.tight_layout()

    filename = os.path.join(
        RESULTS_DIR,
        f"gallery_epoch_{epoch}.png"
    )

    plt.savefig(
        filename,
        bbox_inches="tight",
        dpi=150
    )

    plt.close()

    generator.train()

    print(f"Galleria salvata: {filename}")


# --------------------------------------------------
# STORICO DELLE LOSS
# --------------------------------------------------

critic_losses = []
generator_losses = []


# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

print("Inizio addestramento cWGAN-GP")
print("Dispositivo:", DEVICE)
print("Numero epoche:", EPOCHS)
print("Numero immagini:", len(train_loader.dataset))


for epoch in range(EPOCHS):

    generator.train()
    critic.train()

    epoch_critic_loss = 0.0
    epoch_generator_loss = 0.0

    num_batches = 0

    for batch_idx, (real_images, labels) in enumerate(train_loader):

        real_images = real_images.to(DEVICE)
        labels = labels.to(DEVICE)

        batch_size = real_images.size(0)

        # ==========================================
        # AGGIORNAMENTO DEL CRITIC
        # ==========================================

        for _ in range(CRITIC_ITERATIONS):

            optimizer_C.zero_grad(set_to_none=True)

            # Generazione immagini false
            noise = torch.randn(
                batch_size,
                LATENT_DIM,
                device=DEVICE
            )

            with torch.no_grad():

                fake_images = generator(
                    noise,
                    labels
                )

            # Score immagini reali e false
            real_scores = critic(
                real_images,
                labels
            )

            fake_scores = critic(
                fake_images,
                labels
            )

            # Gradient Penalty
            gp = compute_gradient_penalty(
                critic,
                real_images,
                fake_images,
                labels,
                DEVICE
            )

            # Wasserstein loss del Critic
            critic_loss = (
                fake_scores.mean()
                - real_scores.mean()
                + LAMBDA_GP * gp
            )

            critic_loss.backward()

            optimizer_C.step()

        # ==========================================
        # AGGIORNAMENTO DEL GENERATOR
        # ==========================================

        optimizer_G.zero_grad(set_to_none=True)

        # Genera nuove immagini con nuovo rumore
        noise = torch.randn(
            batch_size,
            LATENT_DIM,
            device=DEVICE
        )

        # Durante questo aggiornamento il Critic
        # deve fornire gradienti rispetto alle immagini,
        # ma non deve aggiornare i propri parametri.
        for parameter in critic.parameters():
            parameter.requires_grad_(False)

        fake_images = generator(
            noise,
            labels
        )

        fake_scores = critic(
            fake_images,
            labels
        )

        # Il Generator cerca di massimizzare
        # lo score assegnato dal Critic
        generator_loss = -fake_scores.mean()

        generator_loss.backward()

        optimizer_G.step()

        # Riattiva i parametri del Critic
        for parameter in critic.parameters():
            parameter.requires_grad_(True)

        # ==========================================
        # AGGIORNAMENTO STATISTICHE
        # ==========================================

        epoch_critic_loss += critic_loss.item()
        epoch_generator_loss += generator_loss.item()

        num_batches += 1

        if batch_idx % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Batch [{batch_idx + 1}/{len(train_loader)}] "
                f"Critic: {critic_loss.item():.4f} "
                f"Generator: {generator_loss.item():.4f} "
                f"GP: {gp.item():.4f}"
            )

    # ==============================================
    # FINE EPOCA
    # ==============================================

    average_critic_loss = (
        epoch_critic_loss / num_batches
    )

    average_generator_loss = (
        epoch_generator_loss / num_batches
    )

    critic_losses.append(average_critic_loss)
    generator_losses.append(average_generator_loss)

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] completata"
    )

    print(
        f"Critic Loss media: {average_critic_loss:.4f}"
    )

    print(
        f"Generator Loss media: {average_generator_loss:.4f}\n"
    )

    # Salva le immagini alle epoche 1, 5 e 10
    if epoch + 1 in [1, 5, 10]:
        save_gallery(epoch + 1)

    # Galleria prevista dalla traccia ogni 10 epoche
    if (epoch + 1) % 10 == 0:
        print(
            f"Galleria di validazione generata "
            f"all'epoca {epoch + 1}"
        )


# --------------------------------------------------
# SALVATAGGIO CHECKPOINT
# --------------------------------------------------

torch.save(
    generator.state_dict(),
    os.path.join(CHECKPOINT_DIR, "generator.pth")
)

torch.save(
    critic.state_dict(),
    os.path.join(CHECKPOINT_DIR, "critic.pth")
)

print("Checkpoint salvati correttamente.")


# --------------------------------------------------
# GRAFICO DELLE LOSS
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    critic_losses,
    label="Critic Loss"
)

plt.plot(
    range(1, EPOCHS + 1),
    generator_losses,
    label="Generator Loss"
)

plt.xlabel("Epoca")
plt.ylabel("Loss")
plt.title("Andamento delle Loss - cWGAN-GP")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(RESULTS_DIR, "loss_curve.png"),
    dpi=150
)

plt.close()

print("Grafico delle loss salvato.")
print("Addestramento completato!")
