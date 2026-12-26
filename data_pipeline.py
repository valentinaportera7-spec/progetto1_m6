
import torch
import torchvision

from torch.utils.data import DataLoader, Subset
from torchvision import transforms


# --------------------------------------------------
# CONFIGURAZIONE
# --------------------------------------------------

BATCH_SIZE = 16
DATA_DIR = "./data"
MAX_TRAIN_SAMPLES = 1000
NUM_WORKERS = 0


# --------------------------------------------------
# TRASFORMAZIONI DELLE IMMAGINI
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


# --------------------------------------------------
# CARICAMENTO DATASET STL-10
# --------------------------------------------------

train_dataset = torchvision.datasets.STL10(
    root=DATA_DIR,
    split="train",
    download=True,
    transform=transform
)


# --------------------------------------------------
# SOTTOINSIEME RIPRODUCIBILE
# --------------------------------------------------

if MAX_TRAIN_SAMPLES is not None:
    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    )[:MAX_TRAIN_SAMPLES]

    train_dataset = Subset(
        train_dataset,
        indices.tolist()
    )


# --------------------------------------------------
# DATALOADER
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    drop_last=True
)


# --------------------------------------------------
# TEST DELLA PIPELINE
# --------------------------------------------------

if __name__ == "__main__":

    images, labels = next(iter(train_loader))

    print("Dataset caricato correttamente!")
    print("Numero immagini:", len(train_dataset))
    print("Dimensione batch:", images.shape)
    print("Dimensione etichette:", labels.shape)
    print("Valore minimo:", images.min().item())
    print("Valore massimo:", images.max().item())
