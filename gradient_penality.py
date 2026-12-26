
import torch


def compute_gradient_penalty(
    critic,
    real_images,
    fake_images,
    labels,
    device
):

    batch_size = real_images.size(0)

    # Coefficienti casuali per l'interpolazione
    alpha = torch.rand(
        batch_size, 1, 1, 1,
        device=device
    )

    # Immagini interpolate
    interpolated = (
        alpha * real_images
        + (1 - alpha) * fake_images
    ).requires_grad_(True)

    # Valutazione delle immagini interpolate
    critic_scores = critic(
        interpolated,
        labels
    )

    # Calcolo dei gradienti
    gradients = torch.autograd.grad(
        outputs=critic_scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(critic_scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    # Appiattimento dei gradienti
    gradients = gradients.reshape(
        batch_size, -1
    )

    # Norma L2
    gradient_norm = gradients.norm(
        2,
        dim=1
    )

    # Penalità
    penalty = (
        (gradient_norm - 1) ** 2
    ).mean()

    return penalty
