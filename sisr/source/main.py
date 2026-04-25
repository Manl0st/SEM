import torch
import torch.nn as nn
from tqdm import tqdm


loss_func = nn.L1Loss()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train(
    model,
    train_data,
    optimizer,
    epochs,
    max_steps_per_epoch=None,
    show_progress=True,
):

    model.to(DEVICE)
    model.train()

    for epoch_idx in range(epochs):
        loss_mean = 0
        lm_count = 0

        iterator = tqdm(train_data, leave=True) if show_progress else train_data
        for step_idx, (x_train, y_train) in enumerate(iterator, start=1):
            x_train, y_train = x_train.to(DEVICE), y_train.to(DEVICE)
            predict = model(x_train)
            loss = loss_func(predict, y_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lm_count += 1
            loss_mean = 1 / lm_count * loss.item() + (1 - 1 / lm_count) * loss_mean
            if show_progress:
                iterator.set_description(
                    f"Epoch [{epoch_idx + 1}/{epochs}], loss_mean={loss_mean:.3f}]"
                )

            if max_steps_per_epoch is not None and step_idx >= max_steps_per_epoch:
                break

    return model


# st = model.state_dict()
# torch.save(st, "EDSR.pth")
