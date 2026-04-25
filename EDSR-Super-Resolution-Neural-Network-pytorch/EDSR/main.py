import config
import torch
import torch.optim as optim
import torch.utils.data as data
from dataset import SRDataset
from model import SR_NN
from tqdm import tqdm

augmentations = config.augmentations
transforms = config.transforms
loss_func = config.loss_func
batch_size = config.batch_size
learning_rate = config.learning_rate
epochs = config.epochs

model = SR_NN(64, 16)
model.cuda()

d_train = SRDataset(
    "data", train=True, transform=transforms, augmentation=augmentations
)
train_data = data.DataLoader(
    d_train,
    batch_size=batch_size,
    shuffle=True,
)

optimizer = optim.Adam(model.parameters(), lr=learning_rate)

model.train()

for _e in range(epochs):
    loss_mean = 0
    lm_count = 0

    train_tqdm = tqdm(train_data, leave=True)
    for x_train, y_train in train_tqdm:
        x_train, y_train = x_train.cuda(), y_train.cuda()
        predict = model(x_train)
        loss = loss_func(predict, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        lm_count += 1
        loss_mean = 1 / lm_count * loss.item() + (1 - 1 / lm_count) * loss_mean
        train_tqdm.set_description(
            f"Epoch [{_e + 1}/{epochs}], loss_mean={loss_mean:.3f}]"
        )

st = model.state_dict()
torch.save(st, "EDSR.pth")
