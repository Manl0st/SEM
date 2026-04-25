import torch
import torchvision.transforms.v2 as tfs
from PIL import Image

from model import SR_NN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SR_NN(64, 16)
model.load_state_dict(torch.load("model/EDSR.pth", map_location=device))
model.to(device)
model.eval()

scale = 2
mean = (0.4488, 0.4371, 0.4040)

to_in = tfs.Compose(
    [
        tfs.ToImage(),
        tfs.ToDtype(torch.float32, scale=True),
        tfs.Normalize(mean=mean, std=(1.0, 1.0, 1.0)),
    ]
)

to_out = tfs.Compose(
    [
        tfs.Normalize(mean=(-mean[0], -mean[1], -mean[2]), std=(1.0, 1.0, 1.0)),
    ]
)

img = Image.open("input.png").convert("RGB")
W, H = img.size

W2 = W - (W % scale)
H2 = H - (H % scale)
img = img.crop((0, 0, W2, H2))

lr_img = img.resize((W2 // scale, H2 // scale), resample=Image.Resampling.BICUBIC)
lr_img.save("low_quality.png")

x = to_in(lr_img)
x = x.unsqueeze(0).to(device)

with torch.no_grad():
    y = model(x)

x = to_in(img)
x = x.unsqueeze(0)
x = x.to(device)

with torch.no_grad():
    y = model(x)

y = y.squeeze(0).cpu()
y = to_out(y)
y = torch.clamp(y, 0.0, 1.0)
out_img = tfs.ToPILImage()(y)
out_img.save("output_x2.png")
