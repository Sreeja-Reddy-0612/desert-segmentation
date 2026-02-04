import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
from torchvision import transforms
import os

BASE = os.path.dirname(__file__)
device = "cpu"


model = smp.Unet(
    encoder_name="mobilenet_v2",
    encoder_weights=None,
    in_channels=3,
    classes=7
)

model.load_state_dict(
    torch.load(
        os.path.join(BASE, "..", "model", "desert_segmentation.pth"),
        map_location=device
    )
)

model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor()
])


def predict(image_path):

    img = Image.open(image_path).convert("RGB")

    inp = transform(img).unsqueeze(0)

    with torch.no_grad():
        pred = model(inp).argmax(1).squeeze().cpu().numpy()

    return pred
