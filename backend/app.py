from flask import Flask, request, send_file
from inference import predict
from flask_cors import CORS
import uuid
import os
from PIL import Image
import numpy as np

app = Flask(__name__)
CORS(app)


# ===========================
# COLOR MAP FUNCTION
# ===========================
def colorize(mask):
    palette = {
        0: [0, 0, 0],          # background
        1: [255, 0, 0],
        2: [0, 255, 0],
        3: [0, 0, 255],
        4: [255, 255, 0],
        5: [255, 0, 255],
        6: [0, 255, 255]
    }

    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for k, v in palette.items():
        rgb[mask == k] = v

    return rgb


# ===========================
# OVERLAY FUNCTION
# ===========================
def overlay(img_path, mask):

    img = Image.open(img_path).convert("RGB")
    img = img.resize((256, 256))
    img = np.array(img)

    color = colorize(mask)

    blend = (0.6 * img + 0.4 * color).astype("uint8")

    return blend


# ===========================
# ROUTES
# ===========================

@app.route("/")
def home():
    return "Server Running"


@app.route("/predict", methods=["POST"])
def run():

    if "image" not in request.files:
        return "no file", 400

    file = request.files["image"]

    temp = "temp_" + file.filename
    file.save(temp)

    # ===== MODEL PREDICTION =====
    mask = predict(temp)        # shape (256,256)

    # ===== CREATE OUTPUT =====
    result = overlay(temp, mask)

    out = f"output_{uuid.uuid4()}.png"

    Image.fromarray(result).save(out)

    # remove temp
    try:
        os.remove(temp)
    except:
        pass

    return send_file(out, mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=True)
