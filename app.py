import os
import webbrowser
import threading

import torch
import torch.nn as nn

from flask import Flask, render_template, request, jsonify
from PIL import Image
from torchvision import transforms, models


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FILE = os.path.join(
    BASE_DIR,
    "alzheimer_resnet18_final.pth"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

IMAGE_SIZE = 224

CLASS_NAMES = [
    "Alzheimers",
    "MCI",
    "Normal"
]

NUM_CLASSES = 3


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("🧠 ALZHEIMER MRI CLASSIFICATION WEB APPLICATION")
print("=" * 70)

print()
print(f"Using device: {device}")


# ============================================================
# LOAD RESNET18
# ============================================================

print()
print("🧠 Loading ResNet18 model...")


if not os.path.exists(MODEL_FILE):

    raise FileNotFoundError(
        f"""
❌ Model file not found:

{MODEL_FILE}

Make sure alzheimer_resnet18_final.pth
is inside the Alzheimer_Project folder.
"""
    )


# Create ResNet18 architecture

model = models.resnet18(
    weights=None
)


# Replace classifier

num_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(p=0.30),
    nn.Linear(
        num_features,
        NUM_CLASSES
    )
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=device
)


# Your training code saves a dictionary containing
# "model_state_dict"

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    # Compatibility with a plain state_dict model
    model.load_state_dict(
        checkpoint
    )


model = model.to(device)

model.eval()


print("✅ Model loaded successfully.")


# ============================================================
# CLASS MAPPING
# ============================================================

print()
print("📌 CLASS MAPPING")

for index, class_name in enumerate(CLASS_NAMES):

    print(
        f"{index} → {class_name}"
    )

print()
print("=" * 70)


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# ALLOWED IMAGE EXTENSIONS
# ============================================================

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "bmp",
    "webp"
}


def allowed_file(filename):

    return (
        "." in filename
        and
        filename.rsplit(
            ".",
            1
        )[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# PREDICTION API
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    # --------------------------------------------------------
    # CHECK FILE
    # --------------------------------------------------------

    if "file" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image file received."
        }), 400


    file = request.files["file"]


    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400


    # --------------------------------------------------------
    # CHECK EXTENSION
    # --------------------------------------------------------

    if not allowed_file(
        file.filename
    ):

        return jsonify({
            "success": False,
            "error": (
                "Invalid image format. "
                "Use JPG, JPEG, PNG, BMP or WEBP."
            )
        }), 400


    # --------------------------------------------------------
    # SAVE UPLOAD
    # --------------------------------------------------------

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    try:

        file.save(filepath)

    except Exception as e:

        return jsonify({
            "success": False,
            "error": f"Could not save image: {str(e)}"
        }), 500


    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    try:

        image = Image.open(
            filepath
        ).convert("RGB")

    except Exception as e:

        return jsonify({
            "success": False,
            "error": f"Invalid image file: {str(e)}"
        }), 400


    # --------------------------------------------------------
    # PREPROCESS IMAGE
    # --------------------------------------------------------

    image_tensor = transform(
        image
    )

    image_tensor = image_tensor.unsqueeze(
        0
    )

    image_tensor = image_tensor.to(
        device
    )


    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    try:

        with torch.no_grad():

            outputs = model(
                image_tensor
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_class = torch.max(
                probabilities,
                dim=1
            )


        predicted_index = (
            predicted_class.item()
        )

        confidence_value = (
            confidence.item() * 100
        )


        # ----------------------------------------------------
        # ALL CLASS PROBABILITIES
        # ----------------------------------------------------

        probability_values = (
            probabilities[0].cpu().numpy()
            * 100
        )


        probability_dict = {}

        for i, class_name in enumerate(
            CLASS_NAMES
        ):

            probability_dict[class_name] = round(
                float(
                    probability_values[i]
                ),
                2
            )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        result = {

            "success": True,

            "prediction":
                CLASS_NAMES[
                    predicted_index
                ],

            "confidence":
                round(
                    confidence_value,
                    2
                ),

            "probabilities":
                probability_dict

        }


        print()
        print("=" * 70)
        print("🎯 PREDICTION")
        print("=" * 70)

        print(
            f"Prediction : "
            f"{result['prediction']}"
        )

        print(
            f"Confidence : "
            f"{result['confidence']}%"
        )

        print(
            f"Probabilities : "
            f"{result['probabilities']}"
        )

        print("=" * 70)


        return jsonify(
            result
        )


    except Exception as e:

        print(
            f"❌ Prediction error: {e}"
        )

        return jsonify({
            "success": False,
            "error": (
                f"Prediction failed: {str(e)}"
            )
        }), 500


# ============================================================
# BROWSER AUTO-OPEN
# ============================================================

def open_browser():

    webbrowser.open(
        "http://127.0.0.1:5000"
    )


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("🚀 SERVER STARTING")
    print("=" * 70)

    print()
    print(
        "🌐 Opening browser automatically:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print()
    print("=" * 70)


    # Open browser after Flask has started
    threading.Timer(
        1.5,
        open_browser
    ).start()


    # IMPORTANT:
    # debug=False prevents Flask's development
    # reloader from launching the browser twice.

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )