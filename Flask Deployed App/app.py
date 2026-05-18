from flask import Flask, request, jsonify
from PIL import Image
import torchvision.transforms.functional as TF
import sys
from pathlib import Path
import json
import torch

project_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_dir))
import CNN

model_path = project_dir / "plant_disease_model_1_latest.pt"
mapping_path = project_dir / "class_mapping.json"
if mapping_path.exists():
    with mapping_path.open("r", encoding="utf-8") as f:
        idx_to_classes = json.load(f)
else:
    idx_to_classes = CNN.idx_to_classes

num_classes = len(idx_to_classes)
model = CNN.CNN(num_classes)
model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
model.eval()


def predict_image(image_file):
    image = Image.open(image_file).convert("RGB")
    image = image.resize((224, 224))
    input_data = TF.to_tensor(image).unsqueeze(0)
    with torch.no_grad():
        output = model(input_data)
    index = int(torch.argmax(output, dim=1).item())
    return index


def pretty_label(class_name: str) -> str:
    return (
        class_name.replace("___", " - ")
        .replace("_", " ")
        .replace("  ", " ")
        .strip()
    )


def issue_and_precautions(class_name: str) -> dict:
    lower = class_name.lower()
    friendly_name = pretty_label(class_name)

    if "healthy" in lower:
        return {
            "issue": f"{friendly_name} (healthy)",
            "precautions": (
                "The plant looks healthy. Continue with regular care: maintain good soil moisture, "
                "provide balanced nutrients, ensure adequate sunlight, and monitor for pests."
            ),
        }

    if "bacterial" in lower:
        return {
            "issue": f"{friendly_name} (bacterial infection)",
            "precautions": (
                "Remove infected leaves, avoid overhead watering, sterilize pruning tools, "
                "and consider a copper-based spray or antibacterial treatment."
            ),
        }

    if "virus" in lower or "mosaic" in lower or "curl" in lower:
        return {
            "issue": f"{friendly_name} (viral infection)",
            "precautions": (
                "Viral diseases cannot be cured once established. Remove and destroy infected plants, "
                "control insect vectors, and use certified disease-free seedlings."
            ),
        }

    if "spider" in lower or "mite" in lower:
        return {
            "issue": f"{friendly_name} (insect pest infestation)",
            "precautions": (
                "Spider mites are an insect pest. Rinse leaves with water, improve humidity and airflow, "
                "and treat with an appropriate miticide or insecticidal soap."
            ),
        }

    if "rust" in lower:
        return {
            "issue": f"{friendly_name} (rust disease)",
            "precautions": (
                "Rust is a fungal disease. Remove affected leaves, increase air circulation, "
                "keep foliage dry, and apply a suitable fungicide."
            ),
        }

    if any(word in lower for word in ["powdery", "mildew", "blight", "spot", "rot", "scab", "leaf mold", "cercospora", "septoria", "target"]):
        return {
            "issue": f"{friendly_name} (fungal or leaf disease)",
            "precautions": (
                "This appears to be a fungal leaf disease. Remove infected material, "
                "avoid wetting the foliage, improve ventilation, and apply a plant-safe fungicide."
            ),
        }

    return {
        "issue": f"{friendly_name} (plant disease detected)",
        "precautions": (
            "The plant shows signs of disease. Remove damaged tissue, improve hygiene, "
            "keep the foliage dry, and consult a crop protection specialist if needed."
        ),
    }


app = Flask(__name__)

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "message": "Plant disease backend is running"})

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"success": False, "error": "Missing image file in request"}), 400

    image_file = request.files['image']
    if image_file.filename == '':
        return jsonify({"success": False, "error": "Empty filename"}), 400

    try:
        pred = predict_image(image_file)
        class_name = idx_to_classes.get(str(pred), None) if isinstance(idx_to_classes, dict) else idx_to_classes.get(pred, "unknown")
        if class_name is None:
            class_name = "unknown"
        info = issue_and_precautions(class_name)
        return jsonify({
            "success": True,
            "predicted_index": pred,
            "predicted_class": class_name,
            "issue": info["issue"],
            "precautions": info["precautions"],
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
