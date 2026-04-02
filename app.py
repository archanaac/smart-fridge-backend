from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from PIL import Image
import numpy as np
import tflite_runtime.interpreter as tflite

app = Flask(__name__)
CORS(app)

# Load TFLite model
model_path = "models/tflite_model.tflite"
interpreter = tflite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Example labels
labels = ["Apple", "Banana", "Milk", "Broccoli", "Strawberry", "Blueberry"]

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"item": "Unknown Item"})
    file = request.files["file"]
    file_path = os.path.join("temp_image.jpg")
    file.save(file_path)

    # Preprocess image
    img = Image.open(file_path).convert("RGB")
    img = img.resize((224,224))
    input_data = np.expand_dims(np.array(img, dtype=np.float32)/255.0, axis=0)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    predicted_index = int(np.argmax(output_data))
    predicted_label = labels[predicted_index]

    return jsonify({"item": predicted_label})

if __name__ == "__main__":
    app.run(debug=True)