import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from flask import Flask, request, jsonify

# Inicializamos la aplicación Flask
app = Flask(__name__)

# Cargamos el modelo de TensorFlow/Keras
MODEL_PATH = 'fashion_mnist_model.h5'
model = keras.models.load_model(MODEL_PATH)

# Nombres de las clases
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Definimos la ruta de la API
@app.route('/predict', methods=['POST'])
def predict():
    # Obtenemos los datos de la imagen desde la solicitud
    data = request.json['image']
    
    # Convertimos la lista de píxeles a un array de NumPy
    image_array = np.array(data, dtype=np.float32)

    # Preprocesamos la imagen (normalizar y redimensionar)
    image_normalized = image_array / 255.0
    image_reshaped = image_normalized.reshape(1, 28, 28, 1)

    # Hacemos la predicción
    prediction = model.predict(image_reshaped)
    predicted_class_index = np.argmax(prediction[0])
    predicted_class_name = class_names[predicted_class_index]

    # Devolvemos la predicción en formato JSON
    return jsonify({
        'prediction': predicted_class_name,
        'confidence': float(np.max(prediction[0]))
    })

# Iniciamos la aplicación
if __name__ == '__main__':
     app.run(host='0.0.0.0', port=5001)
    # app.run(debug=True, host='0.0.0.0')