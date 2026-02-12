import requests
import numpy as np
import json
import random
from tensorflow import keras

# Cargamos el dataset de prueba
(train_images, train_labels), (test_images, test_labels) = keras.datasets.fashion_mnist.load_data()

# Seleccionamos una imagen aleatoria del conjunto de prueba (de 0 a 9999)
random_index = random.randint(0, len(test_images) - 1)
image_to_predict = test_images[random_index]
true_label = test_labels[random_index]

# Nombres de las clases para verificar la etiqueta
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Convertimos la imagen de numpy a una lista (formato que puede ser serializado a JSON)
image_list = image_to_predict.tolist()

# Preparamos los datos para la solicitud POST
data = {
    "image": image_list
}

# Envia la solicitud POST a la API
url = 'http://127.0.0.1:5001/predict'
headers = {'Content-Type': 'application/json'}

try:
    response = requests.post(url, data=json.dumps(data), headers=headers)
    response.raise_for_status() # Lanza un error si la solicitud no fue exitosa
    prediction_result = response.json()
    
    # Imprimimos los resultados
    print("--- Resultado de la predicción ---")
    print(f"Etiqueta real: {class_names[true_label]}")
    print(f"Predicción del modelo: {prediction_result['prediction']}")
    print(f"Confianza: {prediction_result['confidence']:.2f}")

    # Mostramos la imagen
    import matplotlib.pyplot as plt
    plt.imshow(image_to_predict, cmap=plt.cm.binary)
    plt.title(f"Imagen a predecir: {class_names[true_label]}")
    plt.show()

except requests.exceptions.RequestException as e:
    print(f"Error al conectar con la API: {e}")