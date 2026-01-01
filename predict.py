import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import json
from PIL import Image
import argparse

image_size = 224
def process_image(image):
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    image = tf.image.resize(image, (image_size, image_size))
    image /= 255
    return image.numpy()

def predict(image_path, model, top_k):
    image = Image.open(image_path)
    image = np.asarray(image)
    processed_image = process_image(image)
    expanded_image = np.expand_dims(processed_image, axis=0)

    model_prediction = model.predict(expanded_image)

    top_k_probs, top_k_classes = tf.nn.top_k(model_prediction, k=top_k)

    top_k_probs = list(top_k_probs.numpy()[0])
    top_k_classes = list(top_k_classes.numpy()[0])
     
    return top_k_probs, top_k_classes

parser = argparse.ArgumentParser(description="project udicity, Image Classifier")
parser.add_argument('image_path')
parser.add_argument('Fares')
parser.add_argument('--top_k', type = int, default = 1)
parser.add_argument('--category_names', default='./label_map.json', action="store", type=str)

args = parser.parse_args()
image_path = args.image_path
Fares = args.Fares
top_k = args.top_k
category_names = args.category_names

with open(category_names, 'r') as f:
    class_names = json.load(f)


loaded_keras_model = tf.keras.models.load_model(Fares, custom_objects={'KerasLayer': hub.KerasLayer}, compile=False)
print(loaded_keras_model.summary())


top_k_probs, top_k_classes = predict(image_path, loaded_keras_model, top_k) 
print('List of flower labels along with corresponding probabilities:', top_k_classes, top_k_probs)

for flower in range(len(top_k_classes)): 
    print('Flower Name:', class_names.get(str(top_k_classes[flower]+1)))
    print('Class Probabilty:', top_k_probs[flower])