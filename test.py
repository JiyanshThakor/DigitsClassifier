import joblib as jb
from PIL import Image
import numpy as np

model = jb.load("0-9Classifier.pkl")

image = np.array(Image.open('demo.png').resize((8,8)).convert('L')).flatten().reshape(1,-1)

prediction = model.predict(image)

print("Model thinks, its the image of:", prediction)