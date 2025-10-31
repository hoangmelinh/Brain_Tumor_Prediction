import cv2

from keras.models import load_model
from PIL import Image
import numpy as np

model = load_model('BrainTumor10Epochs.h5')

image = cv2.imread('D:\\Deep Learning Project\\pred\\pred0.jpg')

img = Image.fromarray(image)
img = img.resize((64, 64))
img = np.array(img)

input_img = np.expand_dims(img, axis = 0)

pred = model.predict(input_img)

if pred.shape[1] == 1:
    result = (pred > 0.5).astype("int32")
    print("✅ Tumor detected" if result[0][0] == 1 else "❌ No tumor detected")


else:
    result = np.argmax(pred, axis=1)
    print("Predicted class:", result[0])