from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import util
import os
import cv2

app = Flask(__name__)
# Load the model
model = load_model('pretrained_model.h5')

@app.route('/', methods=['GET', 'POST'])
def upload_predict():
    if request.method == 'POST':
        image_file = request.files['image']
        if image_file:
            image_location = os.path.join(
                'static', 'images', image_file.filename)
            image_file.save(image_location)
            img = load_img(image_location, target_size=(320, 320))
            img = img_to_array(img)
            img = np.expand_dims(img, axis=0)
            pred = model.predict(img)
            labels = ['Cardiomegaly', 'Emphysema', 'Effusion', 'Hernia', 'Infiltration', 'Mass', 'Nodule', 'Atelectasis', 'Pneumothorax', 'Pleural_Thickening', 'Pneumonia', 'Fibrosis', 'Edema', 'Consolidation']
            top_3_indices = np.argsort(pred[0])[-3:]
            top_3_labels = [labels[i] for i in top_3_indices]
            gradcam_images = []
            for label in top_3_labels:
                gradcam = util.compute_gradcam(model, image_location, 'static/images', label, 'bn')
                gradcam_images.append(gradcam)
            return render_template('index.html', prediction=top_3_labels, images=gradcam_images)
    return render_template('index.html', prediction='')

if __name__ == "__main__":
    app.run(port=3000, debug=True)
