from flask import Flask, render_template, request
from PIL import Image
import cv2
import numpy as np
import tensorflow as tf
from Neural_Network import *
import pickle
import json

from io import BytesIO

app = Flask(__name__)
import base64
@app.route('/')
def home_page():
    return 'Hello, World!'
@app.route('/drawing')
def drawing_page():
    return render_template('MNISTCanvas2MoveableImage.html')

@app.route('/send_image',methods=['POST'])
def send_image():
    encoded_image = request.data

#    npArray = np.fromstring(encoded_image.decode('utf-8').split(',')[1], np.uint8)
    jpeg_out = None
    jpeg_str = base64.b64decode(encoded_image)
    #jpeg_str = BytesIO(encoded_image)
    #with open('test_image.jpeg', 'wb') as fh:
    #    fh.write(base64.b64decode(encoded_image))
    with open(r'neural_network_30_30_10.sav', 'rb') as input_file:
        nn = pickle.load(input_file)
    fh1 = BytesIO(base64.b64decode(encoded_image))
    im = Image.open(fh1,"r")
    im = im.resize((28, 28)).convert('L')
    im.save('four.jpg')
    softmax_output = nn.forward(np.asmatrix(np.reshape(np.array(im), (1, 784))) / 255.)

    #im = Image.open(jpeg_str)

    print(jpeg_str)
#    print(decoded_image)

    return json.dumps(softmax_output.tolist()[0])

@app.route('/send_image_keras',methods=['POST'])
def send_image_keras():
    encoded_image = request.data

#    npArray = np.fromstring(encoded_image.decode('utf-8').split(',')[1], np.uint8)
    #jpeg_out = None
    #jpeg_str = base64.b64decode(encoded_image)


    fh1 = BytesIO(base64.b64decode(encoded_image))
    im = Image.open(fh1,"r")
    im = im.resize((28, 28)).convert('L')
    
    cnn_model = tf.keras.models.load_model("neural_network_keras_seq_CNN_420_10-new.h5")

    softmax_output = cnn_model.predict(np.reshape(np.asarray(im),(1,28,28,1)))
        

    return json.dumps(softmax_output.tolist()[0])


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
