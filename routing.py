from flask import Flask, render_template, request
from flask_cors import CORS
from PIL import Image
import numpy as np
import tensorflow as tf
import keras
from Neural_Network import *
import pickle
import json

from io import BytesIO

app = Flask(__name__)
CORS(app)
import base64

# load trained models

keras_nn_model = tf.keras.models.load_model("neural_network_keras_seq_1200_420_10.h5")

cnn_model = tf.keras.models.load_model("neural_network_keras_seq_CNN_420_10.h5")

cnn_no_dropout_model = tf.keras.models.load_model("neural_network_keras_seq_CNN_420_10_no_dropout.h5")


nn_model = None
with open(r'neural_network_30_30_10.sav', 'rb') as input_file:
    nn_model = pickle.load(input_file)

@app.route('/')
def home_page():
    return 'Hello, World!'
@app.route('/drawing')
def drawing_page():
    return render_template('MNISTCanvas2MoveableImage.html')

@app.route('/MNIST')
def drawing_digit():
    return render_template('MNISTCanvasFetch.html')

@app.route('/send_image',methods=['POST'])
def send_image():
    print("send IMAGE !!!")
    encoded_image = request.data

#    npArray = np.fromstring(encoded_image.decode('utf-8').split(',')[1], np.uint8)
    jpeg_out = None
    jpeg_str = base64.b64decode(encoded_image)

    fh1 = BytesIO(base64.b64decode(encoded_image))
    im = Image.open(fh1,"r")
    im = im.resize((28, 28)).convert('L')
    nn_softmax_output = nn_model.forward(np.asmatrix(np.reshape(np.array(im), (1, 784))) / 255.)
    cnn_softmax_output = cnn_model.predict(np.reshape(np.asarray(im),(1,28,28,1)))
    cnn_no_dropout_softmax_output = cnn_no_dropout_model.predict(np.reshape(np.asarray(im),(1,28,28,1)))

    keras_nn_softmax_output = keras_nn_model.predict(np.asmatrix(np.reshape(np.array(im), (1, 784))) / 255.)

    print({"nnKerasSoftmax":keras_nn_softmax_output.tolist()[0],  "cnnNoDropOutSoftmax":cnn_no_dropout_softmax_output.tolist()[0], "cnnSoftmax":cnn_softmax_output.tolist()[0],"nnSoftmax":nn_softmax_output.tolist()[0]})

#    print(jpeg_str)
#    print(decoded_image)

    return json.dumps({"nnKerasSoftmax":keras_nn_softmax_output.tolist()[0],  "cnnNoDropOutSoftmax":cnn_no_dropout_softmax_output.tolist()[0], "cnnSoftmax":cnn_softmax_output.tolist()[0],"nnSoftmax":nn_softmax_output.tolist()[0]})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
