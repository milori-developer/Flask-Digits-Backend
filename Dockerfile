FROM python:3.12.1-bookworm
#Create the folder where our project will be stored
RUN mkdir /nn_compare
#We make it our workdirectory
WORKDIR /nn_compare

RUN apt-get update && apt-get install -y \ 
    python3-pip \ 
    && rm -rf /var/lib/apt/lists/* 
 
# Optionally, upgrade pip to the latest version 
RUN pip3 install --upgrade pip 
#Let's copy the essential files that we MUST use to run our scripts.

RUN pip3 install flask 
RUN pip3 install opencv-python
RUN pip3 install pillow
RUN pip3 install tensorflow
RUN pip install keras
#Executable commands the container will use[Exec Form]
COPY ./routing.py .
COPY ./Neural_Network.py .
COPY ./templates/ ./templates/
COPY ./neural_network_30_30_10.sav .
COPY ./neural_network_keras_seq_CNN_420_10-new/ ./neural_network_keras_seq_CNN_420_10-new/
COPY ./neural_network_keras_seq_CNN_420_10.h5 .
COPY ./neural_network_keras_seq_CNN_32_64_128_420_10.h5 .
COPY ./neural_network_keras_seq_1200_420_10.h5 .
COPY ./neural_network_keras_seq_CNN_420_10_no_dropout.h5 .

#CMD ["python3","flask", "--app", "--host=0.0.0.0"]
ENTRYPOINT ["python3"]
#ENTRYPOINT [ "python3" ]

CMD ["routing.py" ]