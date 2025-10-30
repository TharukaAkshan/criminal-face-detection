import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import time
import tensorflow as tf
# from tensorflow import keras
import keras
# from tensorflow.keras import layers, models
from keras import layers


# Data Loading and Splitting >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

def DataSplitting(dataset_path , imageSize , batchSize):
    train_Data = tf.keras.utils.image_dataset_from_directory(
        dataset_path,batch_size = batchSize,image_size = imageSize,validation_split = 0.2,subset = "training",seed = 123 )

    Val_Data = tf.keras.utils.image_dataset_from_directory(
        dataset_path,batch_size = batchSize,image_size = imageSize,validation_split = 0.2,subset = "validation",seed = 123 )

    return train_Data, Val_Data


# Data Visualizing >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

def VisualizeData(train_Data):
    classes = train_Data.class_names
    classesCount = len(classes)
    print("Classes : {}".format(classes))
    
    for image_batch, labels_batch in train_Data:
        print("Image shape : {}".format(image_batch.shape))
        print("Label shape : {}".format(labels_batch.shape))
        break
    
    return classesCount
    
    
    
# Data Preprocessing >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

def Datapreprocessing(trainData , ValidationData):
    #Feature Scaling
    trainData = trainData.map(lambda x,y: (x/255,y))
    ValidationData = ValidationData.map(lambda x,y: (x/255,y))
     
    return trainData, ValidationData



# Model Training >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

def modelTraining(output_value, train_Data, Val_Data, savepath):
    
    # Create Model Architecture

    model = tf.keras.models.Sequential()

    model.add(tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal", input_shape=(128,128,3)),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2)
    ]))
    # input_shape = (128,128,3)
    model.add(tf.keras.layers.Conv2D(16, kernel_size = (3,3), activation = 'relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(tf.keras.layers.Conv2D(32, kernel_size = (3,3), activation = 'relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(128, activation = 'relu'))
    model.add(tf.keras.layers.Dense(output_value, activation = 'softmax'))     

    model.compile(optimizer = 'adam', loss= 'sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print(model.summary())
    
    
    # train model
    history = model.fit(train_Data, epochs= 20 , validation_data=Val_Data)
    
    # Model saving
    model.save(savepath+"/model.keras")
    
    
    
    
# Model Loading  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

def LoadModel(loadpath):
    model = tf.keras.models.load_model(loadpath+"/model.keras")
    
    return model
  
    
    
    
    
# Main Part  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>   
    
def train_main():
    
    dataset_path = 'D:/04_Personal_Files/Python/FaceDetection-Criminal/Images/Train/'
    imageSize = (128,128)
    batchSize = 5
    savepath = "Model"

    train_Data, Val_Data =  DataSplitting(dataset_path , imageSize , batchSize)
    
    classesCount = VisualizeData(train_Data)
    
    trainData, ValidationData = Datapreprocessing(train_Data , Val_Data)
    
    modelTraining(classesCount, trainData, ValidationData, savepath)