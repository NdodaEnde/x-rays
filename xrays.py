#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 12:24:14 2020

@author: luzuko
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from keras.models import Model
from keras.applications.densenet import DenseNet121
from keras.layers import Dense, GlobalAvgPool2D
from keras.preprocessing.image import ImageDataGenerator
from keras import backend as K
from sklearn.model_selection import train_test_split
import util

# load dataset
df = pd.read_csv('sample.csv')
dataframe = pd.read_csv('main_data.csv')
dataframe[:15000]


# EDA
df.info()
df.head(5)
main_df, test_df = train_test_split(df, test_size = 0.15, random_state = 43)
main_df.info()
test_df.info()
train_df, valid_df = train_test_split(main_df, test_size = 0.2, random_state = 43)
train_df.info()
valid_df.info()

# Visualization
diseases = train_df.sum().drop(['Image', 'PatientId'])
print(diseases)
plt.figure(figsize = (15, 4))
sns.barplot(diseases.values, diseases.index, palette = 'deep')
plt.title('Diseases Distribution')
plt.xlabel('No. of Patients')
plt.ylabel('Diseases')
'''labels = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion', 
          'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule', 
          'Pleural_Thickening', 'Pneumonia', 'Pneumothorax']'''
labels = list(diseases.index)
print(labels)

# Displaying random x-rays from our dataset
images = train_df['Image'].values
random_images = [np.random.choice(images) for i in range(9)]
img_dir = 'IMAGE_DIR'
plt.title('Random Images')
for i in range(9):
    plt.subplot(3, 3, i + 1)
    img = plt.imread(os.path.join(img_dir, random_images[i]))
    plt.imshow(img, cmap = 'gray')
    plt.axis('off')
plt.tight_layout()

# data leakage
def data_leakage(df1, df2, patient_col):
    df1_unique_patients = set(df1[patient_col].values)
    df2_unique_patients = set(df2[patient_col].values)
    patient_overlap = list(df1_unique_patients.intersection(df2_unique_patients))
    num_overlap = len(patient_overlap)
    leakage = num_overlap > 0
    train_overlap_idxs = []
    valid_overlap_idxs = []
    for i in range(num_overlap):
        train_overlap_idxs.extend(df1.index[df1[patient_col] == patient_overlap[i]].tolist())
        valid_overlap_idxs.extend(df2.index[df2[patient_col] == patient_overlap[i]].tolist())
    print(f'overlapping rows in train data: {len(train_overlap_idxs)}')
    print(f'overlapping rows in validation data: {len(valid_overlap_idxs)}')
    df2.drop(valid_overlap_idxs, inplace = True)
    df2_unique_patients = set(df2[patient_col].values)
    patient_overlap = list(df1_unique_patients.intersection(df2_unique_patients))
    num_overlap = len(patient_overlap)
    leakage = num_overlap > 0
    return leakage
print(f'leakage between train and valid data: {data_leakage(train_df,valid_df, "PatientId")}')        
print(f'leakage between valid and test data: {data_leakage(valid_df,test_df, "PatientId")}')           


# Image Processing
def get_train_generator(df, image_dir, x_col, y_col):
    datagen = ImageDataGenerator(samplewise_center = True, 
                                 samplewise_std_normalization = True)
    train_gen = datagen.flow_from_dataframe(dataframe = df, 
                                            directory = image_dir, 
                                            x_col = x_col, 
                                            y_col = y_col, 
                                            class_mode = 'raw', 
                                            batch_size = 8,
                                            shuffle = True,
                                            seed = 1, 
                                            target_size = (320, 320))
    return train_gen

def get_valid_and_test_generators(valid_df, test_df, train_df, image_dir, x_col, y_col, sample_size=100):
    train_datagen = ImageDataGenerator().flow_from_dataframe(dataframe = train_df, 
                                                             directory = IMAGE_DIR,
                                                             x_col = 'Image',
                                                             y_col = labels,
                                                             class_mode = 'raw',
                                                             batch_size = sample_size,
                                                             shuffle = True,
                                                             target_size = (320, 320))
    # get data sample
    batch = train_datagen.next()
    data_sample = batch[0]
    
    # use sample to fit mean and std for test set generator
    image_generator = ImageDataGenerator(featurewise_center = True,
                                         featurewise_std_normalization = True)
    
    # fit generator to sample from training data
    image_generator.fit(data_sample)
    
    # get test generator
    valid_generator = image_generator.flow_from_dataframe(dataframe = valid_df, 
                                                          directory = image_dir,
                                                          x_col = x_col,
                                                          y_col = y_col,
                                                          class_mode = 'raw',
                                                          batch_size = 8,
                                                          seed = 1,
                                                          shuffle = False,
                                                          target_size = (320, 320))
    
    test_generator = image_generator.flow_from_dataframe(dataframe = test_df, 
                                                         directory =  image_dir,
                                                         x_col = x_col,
                                                         y_col = y_col,
                                                         class_mode = 'raw',
                                                         batch_size = 8,
                                                         shuffle = False,
                                                         seed = 1,
                                                         target_size = (320, 320))
    return valid_generator, test_generator

IMAGE_DIR = 'IMAGE_DIR'
train_generator = get_train_generator(train_df, IMAGE_DIR, 'Image', labels)
valid_generator, test_generator = get_valid_and_test_generators(valid_df, test_df, train_df, IMAGE_DIR, 'Image', labels)
        
x, y = train_generator.__getitem__(0)
plt.imshow(x[0])        

# Computing Class Frequencies
def compute_class_freqs(labels):
    """
    Compute positive and negative frequences for each class.
    """
    N = labels.shape[0]
    positive_frequencies = np.sum(labels == 1, axis = 0) / N
    negative_frequencies = np.sum(labels == 0, axis = 0) / N
    return positive_frequencies, negative_frequencies

pos_freq, neg_freq = compute_class_freqs(train_generator.labels)       
pos_freq

pos_weights = neg_freq
neg_weights = pos_freq

def get_weighted_loss(pos_weights, neg_weights, epsilon=1e-7):
    """
    Return weighted loss function given negative weights and positive weights.
    """
    
    def weighted_loss(y_true, y_pred):
        """
        Return weighted loss value.
        """
        
        # initialize loss to zero
        loss = 0.0
        for i in range(len(pos_weights)):
            loss += K.mean(-(pos_weights[i] * y_true[:, i] * K.log(y_pred[:, i] + epsilon) + 
                             neg_weights[i] * (1 - y_true[:, i]) * K.log((1 - y_pred[:, i]) + epsilon)))
        return loss
    return weighted_loss

# BiT pre-trained model





# Pre-trained model
base_model = DenseNet121(weights = 'densenet.hdf5', include_top = False) # you can use 'imagenet' weights as well, but because we've already trained the model i thought its better to use pretrained weights
x = base_model.output
x = GlobalAvgPool2D()(x)
predictions = Dense(len(labels), activation = 'sigmoid')(x)
model = Model(inputs = base_model.input, outputs = predictions)
model.compile(optimizer = 'adam', loss = get_weighted_loss(pos_weights, neg_weights))

model.load_weights('pretrained_model.h5')

# predictions and evaluation
pred_vals = model.predict_generator(test_generator, steps = len(test_generator))

auc_roc = util.get_roc_curve(labels, pred_vals, test_generator)


# Visualizing Learning with GradCAM
df = pd.read_csv('sample.csv')
IMAGE_DIR = 'IMAGE_DIR/'

# only show the labels with top 4 AUC
labels_to_show = np.take(labels, np.argsort(auc_roc)[::-1])[:4]

# Look at a few specific images
util.compute_gradcam(model, '00000001_000.png', IMAGE_DIR, df, labels, labels_to_show)

util.compute_gradcam(model, '00000001_001.png', IMAGE_DIR, df, labels, labels_to_show)

            
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        