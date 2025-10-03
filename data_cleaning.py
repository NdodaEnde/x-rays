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
from keras import backend as K
from keras.preprocessing.image import ImageDataGenerator

# load dataset
df.head(20)
df['Labels'] = df['Labels'].apply(lambda x:x.split('|'))
df.head(20)
exploded_df = df.explode('Labels')
exploded_df.head(20)
exploded_df['values'] = 1
pivoted_df = exploded_df.pivot(index = 'Image Index', columns = 'Labels', values = 'values')
train_df = pivoted_df.fillna(0)
train_df.reset_index(inplace = True)
train_df = train_df.rename(columns = {'Image Index': 'Image'})
train_df.columns

# EDA
diseases = train_df.sum().drop(['No Finding'])
print(diseases)
plt.figure(figsize = (15, 4))
sns.barplot(diseases.values, diseases.index, palette = 'deep')
plt.title('Diseases Distribution')
plt.xlabel('No of Patients')
plt.ylabel('Diseases')

import tensorflow_hub as hub
# Load model from TFHub into KerasLayer
model_url = "https://tfhub.dev/google/bit/m-r50x1/1"
module = hub.KerasLayer(model_url)

# random images
images = train_df.index.values
random_images = [np.random.choice(images) for i in range(9)]
img_dir = '/images/'
print('Display RAndom Images')
plt.figure(figsize = (20, 10))
for i in range(9):
    plt.subplot(3, 3, i  + 1)
    img = plt.imread(os.path.join(img_dir, random_images[i]))
    plt.imshow(img, cmap = 'gray')
    plt.axis('off')
plt.tight_layout()


ddf = pd.read_csv('train-small.csv')
ddf.head(20)



data = pd.read_csv('Data_Entry_2017_v2020.csv')
data.head(20)
data.columns

data = data.drop(['Follow-up #', 'Patient Age', 'Patient Gender', 'View Position', 'OriginalImage[Width','Height]', 'OriginalImagePixelSpacing[x', 'y]'] ,axis = 1)
print(data)

data['Finding Labels'] = data['Finding Labels'].apply(lambda x:x.split('|'))
exploded_df = data.explode('Finding Labels')
patient_id = exploded_df['Patient ID']
exploded_df['values'] = 1
pivoted_df = exploded_df.pivot(index = 'Image Index', columns = 'Finding Labels', values = 'values' )
train_df = pivoted_df.fillna(0)
train_df.reset_index(inplace = True)
train_df = train_df.rename(columns = {'Image Index': 'Image'})

import re
train_df['PatientId'] = train_df['Image'].str.extract('(\d{8})', expand = True)
train_df = train_df.drop('No Finding', axis = 1)
train_df.to_csv('main_data.csv', index = False)
train_df.head(20)

df = pd.read_csv('main_data.csv')
df_random = [np.random.choice(df['Image']) for i in range(20)]

df.head(20)

df['PatientId'].dtype

train_df = train_df.join(patient_id)






























































































