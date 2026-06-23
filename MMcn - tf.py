# %%自己真正的代码

#import keras

import tensorflow as tf
from tensorflow.keras.layers import Conv1D,Conv2D, Conv3D, MaxPool3D, Flatten, Dense, Reshape, MaxPool2D, MaxPool1D
from tensorflow.keras.layers import Dropout, Input, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
#from tensorflow.keras.utils import np_utils
from tensorflow.python.keras.utils.np_utils import to_categorical
from tensorflow.keras import layers
# %%
from sklearn.decomposition import PCA,KernelPCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from operator import truediv

from plotly.offline import init_notebook_mode

import numpy as np
np.set_printoptions(linewidth=500)  #取消换行
import scipy.io as sio
import os
import spectral
import time
#init_notebook_mode(connected=True)
#% matplotlib inline

# %%

## GLOBAL VARIABLES
dataset = 'WH2'
test_ratio = 5    # 测试集和训练集的比例oa=83
windowSize = 25#windowsize,为了统一，一般不修改
#print('运行原始3dcnn')
myepochs= 100  #his：训练的epochs
mybatch_size=256 #his：训练的batch_size,为了统一，一般不修改


output_units = 9 if (dataset == 'PU' or dataset == 'PC' or dataset == 'WH') else 16 ##分割训练样本集用
def loadData(name):
    data_path = os.path.join(os.getcwd( ), '../data')
    if name == 'IP':
        data = sio.loadmat(os.path.join(data_path, 'Indian_pines_corrected.mat'))['indian_pines_corrected']
        labels = sio.loadmat(os.path.join(data_path,'Indian_pines_gt.mat'))['indian_pines_gt']
    elif name == 'SA':
        data = sio.loadmat(os.path.join(data_path, 'Salinas_corrected.mat'))['salinas_corrected']
        labels = sio.loadmat(os.path.join(data_path, 'Salinas_gt.mat'))['salinas_gt']
    elif name == 'PU':
        data = sio.loadmat(os.path.join(data_path, 'PaviaU.mat'))['paviaU']
        labels = sio.loadmat(os.path.join(data_path, 'PaviaU_gt.mat'))['paviaU_gt']
    elif name == 'WH':
        data = sio.loadmat(os.path.join(data_path, 'WHU_Hi_LongKou.mat'))['WHU_Hi_LongKou']
        labels = sio.loadmat(os.path.join(data_path, 'WHU_Hi_LongKou_gt.mat'))['WHU_Hi_LongKou_gt']
    elif name == 'WH2':
        data = sio.loadmat(os.path.join(data_path, 'WHU_Hi_HanChuan.mat'))['WHU_Hi_HanChuan']
        labels = sio.loadmat(os.path.join(data_path, 'WHU_Hi_HanChuan_gt.mat'))['WHU_Hi_HanChuan_gt']
    return data, labels


# %%

def splitTrainTestSet(X, y, testRatio, randomState=345):
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=testRatio * output_units,
                                                        random_state=randomState, stratify=y)  # test_size=testRatio,
    return X_train, X_test, y_train, y_test


# %%

def applyPCA(X, numComponents=75):
    newX = np.reshape(X, (-1, X.shape[2]))   #数据变形2维
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))  #将数据变换回三维
    return newX, pca


# %%

def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX


# %%

def createImageCubes(X, y, windowSize=5, removeZeroLabels=True):
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]),dtype='float32')#修改为float32
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]),dtype='float32')   #修改为float32
    #patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]))#修改为float32
    #patchesLabels = np.zeros((X.shape[0] * X.shape[1]))   #修改为float32
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r - margin, c - margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels > 0, :, :, :]  #出错
        patchesLabels = patchesLabels[patchesLabels > 0]
        patchesLabels -= 1
    return patchesData, patchesLabels

#MemoryError: Unable to allocate 18.0 GiB for an array with shape (257530, 25, 25, 15) and data type float64
# %%

X, y = loadData(dataset)

# %%

X.shape, y.shape

# %%

K = X.shape[2]

# %%

K = 30 if (dataset == 'IP') else 15
X, pca = applyPCA(X, numComponents=K)

# %%

X, y = createImageCubes(X, y, windowSize=windowSize)

X.shape, y.shape

# %%

Xtrain, Xtest, ytrain, ytest = splitTrainTestSet(X, y, test_ratio)

Xtrain.shape, Xtest.shape, ytrain.shape, ytest.shape

# %% md

#** MOdel and traing **

# %%

Xtrain = Xtrain.reshape(-1, windowSize, windowSize, K, 1)
Xtrain.shape

# %%

ytrain = to_categorical(ytrain)
ytrain.shape

# %%

S = windowSize
L = K
#output_units = 9 if (dataset == 'PU' or dataset == 'PC' or dataset == 'WH') else 16
#print(output_units)   #输出数据类别
# %%

## input layer
## input layer
input_layer = Input((S, S, L, 1))

## convolutional layers
conv_layer1 = Conv3D(filters=8, kernel_size=(3, 3, 7), activation='relu')(input_layer)
conv_layer2 = Conv3D(filters=16, kernel_size=(3, 3, 5), activation='relu')(conv_layer1)
#conv_layer3 = Conv3D(filters=32, kernel_size=(3, 3, 3), activation='relu')(conv_layer2)
#print(conv_layer3._keras_shape)
#print(conv_layer2.shape)
#(None, 19, 19, 18, 32)
#conv3d_shape = conv_layer3._keras_shape
conv3d_shape = conv_layer2.shape
conv_layer3 = Reshape((conv3d_shape[1], conv3d_shape[2], conv3d_shape[3]*conv3d_shape[4]))(conv_layer2)
conv_layer4 = Conv2D(filters=32, kernel_size=(3,3), activation='relu')(conv_layer3)
#以下为多尺度信息

conv_layer42 =MaxPool2D(pool_size=(3,3), strides=(1,1), padding='valid')(conv_layer4)
conv_layer4_2 = Conv2D(filters=32, kernel_size=(5,5), activation='relu')(conv_layer3)
conv_layer4=layers.add([conv_layer42,conv_layer4_2])



#print(conv_layer3.shape)
#print(conv_layer4.shape)
#(None, 19, 19, 576)(None, 17, 17, 64)
conv2d_shape=conv_layer4.shape



conv_layer5 = Reshape((conv2d_shape[1], conv2d_shape[2]*conv2d_shape[3]))(conv_layer4)
conv_layer6 = Conv1D(filters=64, kernel_size=(3), activation='relu')(conv_layer5)###源为filter=64
conv_layer62 =MaxPool1D(pool_size=3, strides=1, padding='valid')(conv_layer6)
conv_layer6_2 = Conv1D(filters=64, kernel_size=(5), activation='relu')(conv_layer5)###源为filter=64
conv_layer6=layers.add([conv_layer62,conv_layer6_2])



flatten_layer = Flatten()(conv_layer6)

## fully connected layers
dense_layer1 = Dense(units=256, activation='relu')(flatten_layer)
dense_layer1 = Dropout(0.4)(dense_layer1)
dense_layer2 = Dense(units=128, activation='relu')(dense_layer1)
dense_layer2 = Dropout(0.4)(dense_layer2)
output_layer = Dense(units=output_units, activation='softmax')(dense_layer2)


# In[１７]:
# define the model with input layer and output layer
model = Model(inputs=input_layer, outputs=output_layer)

# In[１８]:
model.summary()


# %%

adam = Adam(lr=0.001, decay=1e-06)  #The `lr` argument is deprecated, use `learning_rate` instead.
model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])

# %%

# checkpoint
filepath = "best-model.hdf5"
checkpoint = ModelCheckpoint(filepath, monitor='accuracy', verbose=1, save_best_only=True, mode='max')
callbacks_list = [checkpoint]

# %%
start =time.time()
history = model.fit(x=Xtrain, y=ytrain, batch_size=mybatch_size, epochs=myepochs, callbacks=callbacks_list)
end =time.time()
print('Running time: %s Seconds'%(end-start))
# %% md

#** VALIDATION **

# %%

# load best weights
model.load_weights("best-model.hdf5")
model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])

# %%

Xtest = Xtest.reshape(-1, windowSize, windowSize, K, 1)
Xtest.shape

# %%

ytest = to_categorical(ytest)
ytest.shape

# %%
start1 =time.time()
Y_pred_test = model.predict(Xtest)
#MemoryError: Unable to allocate 5.00 GiB for an array with shape (143180, 25, 25, 15, 1) and data type float32
end1 =time.time()
print('test time: %s Seconds'%(end1-start1))

y_pred_test = np.argmax(Y_pred_test, axis=1)

classification = classification_report(np.argmax(ytest, axis=1), y_pred_test)
print(classification)


# %%

def AA_andEachClassAccuracy(confusion_matrix):
    counter = confusion_matrix.shape[0]
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc


# %%

def reports(X_test, y_test, name):
    # start = time.time()
    Y_pred = model.predict(X_test)
    y_pred = np.argmax(Y_pred, axis=1)
    # end = time.time()
    # print(end - start)
    if name == 'IP':
        target_names = ['Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn'
            , 'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed',
                        'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
                        'Soybean-clean', 'Wheat', 'Woods', 'Buildings-Grass-Trees-Drives',
                        'Stone-Steel-Towers']
    elif name == 'SA':
        target_names = ['Brocoli_green_weeds_1', 'Brocoli_green_weeds_2', 'Fallow', 'Fallow_rough_plow',
                        'Fallow_smooth',
                        'Stubble', 'Celery', 'Grapes_untrained', 'Soil_vinyard_develop', 'Corn_senesced_green_weeds',
                        'Lettuce_romaine_4wk', 'Lettuce_romaine_5wk', 'Lettuce_romaine_6wk', 'Lettuce_romaine_7wk',
                        'Vinyard_untrained', 'Vinyard_vertical_trellis']
    elif name == 'PU':
        target_names = ['Asphalt', 'Meadows', 'Gravel', 'Trees', 'Painted metal sheets', 'Bare Soil', 'Bitumen',
                        'Self-Blocking Bricks', 'Shadows']
    elif name == 'WH2':
        target_names = ['Strawberry','Cowpea','Soybean','Sorghum','Water spinach','Watermelon','Greens','Trees','Grass','Red roof','Gray roof','Plastic','Bare soil','Road','Bright object','Water']

    classification = classification_report(np.argmax(y_test, axis=1), y_pred, target_names=target_names)
    oa = accuracy_score(np.argmax(y_test, axis=1), y_pred)
    confusion = confusion_matrix(np.argmax(y_test, axis=1), y_pred, normalize='true') #normalize='ture'归一化
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(np.argmax(y_test, axis=1), y_pred)
    score = model.evaluate(X_test, y_test, batch_size=32)
    Test_Loss = score[0] * 100
    Test_accuracy = score[1] * 100

    return classification, confusion, Test_Loss, Test_accuracy, oa * 100, each_acc * 100, aa * 100, kappa * 100


# %%

classification, confusion, Test_loss, Test_accuracy, oa, each_acc, aa, kappa = reports(Xtest, ytest, dataset)

print('\n',"each_acc:",'\n',each_acc,'\n',"oa:",oa, '\n',"aa:",aa,'\n',"kappa",kappa,'\n',"confusion:",'\n',confusion,)
classification = str(classification)
confusion = str(confusion)
file_name = "classification_report.txt"

with open(file_name, 'w') as x_file:
    x_file.write('{} Test loss (%)'.format(Test_loss))
    x_file.write('\n')
    x_file.write('{} Test accuracy (%)'.format(Test_accuracy))
    x_file.write('\n')
    x_file.write('\n')
    x_file.write('{} Kappa accuracy (%)'.format(kappa))
    x_file.write('\n')
    x_file.write('{} Overall accuracy (%)'.format(oa))
    x_file.write('\n')
    x_file.write('{} Average accuracy (%)'.format(aa))
    x_file.write('\n')
    x_file.write('{} each accuracy (%)'.format(each_acc))
    x_file.write('Running time'.format(end - start))
    x_file.write('\n')
    x_file.write('Test time'.format(end1 - start1))
    x_file.write('\n')
    x_file.write('\n')
    x_file.write('{}'.format(classification))
    x_file.write('\n')
    x_file.write('{}'.format(confusion))


# %%

def Patch(data, height_index, width_index):
    height_slice = slice(height_index, height_index + PATCH_SIZE)
    width_slice = slice(width_index, width_index + PATCH_SIZE)
    patch = data[height_slice, width_slice, :]

    return patch


# %%

# load the original image
X, y = loadData(dataset)

# %%

height = y.shape[0]
width = y.shape[1]
PATCH_SIZE = windowSize
numComponents = K

# %%

X, pca = applyPCA(X, numComponents=numComponents)

# %%

X = padWithZeros(X, PATCH_SIZE // 2)

# %%

# calculate the predicted image
outputs = np.zeros((height, width))
for i in range(height):
    for j in range(width):
        target = int(y[i, j])
        if target == 0:
            continue
        else:
            image_patch = Patch(X, i, j)
            X_test_image = image_patch.reshape(1, image_patch.shape[0], image_patch.shape[1], image_patch.shape[2],
                                               1).astype('float32')
            prediction = (model.predict(X_test_image))
            prediction = np.argmax(prediction, axis=1)
            outputs[i][j] = prediction + 1

# %%

ground_truth = spectral.imshow(classes=y, figsize=(7, 7))

# %%

predict_image = spectral.imshow(classes=outputs.astype(int), figsize=(7, 7))


spectral.save_rgb("predictions_20.jpg", outputs.astype(int), colors=spectral.spy_colors)

# %%







# using plot_model module to save the model figure
from tensorflow.keras.utils import plot_model
plot_model(model, to_file='LJX_model.png', show_shapes=True)
#print(history.history.keys())

# show the model figure
import matplotlib.pyplot as plt
#get_ipython().run_line_magic('matplotlib', 'inline')
model_img = plt.imread('LJX_model.png')
#plt.imshow(model_img, shape=(10, 10))   ##AttributeError: 'AxesImage' object has no property 'shape'
plt.imshow(model_img)
plt.show()



from matplotlib import rcParams
config = {
    "font.family":'serif',
    "font.size": 10.5,
    "mathtext.fontset":'stix',
    "font.serif": ['SimSun'],
}
rcParams.update(config)
# In[10]:

print("H.histroy keys：", history.history.keys())

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
fname = "simsun.ttf"
myfont = FontProperties(fname=fname)

plt.figure(figsize=(7*50./127,5.35*50./127)) # 图像尺寸7x6cm
# summarize history for accuracy
plt.plot(history.history['accuracy'])
#plt.plot(history.history['val_accuracy'])
plt.title('总体分类精度',fontproperties=myfont,fontsize=10)
plt.ylabel('总体分类精度',fontproperties=myfont,fontsize=10)
plt.xlabel('迭代次数',fontproperties=myfont,fontsize=10)
plt.yticks(fontproperties = 'Times New Roman')
plt.xticks(fontproperties = 'Times New Roman')
plt.grid(True)
plt.tight_layout()
#plt.legend(['train', 'test'], loc='upper left')
plt.savefig("LJX_model_accuracy.png")
plt.savefig("LJX_model_accuracy.svg")
plt.show()

plt.figure(figsize=(7*50./127,5.35*50./127)) # 图像尺寸7x6cm
# summarize history for loss
plt.plot(history.history['loss'])
#plt.plot(history.history['val_loss'])
plt.title(u'网络损失',fontproperties=myfont,fontsize=10)
plt.ylabel(u'网络损失',fontproperties=myfont,fontsize=10)
plt.xlabel(u'迭代次数',fontproperties=myfont,fontsize=10)
plt.yticks(fontproperties = 'Times New Roman')
plt.xticks(fontproperties = 'Times New Roman')
plt.grid(True)
plt.tight_layout()
#plt.legend(['train', 'test'], loc='upper left')
plt.savefig("lLJX_model_loss.png")
plt.savefig("lLJX_model_loss.svg")
plt.show()

print('AC',history.history['accuracy'])
print('LOSS',history.history['loss'])








'''
plt.figure(figsize=(7*50./127,5.35*50./127)) # 图像尺寸7x6cm
# summarize history for accuracy
plt.plot(history.history['accuracy'])
#plt.plot(history.history['val_accuracy'])
plt.title('总体分类精度',fontproperties=myfont,fontsize=10.5)
plt.ylabel('总体分类精度',fontproperties=myfont,fontsize=10.5)
plt.xlabel('迭代次数',fontproperties=myfont,fontsize=10.5)
plt.yticks(fontproperties = 'Times New Roman', size = 10.5)
plt.xticks(fontproperties = 'Times New Roman', size = 10.5)
plt.grid(True)
plt.tight_layout()
#plt.legend(['train', 'test'], loc='upper left')
plt.savefig("LJX_model_accuracy.png")
plt.savefig("LJX_model_accuracy.svg")
plt.show()

plt.figure(figsize=(7*50./127,5.35*50./127)) # 图像尺寸7x6cm
# summarize history for loss
plt.plot(history.history['loss'])
#plt.plot(history.history['val_loss'])
plt.title(u'网络损失',fontproperties=myfont,fontsize=10.5)
plt.ylabel(u'网络损失',fontproperties=myfont,fontsize=10.5)
plt.xlabel(u'迭代次数',fontproperties=myfont,fontsize=10.5)
plt.yticks(fontproperties = 'Times New Roman', size = 10.5)
plt.xticks(fontproperties = 'Times New Roman', size = 10.5)
plt.grid(True)
plt.tight_layout()
#plt.legend(['train', 'test'], loc='upper left')
plt.savefig("lLJX_model_loss.png")
plt.savefig("lLJX_model_loss.svg")
plt.show()

print('AC',history.history['accuracy'])
print('LOSS',history.history['loss'])

'''