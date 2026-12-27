import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, BatchNormalization, Dropout
import matplotlib.pyplot as plt
import os

train_dir = 'train'
validation_dir = 'test'

# Check if folders exist
if not os.path.exists(train_dir) or not os.path.exists(validation_dir):
    print(f"Error: Could not find '{train_dir}' or '{validation_dir}' folders.")
    print("Please ensure you have unzipped the 'salader/dogs-vs-cats' dataset in this directory.")
    exit()

# Load datasets using modern Keras 3 utilities
train_ds = tf.keras.utils.image_dataset_from_directory(
    directory = train_dir,
    labels='inferred',
    label_mode = 'int',
    batch_size=32,
    image_size=(256,256)
)

validation_ds = tf.keras.utils.image_dataset_from_directory(
    directory = validation_dir,
    labels='inferred',
    label_mode = 'int',
    batch_size=32,
    image_size=(256,256)
)

train_ds = train_ds.take(60) # 60 batches * 32 images = 1920 images
validation_ds = validation_ds.take(20) # 20 batches * 32 images = 640 images

# Normalize pixel values from [0-255] to [0-1]
def process(image, label):
    image = tf.cast(image/255.0, tf.float32)
    return image, label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

# Prefetching to improve speed
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
validation_ds = validation_ds.prefetch(tf.data.AUTOTUNE)

# Create CNN model Architecture
model = Sequential()
model.add(Conv2D(32, kernel_size=(3,3), padding='valid', activation='relu', input_shape=(256,256,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2), strides=2, padding='valid'))

model.add(Conv2D(64, kernel_size=(3,3), padding='valid', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2), strides=2, padding='valid'))

model.add(Conv2D(128, kernel_size=(3,3), padding='valid', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2), strides=2, padding='valid'))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Starting training on the machine.")
# Training for 5 epochs for faster testing
history = model.fit(train_ds, epochs=5, validation_data=validation_ds)

# Save the model
model.save('model.h5')
print("\nSuccess! Model saved as 'model.h5'. Now copy it to the 'backend' folder.")



