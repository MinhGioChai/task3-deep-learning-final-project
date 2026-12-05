# Prepare the IIIT5K word images for Task 3 and save them as one .npz file
import io
from numpy import asarray, savez_compressed
from pandas import read_parquet
from PIL import Image

img_height = 32
img_width = 128


def load_split(filename):
    df = read_parquet(filename)
    images, texts = [], []
    for i in range(len(df)):
        # 1. Decode the image, make it grayscale and resize it to 32 x 128
        img = Image.open(io.BytesIO(df['image'][i]['bytes'])).convert('L')
        img = img.resize((img_width, img_height))
        images.append(asarray(img))

        # 2. Use upper case labels only (the test set is all upper case)
        texts.append(df['text'][i].upper())
    return asarray(images), asarray(texts)


# 3. Load the train and test sets
#    (train_numbers / test_numbers are only copies of some train / test images, so we skip them)
X_train, y_train = load_split('./data/train-00000-of-00001.parquet')
X_test, y_test = load_split('./data/test-00000-of-00001.parquet')

print("X_train:", X_train.shape, " y_train:", y_train.shape)
print("X_test:", X_test.shape, " y_test:", y_test.shape)
print("Examples:", y_train[:10])

# 4. Save everything in one file
savez_compressed('./data/iiit5k_32x128.npz', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
print("Saved to ./data/iiit5k_32x128.npz")
