# =============================================================
# Copy-Move / Doctored Image Detection using ELA + VGG16
# PyCharm-ready version — Local dataset path
# =============================================================

# -----------------------------
# 1️⃣ Imports
# -----------------------------
import os
import random
import shutil
from PIL import Image, ImageEnhance, ImageChops
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras import models, layers, optimizers, callbacks
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score

# reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# 2️⃣ Your Local Dataset Path
# -----------------------------
DATASET_ROOT = r"C:\Users\Shenuu\PycharmProjects\Forgery_Detection1\CASIA 2.O data set\CASIA2"

# Exact subfolder names
AU_SRC = os.path.join(DATASET_ROOT, "Au")   # authentic images
TP_SRC = os.path.join(DATASET_ROOT, "Tp")   # tampered images

print("Authentic folder:", AU_SRC)
print("Tampered folder:", TP_SRC)

# Check folder existence
if not os.path.exists(AU_SRC):
    raise FileNotFoundError(f"Authentic folder not found! Check path: {AU_SRC}")
if not os.path.exists(TP_SRC):
    raise FileNotFoundError(f"Tampered folder not found! Check path: {TP_SRC}")

# -----------------------------
# 3️⃣ Working folders (ELA output)
# -----------------------------
WORK_ROOT = r"C:\Users\Shenuu\PycharmProjects\Forgery_Detection1\WORK"

ALL_REALS = os.path.join(WORK_ROOT, "all_reals")
ALL_DOCS = os.path.join(WORK_ROOT, "all_docs")
ELA_ROOT = os.path.join(WORK_ROOT, "ela_images")

# Clean previous runs
for p in (ALL_REALS, ALL_DOCS, ELA_ROOT):
    if os.path.exists(p):
        shutil.rmtree(p)

os.makedirs(ALL_REALS, exist_ok=True)
os.makedirs(ALL_DOCS, exist_ok=True)

# -----------------------------
# 4️⃣ ELA conversion functions
# -----------------------------
def image_to_ela(path, quality, resave_path):
    try:
        image = Image.open(path).convert('RGB')
        temp_path = os.path.join(WORK_ROOT, 'temp_ela.jpg')
        image.save(temp_path, 'JPEG', quality=quality)
        resaved = Image.open(temp_path).convert('RGB')
        ela_image = ImageChops.difference(image, resaved)
        extrema = ela_image.getextrema()
        max_diff = max([e[1] for e in extrema])
        scale = 255.0 / max(1, max_diff)
        ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

        os.makedirs(resave_path, exist_ok=True)
        out_path = os.path.join(resave_path, os.path.basename(path).rsplit('.', 1)[0] + '.jpg')
        ela_image.save(out_path, 'JPEG')
        return True
    except Exception as e:
        print(f"[ELA ERROR] {path} -> {e}")
        return False


def preprocess_data(src_folder, dest_folder, quality=90):
    files = [f for f in os.listdir(src_folder) if f.lower().endswith(('jpg', 'jpeg', 'png'))]
    count = 0
    for f in files:
        if image_to_ela(os.path.join(src_folder, f), quality, dest_folder):
            count += 1
    print(f"Processed {count} images from {src_folder} -> {dest_folder}")


# Convert images
preprocess_data(AU_SRC, ALL_REALS, quality=90)
preprocess_data(TP_SRC, ALL_DOCS, quality=90)
print("ELA images ready.")

# -----------------------------
# 5️⃣ Train/Validation Split
# -----------------------------
TRAIN_RATIO = 0.8
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 25

def make_split(src_dir, dest_root, label_name, ratio=TRAIN_RATIO):
    files = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
    random.shuffle(files)
    n_train = int(len(files) * ratio)
    train_files, val_files = files[:n_train], files[n_train:]

    train_path = os.path.join(dest_root, 'train', label_name)
    val_path = os.path.join(dest_root, 'Val', label_name)
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)

    for f in train_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(train_path, f))
    for f in val_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(val_path, f))

    print(f"{label_name}: {len(train_files)} train | {len(val_files)} val")


make_split(ALL_REALS, ELA_ROOT, 'Real')
make_split(ALL_DOCS, ELA_ROOT, 'Doctored')

# -----------------------------
# 6️⃣ Image Generators
# -----------------------------
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True,
    width_shift_range=0.05,
    height_shift_range=0.05
)
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_gen.flow_from_directory(
    os.path.join(ELA_ROOT, 'train'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True,
    seed=SEED
)

val_data = val_gen.flow_from_directory(
    os.path.join(ELA_ROOT, 'Val'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Classes:", train_data.class_indices)

# -----------------------------
# 7️⃣ Class Weights
# -----------------------------
class_weights = None
if len(np.unique(train_data.classes)) > 1:
    w = compute_class_weight('balanced', classes=np.unique(train_data.classes), y=train_data.classes)
    class_weights = dict(enumerate(w))
    print("Class weights:", class_weights)

# -----------------------------
# 8️⃣ VGG16 Model
# -----------------------------
base = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
for layer in base.layers[:-4]:
    layer.trainable = False
for layer in base.layers[-4:]:
    layer.trainable = True

x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.5)(x)
out = layers.Dense(1, activation='sigmoid')(x)

model = models.Model(inputs=base.input, outputs=out)
model.compile(optimizer=optimizers.Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------------
# 9️⃣ Callbacks
# -----------------------------
ckpt = os.path.join(WORK_ROOT, "best_vgg16_ela.h5")

cb = [
    callbacks.ModelCheckpoint(ckpt, monitor='val_accuracy', save_best_only=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
]

# -----------------------------
# 🔟 Train
# -----------------------------
steps_train = train_data.samples // BATCH_SIZE
steps_val = val_data.samples // BATCH_SIZE

history = model.fit(
    train_data,
    steps_per_epoch=steps_train,
    epochs=EPOCHS,
    validation_data=val_data,
    validation_steps=steps_val,
    class_weight=class_weights,
    callbacks=cb
)

# -----------------------------
# 11️⃣ Evaluation
# -----------------------------
model.load_weights(ckpt)

val_data.reset()
pred_probs = model.predict(val_data, steps=steps_val + 1, verbose=1)
pred_labels = (pred_probs.ravel()[:val_data.samples] > 0.5).astype(int)
true_labels = val_data.classes

acc = accuracy_score(true_labels, pred_labels)
prec = precision_score(true_labels, pred_labels)
rec = recall_score(true_labels, pred_labels)
f1 = f1_score(true_labels, pred_labels)

print(f"\nValidation Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

cm = confusion_matrix(true_labels, pred_labels)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(val_data.class_indices.keys())).plot(cmap='Blues')
plt.show()
