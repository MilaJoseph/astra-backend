import os
import shutil
import random

# ======== CHANGE THESE PATHS =========
SOURCE_REAL = r"C:\Users\LENOVO\Downloads\archive (1)\real_and_fake_face\training_real"
SOURCE_FAKE = r"C:\Users\LENOVO\Downloads\archive (1)\real_and_fake_face\training_fake"
DESTINATION = r"C:\Astra_Final\backend\dataset"
# =====================================
def split_images(source_folder, class_name):
    images = os.listdir(source_folder)
    random.shuffle(images)

    total = len(images)
    train_split = int(0.7 * total)
    val_split = int(0.85 * total)

    train_imgs = images[:train_split]
    val_imgs = images[train_split:val_split]
    test_imgs = images[val_split:]

    for img in train_imgs:
        shutil.copy(os.path.join(source_folder, img),
                    os.path.join(DESTINATION, "train", class_name, img))

    for img in val_imgs:
        shutil.copy(os.path.join(source_folder, img),
                    os.path.join(DESTINATION, "val", class_name, img))

    for img in test_imgs:
        shutil.copy(os.path.join(source_folder, img),
                    os.path.join(DESTINATION, "test", class_name, img))

# Run splitting
split_images(SOURCE_REAL, "real")
split_images(SOURCE_FAKE, "fake")

print("Dataset split completed successfully!")
