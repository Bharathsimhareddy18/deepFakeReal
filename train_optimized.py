import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
import time

# Enable mixed precision for faster training
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Paths
BASE_DIR = os.path.join(os.getcwd(), 'Dataset')
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VAL_DIR = os.path.join(BASE_DIR, 'validation')
MODEL_PATH = os.path.join(os.getcwd(), 'models', 'deepfake_classifier.h5')

# OPTIMIZED Hyperparameters for speed
IMG_SIZE = (128, 128)  # Reduced from 256x256 - 4x faster
BATCH_SIZE = 64        # Increased from 32 - better GPU utilization
EPOCHS = 10
LEARNING_RATE = 2e-4   # Slightly higher learning rate

# Configure GPU memory growth (prevents memory allocation errors)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU detected: {len(gpus)} device(s)")
    except RuntimeError as e:
        print(f"⚠️  GPU config error: {e}")
else:
    print("⚠️  No GPU detected - training will be slow")

# OPTIMIZED Data generators with reduced augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,          # Removed rotation and zoom for speed
    validation_split=0.1           # Use part of train as validation if needed
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Data generators with optimizations
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, 
    target_size=IMG_SIZE, 
    batch_size=BATCH_SIZE, 
    class_mode='binary',
    shuffle=True,
    seed=42
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR, 
    target_size=IMG_SIZE, 
    batch_size=BATCH_SIZE, 
    class_mode='binary',
    shuffle=False,
    seed=42
)

# OPTIMIZED Model architecture - lighter and faster
def create_optimized_model():
    model = Sequential([
        # First block - smaller filters
        Conv2D(32, (3,3), activation='relu', input_shape=(*IMG_SIZE, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Second block
        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Third block
        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Use GlobalAveragePooling instead of Flatten for fewer parameters
        GlobalAveragePooling2D(),

        # Smaller dense layer
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid', dtype='float32')  # Mixed precision fix
    ])
    return model

model = create_optimized_model()

# Compile with optimized settings
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Print model summary
model.summary()

# CALLBACKS for faster convergence and automatic stopping
callbacks = [
    # Reduce learning rate when loss plateaus
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    # Stop early if no improvement
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        verbose=1,
        restore_best_weights=True
    ),

    # Save best model during training
    ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

print("🚀 Starting optimized training...")
print(f"📊 Training images: ~{train_gen.n}")
print(f"📊 Validation images: ~{val_gen.n}")
print(f"⚙️  Batch size: {BATCH_SIZE}")
print(f"🖼️  Image size: {IMG_SIZE}")
print("=" * 50)

# Calculate steps per epoch for better control
steps_per_epoch = train_gen.n // BATCH_SIZE
validation_steps = val_gen.n // BATCH_SIZE

print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

# Train with timing
start_time = time.time()

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    callbacks=callbacks,
    verbose=1
)

end_time = time.time()
training_time = end_time - start_time

print(f"\n✅ Training completed!")
print(f"⏱️  Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
print(f"⏱️  Average time per epoch: {training_time/len(history.history['loss']):.2f} seconds")

# Save final model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
model.save(MODEL_PATH)
print(f"💾 Model saved to {MODEL_PATH}")

# Print final accuracy
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
print(f"🎯 Final training accuracy: {final_train_acc:.4f}")
print(f"🎯 Final validation accuracy: {final_val_acc:.4f}")
