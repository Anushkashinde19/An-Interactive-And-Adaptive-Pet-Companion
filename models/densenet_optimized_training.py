import os
import math
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import mixed_precision

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Enable mixed precision for memory optimization
mixed_precision.set_global_policy('mixed_float16')

# Optimized settings for Colab Free
img_rows, img_cols = 160, 160  # Reduced from 224x224 to save memory
batch_size = 8  # Reduced from 16 to prevent OOM

# Number of classes (happy, angry, sad, relax)
num_classes = 4

# GPU memory management
def setup_gpu():
    """Configure GPU for memory growth"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("GPU memory growth enabled")
        except RuntimeError as e:
            print(f"GPU setup error: {e}")
    else:
        print("No GPU found, using CPU")

# Call GPU setup
setup_gpu()

def create_densenet_model(input_shape, num_classes):
    """Creates an optimized DenseNet121 model for emotion classification"""
    # Load DenseNet121 with pre-trained ImageNet weights
    base_model = DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze base model layers for initial training
    for layer in base_model.layers:
        layer.trainable = False

    # Add optimized custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)  # Reduced dropout slightly
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    # Important: Use float32 for final layer to avoid mixed precision issues
    predictions = Dense(num_classes, activation='softmax', dtype='float32')(x)

    # Create the final model
    model = Model(inputs=base_model.input, outputs=predictions)

    return model, base_model

# Create the model
model, base_model = create_densenet_model((img_rows, img_cols, 3), num_classes)

# Print model summary with trainable parameter count
print("="*50)
print("MODEL SUMMARY")
print("="*50)
print(f"Total parameters: {model.count_params():,}")
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
print(f"Trainable parameters: {trainable_params:,}")
print("="*50)

# Dataset paths
base_path = "/content/drive/MyDrive/dataset"
train_data_dir = os.path.join(base_path, "train")
test_data_dir = os.path.join(base_path, "test")

# Enhanced data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,  # Reduced slightly for stability
    width_shift_range=0.15,  # Reduced slightly
    height_shift_range=0.15,  # Reduced slightly
    shear_range=0.1,  # Reduced for better training
    zoom_range=0.1,  # Reduced for stability
    horizontal_flip=True,
    fill_mode='nearest',
    brightness_range=[0.9, 1.1]  # Reduced range for stability
)

# Only rescale for validation/test images
test_datagen = ImageDataGenerator(rescale=1./255)

# Load training images with optimized settings
train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=(img_rows, img_cols),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=True
)

# Load test images
test_generator = test_datagen.flow_from_directory(
    test_data_dir,
    target_size=(img_rows, img_cols),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# Create directories for outputs if they don't exist
os.makedirs(os.path.join(base_path, 'models'), exist_ok=True)
os.makedirs(os.path.join(base_path, 'plots'), exist_ok=True)

# Calculate steps
nb_train_samples = train_generator.samples
nb_test_samples = test_generator.samples
steps_per_epoch = math.ceil(nb_train_samples / batch_size)
validation_steps = math.ceil(nb_test_samples / batch_size)

print(f"Training samples: {nb_train_samples}")
print(f"Test samples: {nb_test_samples}")
print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

# Enhanced callbacks with better monitoring
def get_callbacks(phase_name):
    return [
        ModelCheckpoint(
            os.path.join(base_path, 'models', f'emotion_densenet121_{phase_name}.h5'),
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1,
            save_weights_only=False
        ),
        EarlyStopping(
            monitor='val_accuracy',
            min_delta=0.001,
            patience=7,  # Reduced patience for faster convergence
            verbose=1,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy',
            patience=3,  # Reduced patience
            verbose=1,
            factor=0.5,
            min_lr=1e-7  # Lower minimum learning rate
        )
    ]

# PHASE 1: Train only the classifier head
print("\n" + "="*50)
print("PHASE 1: Training only the classifier head")
print("="*50)

# Ensure all base model layers are frozen
for layer in base_model.layers:
    layer.trainable = False

# Compile with higher learning rate for phase 1
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=1e-3),  # Increased from 1e-4
    metrics=['accuracy']
)

# Show trainable parameters
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
print(f"Phase 1 - Trainable parameters: {trainable_params:,}")

epochs_phase1 = 25  # Reduced from 30
callbacks_phase1 = get_callbacks('phase1')

history_phase1 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=epochs_phase1,
    callbacks=callbacks_phase1,
    validation_data=test_generator,
    validation_steps=validation_steps
)

# Clear memory after phase 1
tf.keras.backend.clear_session()
import gc
gc.collect()

# PHASE 2: Unfreeze last few dense blocks
print("\n" + "="*50)
print("PHASE 2: Fine-tuning last dense blocks")
print("="*50)

# Load best model from phase 1
model.load_weights(os.path.join(base_path, 'models', 'emotion_densenet121_phase1.h5'))

# Unfreeze the last 50 layers (more conservative approach)
for layer in base_model.layers[-50:]:
    layer.trainable = True

# Compile with lower learning rate to prevent catastrophic forgetting
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=1e-4),  # Reduced from 1e-5
    metrics=['accuracy']
)

# Show trainable parameters
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
print(f"Phase 2 - Trainable parameters: {trainable_params:,}")

epochs_phase2 = 30  # Reduced from 35
callbacks_phase2 = get_callbacks('phase2')

history_phase2 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=epochs_phase2,
    callbacks=callbacks_phase2,
    validation_data=test_generator,
    validation_steps=validation_steps
)

# Clear memory after phase 2
tf.keras.backend.clear_session()
gc.collect()

# PHASE 3: Fine-tune all layers
print("\n" + "="*50)
print("PHASE 3: Fine-tuning entire network")
print("="*50)

# Load best model from phase 2
model.load_weights(os.path.join(base_path, 'models', 'emotion_densenet121_phase2.h5'))

# Unfreeze all layers
for layer in base_model.layers:
    layer.trainable = True

# Compile with very low learning rate for fine-tuning
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=1e-5),  # Very low learning rate
    metrics=['accuracy']
)

# Show trainable parameters
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
print(f"Phase 3 - Trainable parameters: {trainable_params:,}")

epochs_phase3 = 20  # Reduced from 25
callbacks_phase3 = get_callbacks('phase3')

history_phase3 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=epochs_phase3,
    callbacks=callbacks_phase3,
    validation_data=test_generator,
    validation_steps=validation_steps
)

# Save the final model
save_path = os.path.join(base_path, 'models', 'emotion_densenet121_final_optimized.h5')
model.save(save_path)
print(f"Model saved successfully at {save_path}")

# Evaluate the model on the test set
print("\n" + "="*50)
print("FINAL EVALUATION")
print("="*50)
test_loss, test_accuracy = model.evaluate(test_generator, steps=validation_steps)
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Test loss: {test_loss:.4f}")

# Enhanced visualization with phase separation
try:
    import matplotlib.pyplot as plt
    import numpy as np

    # Combine histories from all phases
    acc = history_phase1.history['accuracy'] + history_phase2.history['accuracy'] + history_phase3.history['accuracy']
    val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy'] + history_phase3.history['val_accuracy']
    loss = history_phase1.history['loss'] + history_phase2.history['loss'] + history_phase3.history['loss']
    val_loss = history_phase1.history['val_loss'] + history_phase2.history['val_loss'] + history_phase3.history['val_loss']

    epochs_range = range(1, len(acc) + 1)

    # Create comprehensive training visualization
    plt.figure(figsize=(20, 12))

    # Plot 1: Training & validation accuracy with phase indicators
    plt.subplot(2, 3, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', linewidth=2)
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', linewidth=2)
    plt.axvline(x=epochs_phase1, color='r', linestyle='--', alpha=0.7, label='Start Phase 2')
    plt.axvline(x=epochs_phase1+epochs_phase2, color='g', linestyle='--', alpha=0.7, label='Start Phase 3')
    plt.title('Training and Validation Accuracy', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Training & validation loss with phase indicators
    plt.subplot(2, 3, 2)
    plt.plot(epochs_range, loss, label='Training Loss', linewidth=2)
    plt.plot(epochs_range, val_loss, label='Validation Loss', linewidth=2)
    plt.axvline(x=epochs_phase1, color='r', linestyle='--', alpha=0.7, label='Start Phase 2')
    plt.axvline(x=epochs_phase1+epochs_phase2, color='g', linestyle='--', alpha=0.7, label='Start Phase 3')
    plt.title('Training and Validation Loss', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 3: Learning rate evolution (approximation)
    plt.subplot(2, 3, 3)
    lr_schedule = ([1e-3] * epochs_phase1 + 
                  [1e-4] * epochs_phase2 + 
                  [1e-5] * epochs_phase3)
    plt.plot(epochs_range, lr_schedule, linewidth=3, color='orange')
    plt.title('Learning Rate Schedule', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

    # Plot 4: Phase-wise accuracy comparison
    plt.subplot(2, 3, 4)
    phase_acc = [
        history_phase1.history['val_accuracy'][-1],
        history_phase2.history['val_accuracy'][-1],
        history_phase3.history['val_accuracy'][-1]
    ]
    plt.bar(['Phase 1', 'Phase 2', 'Phase 3'], phase_acc, color=['blue', 'green', 'red'], alpha=0.7)
    plt.title('Final Validation Accuracy by Phase', fontsize=14)
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)

    # Plot 5: Accuracy improvement rate
    plt.subplot(2, 3, 5)
    acc_diff = np.diff(acc)
    val_acc_diff = np.diff(val_acc)
    plt.plot(epochs_range[1:], acc_diff, label='Training Acc Change', alpha=0.7)
    plt.plot(epochs_range[1:], val_acc_diff, label='Validation Acc Change', alpha=0.7)
    plt.axvline(x=epochs_phase1, color='r', linestyle='--', alpha=0.7)
    plt.axvline(x=epochs_phase1+epochs_phase2, color='g', linestyle='--', alpha=0.7)
    plt.title('Accuracy Change Rate', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy Change')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 6: Training summary statistics
    plt.subplot(2, 3, 6)
    stats_text = f"""Training Summary:
    
Phase 1: {epochs_phase1} epochs
- Best Val Acc: {max(history_phase1.history['val_accuracy']):.4f}

Phase 2: {epochs_phase2} epochs  
- Best Val Acc: {max(history_phase2.history['val_accuracy']):.4f}

Phase 3: {epochs_phase3} epochs
- Best Val Acc: {max(history_phase3.history['val_accuracy']):.4f}

Final Test Accuracy: {test_accuracy:.4f}
Total Training Time: {epochs_phase1 + epochs_phase2 + epochs_phase3} epochs

Memory Optimizations Applied:
✓ Mixed Precision Training
✓ Reduced Image Size (160x160)
✓ Batch Size: {batch_size}
✓ Progressive Unfreezing"""
    
    plt.text(0.1, 0.1, stats_text, fontsize=10, verticalalignment='bottom')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(base_path, 'plots', 'densenet_comprehensive_training_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Create enhanced confusion matrix
    from sklearn.metrics import confusion_matrix, classification_report

    # Get predictions from the model
    test_generator.reset()
    y_pred = model.predict(test_generator, steps=validation_steps)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Get true labels
    test_generator.reset()
    y_true = test_generator.classes[:len(y_pred_classes)]

    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred_classes)

    # Enhanced confusion matrix visualization
    plt.figure(figsize=(12, 10))
    
    # Normalize confusion matrix for better visualization
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.subplot(1, 2, 1)
    im1 = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Raw Counts)', fontsize=14)
    plt.colorbar(im1)

    # Add class labels
    class_names = list(test_generator.class_indices.keys())
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12)

    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    # Normalized confusion matrix
    plt.subplot(1, 2, 2)
    im2 = plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Normalized)', fontsize=14)
    plt.colorbar(im2)

    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # Add text annotations for normalized matrix
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            plt.text(j, i, format(cm_normalized[i, j], '.2f'),
                    ha="center", va="center",
                    color="white" if cm_normalized[i, j] > 0.5 else "black",
                    fontsize=12)

    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    plt.tight_layout()
    plt.savefig(os.path.join(base_path, 'plots', 'densenet_enhanced_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed classification report
    print("\n" + "="*50)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*50)
    report = classification_report(y_true, y_pred_classes, target_names=class_names, output_dict=True)
    
    # Print formatted report
    for class_name in class_names:
        metrics = report[class_name]
        print(f"{class_name.upper()}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1-score']:.4f}")
        print(f"  Support:   {int(metrics['support'])}")
        print()
    
    # Overall metrics
    print(f"OVERALL METRICS:")
    print(f"  Accuracy:     {report['accuracy']:.4f}")
    print(f"  Macro Avg F1: {report['macro avg']['f1-score']:.4f}")
    print(f"  Weighted Avg F1: {report['weighted avg']['f1-score']:.4f}")

except ImportError:
    print("Required visualization libraries not available")
except Exception as e:
    print(f"Error in visualization: {e}")

# Memory cleanup
tf.keras.backend.clear_session()
gc.collect()

print("\n" + "="*50)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("="*50)
print("Applied optimizations:")
print("✓ Mixed precision training")
print("✓ Reduced image size (160x160)")
print("✓ Reduced batch size (8)")
print("✓ Optimized 3-phase training")
print("✓ Enhanced callbacks")
print("✓ Memory management")
print("="*50)