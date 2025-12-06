"""
Vision Transformer (ViT) Classifier for CIFAR-10 - Complete Implementation with Comprehensive Reporting

This script implements a complete Vision Transformer model for CIFAR-10 classification with 
comprehensive reporting outputs suitable for academic/professional reports.

Features:
- Vision Transformer architecture with self-attention
- Patch-based image processing and positional embeddings
- Multi-head attention mechanism with 8 transformer layers
- Data augmentation pipeline integrated into model
- Comprehensive evaluation metrics and visualizations
- Report-ready outputs and saved plots

Report Sections Covered:
- Dataset Exploration: Sample images, class distribution, data shapes
- Model Architecture: Complete summary, layer analysis, parameter breakdown
- Training Analysis: Epoch-by-epoch metrics, training curves
- Testing Results: Confusion matrix, classification report, per-class metrics
- Inference Demonstration: Sample predictions with confidence scores
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from keras import layers
import warnings
from datetime import datetime
from pathlib import Path

# Set environment variables to handle warnings properly
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

# Configuration for reproducibility
RANDOM_SEED = 42
INFERENCE_SEED = 123

# Set random seeds for reproducibility
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Create output directory for plots using pathlib
OUTPUT_DIR = Path('report_outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

print("✅ Libraries imported and environment configured")
print(f"TensorFlow version: {tf.__version__}")
print(f"Matplotlib version: {matplotlib.__version__}")
print(f"Report outputs will be saved to: ./report_outputs/")

# Global hyperparameters
num_classes = 10
input_shape = (32, 32, 3)
learning_rate = 0.001
weight_decay = 0.00001
batch_size = 512
epochs = 40
image_size = 72  
patch_size = 6 
num_patches = (image_size // patch_size) ** 2
projection_dimensions = 64
num_heads = 4
transformer_units = [
    projection_dimensions * 2,
    projection_dimensions,
]
transformer_layers = 8
mlp_head_units = [2048, 1024]

print(f"Model Configuration:")
print(f"  • Image size: {image_size}x{image_size}")
print(f"  • Patch size: {patch_size}x{patch_size}")
print(f"  • Number of patches: {num_patches}")
print(f"  • Projection dimensions: {projection_dimensions}")
print(f"  • Transformer layers: {transformer_layers}")
print(f"  • Batch size: {batch_size}")
print(f"  • Training epochs: {epochs}")

# ============================================================================
# VISION TRANSFORMER ARCHITECTURE
# ============================================================================


def mlp(x, hidden_units, dropout_rate):
    """Multi-Layer Perceptron block."""
    for units in hidden_units:
        x = layers.Dense(units, activation=tf.nn.gelu)(x)
        x = layers.Dropout(dropout_rate)(x)
    return x


class Patches(layers.Layer):
    """Extract patches from images."""
    
    def __init__(self, patch_size):
        super(Patches, self).__init__()
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches


class PatchEncoder(layers.Layer):
    """Encode patches with positional embeddings."""
    
    def __init__(self, num_patches, projection_dimensions):
        super(PatchEncoder, self).__init__()
        self.num_patches = num_patches
        self.projection = layers.Dense(units=projection_dimensions)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dimensions
        )

    def call(self, patch):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        encoded = self.projection(patch) + self.position_embedding(positions)
        return encoded


def create_vit_classifier():
    """Create the Vision Transformer classifier."""
    inputs = layers.Input(shape=input_shape)
    
    # Data augmentation pipeline
    data_augmentation = keras.Sequential(
        [
            layers.Normalization(),
            layers.Resizing(image_size, image_size),
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(factor=0.02),
            layers.RandomZoom(
                height_factor=0.2, width_factor=0.2
            ),
        ],
        name="data_augmentation",
    )
    
    # Apply data augmentation
    augmented = data_augmentation(inputs)
    
    # Create patches
    patches = Patches(patch_size)(augmented)
    
    # Encode patches
    encoded_patches = PatchEncoder(num_patches, projection_dimensions)(patches)

    # Create multiple layers of the Transformer block.
    for _ in range(transformer_layers):
        # Layer normalization 1.
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        # Create a multi-head attention layer.
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dimensions, dropout=0.1
        )(x1, x1)
        # Skip connection 1.
        x2 = layers.Add()([attention_output, encoded_patches])
        # Layer normalization 2.
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        # MLP.
        x3 = mlp(x3, hidden_units=transformer_units, dropout_rate=0.1)
        # Skip connection 2.
        encoded_patches = layers.Add()([x3, x2])

    # Create a [batch_size, projection_dimensions] tensor.
    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    representation = layers.GlobalAveragePooling1D()(representation)  # FIXED: Changed from Flatten to GlobalAveragePooling1D
    representation = layers.Dropout(0.5)(representation)
    
    # Add MLP.
    features = mlp(representation, hidden_units=mlp_head_units, dropout_rate=0.5)
    
    # Classify outputs.
    logits = layers.Dense(num_classes)(features)
    
    # Create the Keras model.
    model = keras.Model(inputs=inputs, outputs=logits)
    return model


def run_experiment(model, x_train, y_train, x_test, y_test, checkpoints_dir):
    """Run the training experiment."""
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=learning_rate, weight_decay=weight_decay
    )
    
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(5, name="top-5-accuracy"),
        ],
    )
    
    checkpoint_filepath = str(checkpoints_dir / "vit_cifar10_checkpoint.weights.h5")
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        checkpoint_filepath,
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True,
    )

    history = model.fit(
        x=x_train,
        y=y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.1,
        callbacks=[checkpoint_callback],
    )

    model.load_weights(checkpoint_filepath)
    _, accuracy, top_5_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {round(accuracy * 100, 2)}%")
    print(f"Test top 5 accuracy: {round(top_5_accuracy * 100, 2)}%")
    
    return history

# ============================================================================
# COMPREHENSIVE REPORTING FUNCTIONS
# ============================================================================


def dataset_exploration(x_train, y_train, x_test, y_test, class_names):
    """Generate comprehensive dataset analysis for the report."""
    print("=" * 60)
    print("DATASET EXPLORATION")
    print("=" * 60)
    
    # 1. Load CIFAR-10 dataset
    print("📂 Loading CIFAR-10 dataset...")
    print("✅ Dataset loaded successfully")
    
    # Dataset shapes and basic info
    print("\n📊 Dataset Information:")
    print(f"Training set shape: {x_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test set shape: {x_test.shape}")
    print(f"Test labels shape: {y_test.shape}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    print(f"Image dimensions: {x_train.shape[1]}x{x_train.shape[2]}x{x_train.shape[3]}")
    print(f"Data type: {x_train.dtype}")
    print(f"Pixel value range: [{x_train.min()}, {x_train.max()}]")
    
    # Class distribution
    train_counts = np.bincount(y_train.flatten())
    test_counts = np.bincount(y_test.flatten())
    
    print(f"\n📈 Class Distribution:")
    print(f"{'Class':<12} {'Train':<8} {'Test':<8} {'Total':<8}")
    print("-" * 40)
    for i, class_name in enumerate(class_names):
        total = train_counts[i] + test_counts[i]
        print(f"{class_name:<12} {train_counts[i]:<8} {test_counts[i]:<8} {total:<8}")
    
    # Plot random sample images
    print(f"\n🖼️  Displaying 10 random sample images...")
    
    # Select 10 random images
    np.random.seed(RANDOM_SEED)  # For reproducibility
    random_indices = np.random.choice(len(x_train), 10, replace=False)
    
    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(random_indices):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[idx])
        plt.title(f'{class_names[y_train[idx][0]]}', fontsize=12, pad=10)
        plt.axis('off')
    
    plt.suptitle('Random Sample Images from CIFAR-10 Training Set', fontsize=16, y=1.02)
    plt.tight_layout()
    
    # Save the plot
    try:
        plt.savefig(OUTPUT_DIR / 'dataset_samples.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✅ Dataset exploration complete. Sample images saved to './report_outputs/dataset_samples.png'")
    except Exception as e:
        print(f"Warning: Could not save dataset samples plot: {e}")
        plt.show()


def model_summary_analysis(model):
    """Generate detailed model architecture information and save detailed model info."""
    print("=" * 60)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 60)
    
    print("\n🏗️  Model Architecture:")
    model.summary()
    
    # Save model summary to file in UTF-8
    try:
        with open(OUTPUT_DIR / 'model_summary.txt', 'w', encoding='utf-8') as f:
            model.summary(print_fn=lambda x: f.write(x + '\n'))
    except Exception as e:
        print(f"Warning: Could not save model summary: {e}")

    # Model parameters breakdown
    total_params = model.count_params()
    trainable_params = sum([np.prod(w.shape) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print(f"\n📊 Parameter Summary:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    
    print("\n✅ Model summary saved to './report_outputs/model_summary.txt'")
    return total_params


def training_analysis(history):
    """Generate comprehensive training analysis with tabular data and plots."""
    print("=" * 60)
    print("TRAINING ANALYSIS")
    print("=" * 60)
    
    # Extract training history
    epochs_completed = len(history.history['accuracy'])
    
    # Create training summary table
    training_data = []
    for epoch in range(epochs_completed):
        training_data.append({
            'Epoch': epoch + 1,
            'Train_Loss': f"{history.history['loss'][epoch]:.4f}",
            'Train_Acc': f"{history.history['accuracy'][epoch]:.4f}",
            'Train_Top5': f"{history.history['top-5-accuracy'][epoch]:.4f}",
            'Val_Loss': f"{history.history['val_loss'][epoch]:.4f}",
            'Val_Acc': f"{history.history['val_accuracy'][epoch]:.4f}",
            'Val_Top5': f"{history.history['val_top-5-accuracy'][epoch]:.4f}"
        })
    
    df_training = pd.DataFrame(training_data)
    
    print(f"\n📈 Training Progress (Epoch-by-Epoch):")
    print(df_training.to_string(index=False))
    
    # Save training data
    try:
        df_training.to_csv(OUTPUT_DIR / 'training_history.csv', index=False)
    except Exception as e:
        print(f"Warning: Could not save training history: {e}")
    
    # Training summary statistics
    print(f"\n📊 Training Summary:")
    print(f"Total epochs completed: {epochs_completed}")
    print(f"Best training accuracy: {max(history.history['accuracy']):.4f}")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
    
    # Create comprehensive training plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy plot
    axes[0, 0].plot(history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[0, 1].plot(history.history['loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Top-5 Accuracy plot
    axes[1, 0].plot(history.history['top-5-accuracy'], 'b-', label='Training Top-5 Accuracy', linewidth=2)
    axes[1, 0].plot(history.history['val_top-5-accuracy'], 'r-', label='Validation Top-5 Accuracy', linewidth=2)
    axes[1, 0].set_title('Model Top-5 Accuracy', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Top-5 Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning curves comparison
    axes[1, 1].plot(history.history['accuracy'], 'b-', label='Train Acc', linewidth=2)
    axes[1, 1].plot(history.history['val_accuracy'], 'r-', label='Val Acc', linewidth=2)
    axes[1, 1].plot(history.history['loss'], 'b--', label='Train Loss', linewidth=2, alpha=0.7)
    axes[1, 1].plot(history.history['val_loss'], 'r--', label='Val Loss', linewidth=2, alpha=0.7)
    axes[1, 1].set_title('Training Overview', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Metric Value')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    try:
        plt.savefig(OUTPUT_DIR / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    except Exception as e:
        print(f"Warning: Could not save training curves: {e}")
        plt.show()
    
    print("\n✅ Training analysis complete.")
    print("✅ Training history saved to './report_outputs/training_history.csv'")
    print("✅ Training curves saved to './report_outputs/training_curves.png'")


def testing_analysis(model, x_test, y_test, class_names):
    """Generate comprehensive testing results including confusion matrix and classification report."""
    print("=" * 60)
    print("TESTING ANALYSIS")
    print("=" * 60)
    
    # Evaluate model on test set
    print("🧪 Evaluating model on test set...")
    test_results = model.evaluate(x_test, y_test, verbose=0)
    test_loss = test_results[0]
    test_accuracy = test_results[1]
    test_top5_accuracy = test_results[2]
    
    print(f"\n📊 Final Test Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Test Top-5 Accuracy: {test_top5_accuracy:.4f} ({test_top5_accuracy*100:.2f}%)")
    
    # Generate predictions for detailed analysis
    print("\n🔮 Generating predictions for detailed analysis...")
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = y_test.flatten()
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Classification Report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    report_str = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    
    print(f"\n📋 Detailed Classification Report:")
    print(report_str)
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Number of Samples'})
    
    plt.title('Confusion Matrix - Vision Transformer on CIFAR-10', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Add accuracy text
    overall_accuracy = np.trace(cm) / np.sum(cm)
    plt.figtext(0.02, 0.02, f'Overall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)',
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    
    plt.tight_layout()
    try:
        plt.savefig(OUTPUT_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save classification report as CSV
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(OUTPUT_DIR / 'classification_report.csv')
    except Exception as e:
        print(f"Warning: Could not save confusion matrix or classification report: {e}")
        plt.show()
    
    print("\n✅ Testing analysis complete.")
    print("✅ Confusion matrix saved to './report_outputs/confusion_matrix.png'")
    print("✅ Classification report saved to './report_outputs/classification_report.csv'")
    
    return y_pred_probs


def inference_demonstration(model, x_test, y_test, class_names, y_pred_probs):
    """Show predictions for random test images with confidence scores."""
    print("=" * 60)
    print("INFERENCE DEMONSTRATION")
    print("=" * 60)
    
    # Select random test samples
    np.random.seed(INFERENCE_SEED)  # For reproducibility
    num_samples = 10
    sample_indices = np.random.choice(len(x_test), num_samples, replace=False)
    
    sample_images = x_test[sample_indices]
    sample_true_labels = y_test[sample_indices].flatten()
    sample_predictions = np.argmax(y_pred_probs[sample_indices], axis=1)
    sample_confidences = np.max(tf.nn.softmax(y_pred_probs[sample_indices]), axis=1)
    
    print(f"\n🔮 Inference Results for {num_samples} Random Test Images:")
    print(f"{'Image':<6} {'True Label':<12} {'Predicted':<12} {'Confidence':<12} {'Correct':<8}")
    print("-" * 60)
    
    correct_predictions = 0
    for i in range(num_samples):
        true_label = class_names[sample_true_labels[i]]
        pred_label = class_names[sample_predictions[i]]
        confidence = sample_confidences[i]
        is_correct = "✓" if sample_true_labels[i] == sample_predictions[i] else "✗"
        if sample_true_labels[i] == sample_predictions[i]:
            correct_predictions += 1
        
        print(f"{i+1:<6} {true_label:<12} {pred_label:<12} {confidence:<12.4f} {is_correct:<8}")
    
    print(f"\nSample Accuracy: {correct_predictions}/{num_samples} ({correct_predictions/num_samples*100:.1f}%)")
    
    # Create visualization
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i in range(num_samples):
        ax = axes[i]
        
        # Display image
        ax.imshow(sample_images[i])
        
        # Prepare labels and colors
        true_label = class_names[sample_true_labels[i]]
        pred_label = class_names[sample_predictions[i]]
        confidence = sample_confidences[i]
        
        # Color coding: green for correct, red for incorrect
        color = 'green' if sample_true_labels[i] == sample_predictions[i] else 'red'
        
        # Create title with true vs predicted
        title = f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.3f}'
        ax.set_title(title, fontsize=10, color=color, fontweight='bold')
        ax.axis('off')
        
        # Add border color
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)
    
    plt.suptitle('Vision Transformer Inference Results on Random Test Images',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    try:
        plt.savefig(OUTPUT_DIR / 'inference_demonstration.png', dpi=300, bbox_inches='tight')
        plt.show()
    except Exception as e:
        print(f"Warning: Could not save inference demonstration: {e}")
        plt.show()
    
    # Detailed confidence analysis
    print(f"\n📊 Confidence Score Analysis:")
    print(f"Mean confidence: {np.mean(sample_confidences):.4f}")
    print(f"Std confidence: {np.std(sample_confidences):.4f}")
    print(f"Min confidence: {np.min(sample_confidences):.4f}")
    print(f"Max confidence: {np.max(sample_confidences):.4f}")
    
    print("\n✅ Inference demonstration complete.")
    print("✅ Inference results saved to './report_outputs/inference_demonstration.png'")

# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================


def main():
    """Main function to run the complete Vision Transformer pipeline."""
    print("=" * 80)
    print("VISION TRANSFORMER (ViT) CLASSIFIER FOR CIFAR-10 - COMPLETE PIPELINE")
    print("=" * 80)
    
    # 1. Load CIFAR-10 dataset
    print("\n📂 Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Create a directory for checkpoints
    checkpoints_dir = Path("./checkpoints")
    checkpoints_dir.mkdir(exist_ok=True)
    
    # 2. Dataset exploration
    dataset_exploration(x_train, y_train, x_test, y_test, class_names)
    
    # 3. Create ViT model
    print("\n🏗️ Creating Vision Transformer model...")
    vit_classifier = create_vit_classifier()
    print("✅ Vision Transformer model created")
    
    # Adapt the normalization layer to the training data
    print("\n🔧 Adapting normalization layer to training data...")
    data_augmentation_layer = vit_classifier.get_layer("data_augmentation")
    normalization_layer = data_augmentation_layer.layers[0]
    normalization_layer.adapt(x_train)
    print("✅ Normalization layer adapted")
    
    # 4. Model summary analysis
    total_params = model_summary_analysis(vit_classifier)
    
    # 5. Train the model
    print(f"\n🚀 Training Vision Transformer for {epochs} epochs...")
    print("⚠️  WARNING: This may take a long time to train (30+ minutes)")
    print("   Consider using a smaller subset for faster experimentation")
    
    # For faster experimentation
    # x_train, y_train = x_train[:500], y_train[:500]
    # x_test, y_test = x_test[:100], y_test[:100]
    
    history = run_experiment(vit_classifier, x_train, y_train, x_test, y_test, checkpoints_dir)
    print("✅ Training completed")
    
    # 6. Training analysis
    training_analysis(history)
    
    # 7. Testing analysis
    y_pred_probs = testing_analysis(vit_classifier, x_test, y_test, class_names)
    
    # 8. Inference demonstration
    inference_demonstration(vit_classifier, x_test, y_test, class_names, y_pred_probs)
    
    print("\n🎉 Complete Vision Transformer pipeline finished successfully!")
    print("📁 All outputs saved to: ./report_outputs/")
    print("\n📋 Generated files:")
    print("   • dataset_samples.png - Random sample images from CIFAR-10")
    print("   • model_summary.txt - Complete model architecture")
    print("   • training_history.csv - Epoch-by-epoch training metrics")
    print("   • training_curves.png - Training and validation curves")
    print("   • confusion_matrix.png - Confusion matrix heatmap")
    print("   • classification_report.csv - Detailed per-class metrics")
    print("   • inference_demonstration.png - Sample predictions with confidence")
    
    # Memory cleanup
    try:
        del vit_classifier, history, y_pred_probs
        tf.keras.backend.clear_session()
        print("\n🧹 Memory cleanup completed")
    except Exception as e:
        print(f"\nWarning: Memory cleanup failed: {e}")
    
    print("\n✅ Vision Transformer implementation complete and report-ready!")


if __name__ == "__main__":
    main()
