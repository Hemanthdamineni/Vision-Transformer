# Vision Transformer (ViT) Classifier for CIFAR-10 - Complete Implementation

This project implements a complete Vision Transformer model for CIFAR-10 classification with comprehensive reporting outputs suitable for academic/professional reports.

## Features

- **Vision Transformer architecture**: Self-attention mechanism with patch-based processing
- **CIFAR-10 dataset**: 10-class image classification
- **Patch-based processing**: 6x6 patches with positional embeddings
- **Multi-head attention**: 8 transformer layers with 4 attention heads
- **Data augmentation**: Integrated pipeline with normalization, flipping, rotation, zoom
- **Comprehensive evaluation**: Confusion matrix, classification reports, inference analysis
- **Report-ready outputs**: High-quality visualizations and structured data exports

## Files

### Core Implementation
- `vision_transformer_complete.py` - Complete Python implementation
- `vision_transformer_complete.ipynb` - Jupyter notebook version

### Generated Outputs (after running)
- `report_outputs/dataset_samples.png` - Random sample images from CIFAR-10
- `report_outputs/model_summary.txt` - Complete model architecture
- `report_outputs/training_history.csv` - Epoch-by-epoch training metrics
- `report_outputs/training_curves.png` - Training and validation curves
- `report_outputs/confusion_matrix.png` - Confusion matrix heatmap
- `report_outputs/classification_report.csv` - Detailed per-class metrics
- `report_outputs/inference_demonstration.png` - Sample predictions with confidence

## Usage

### Python Script
```bash
python vision_transformer_complete.py
```

### Jupyter Notebook
1. Open `vision_transformer_complete.ipynb` in Jupyter
2. Run all cells sequentially
3. Outputs will be saved to `report_outputs/` directory

## Model Architecture

- **Input**: 32x32x3 CIFAR-10 images, resized to 72x72
- **Patch Extraction**: 6x6 patches (144 total patches)
- **Patch Encoding**: Linear projection + positional embeddings (64 dimensions)
- **Transformer Layers**: 8 layers with multi-head attention (4 heads)
- **Classification Head**: MLP with 2048→1024→10 neurons
- **Data Augmentation**: Normalization, random flip, rotation, zoom

## Report Sections Covered

### Dataset Exploration
- Sample images with class labels
- Class distribution analysis
- Dataset statistics and shapes

### Model Architecture
- Complete model summary with parameter counts
- Layer-by-layer breakdown
- Trainable vs non-trainable parameters

### Training Analysis
- Epoch-by-epoch metrics table
- Training and validation curves
- Top-5 accuracy tracking
- Learning curve comparisons

### Testing Results
- Confusion matrix with class-wise performance
- Detailed classification report
- Per-class precision, recall, F1-score

### Inference Demonstration
- Sample predictions with confidence scores
- Visual results with color-coded correctness
- Confidence score statistical analysis

## Performance Metrics

The model generates comprehensive metrics including:
- **Test Accuracy**: Overall classification performance
- **Top-5 Accuracy**: Top-5 prediction accuracy
- **Per-class Metrics**: Precision, recall, F1-score for each class
- **Confusion Matrix**: Detailed error analysis
- **Confidence Analysis**: Mean, std, min, max confidence scores

## Requirements

```
tensorflow>=2.8.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.0.0
```

## Academic Report Integration

All generated outputs are designed for direct integration into academic reports:
- High-resolution plots (300 DPI PNG)
- Structured data exports (CSV format)
- Professional formatting and styling
- Comprehensive tabular data
- Color-coded visualizations

## Training Time

- **Full CIFAR-10 dataset**: ~30-60 minutes on modern GPU
- **Subset (500 samples)**: ~5-10 minutes for quick testing
- **CPU only**: ~2-4 hours for full dataset

Uncomment the subset lines in the code for faster experimentation during development.

## Model Configuration

- **Image size**: 72x72 (upsampled from 32x32)
- **Patch size**: 6x6
- **Number of patches**: 144
- **Projection dimensions**: 64
- **Transformer layers**: 8
- **Attention heads**: 4
- **Batch size**: 256
- **Training epochs**: 40
- **Learning rate**: 0.001 with AdamW optimizer
- **Weight decay**: 0.00001

## Architecture Details

The Vision Transformer follows the standard ViT architecture:
1. **Patch Embedding**: Images split into patches and linearly projected
2. **Positional Encoding**: Learnable position embeddings added to patches
3. **Transformer Encoder**: Multi-layer transformer with self-attention
4. **Classification Head**: Global average pooling + MLP for final prediction

This implementation includes modern improvements like:
- Data augmentation integrated into the model
- AdamW optimizer with weight decay
- Layer normalization and dropout for regularization
- Skip connections in transformer blocks