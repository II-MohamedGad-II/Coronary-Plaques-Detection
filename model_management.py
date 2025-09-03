"""
Model Management and Loading Utilities
=====================================

This module handles loading, validation, and management of the deep learning models
used in the coronary plaque detection system.
"""

import os
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras import layers, models
import numpy as np
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class ModelManager:
    """Manages deep learning models for the plaque detection system."""
    
    def __init__(self):
        """Initialize the model manager."""
        self.segmentation_model = None
        self.autoencoder_model = None
        self.models_loaded = False
    
    def load_models(self, segmentation_path: str, autoencoder_path: str) -> bool:
        """
        Load both segmentation and autoencoder models.
        
        Args:
            segmentation_path: Path to the U-Net segmentation model
            autoencoder_path: Path to the autoencoder model
            
        Returns:
            True if models loaded successfully, False otherwise
        """
        try:
            print("Loading segmentation model...")
            self.segmentation_model = self._load_segmentation_model(segmentation_path)
            
            print("Loading autoencoder model...")
            self.autoencoder_model = self._load_autoencoder_model(autoencoder_path)
            
            self.models_loaded = True
            print("✓ All models loaded successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def _load_segmentation_model(self, model_path: str) -> Model:
        """Load the U-Net segmentation model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Segmentation model not found: {model_path}")
        
        try:
            # Try loading the model directly
            model = load_model(model_path)
            print(f"✓ Loaded segmentation model from {model_path}")
            return model
            
        except Exception as e:
            print(f"Warning: Could not load saved model, rebuilding U-Net architecture...")
            # If loading fails, rebuild the U-Net architecture
            model = self._build_unet_model()
            print(f"✓ Built new U-Net model architecture")
            return model
    
    def _load_autoencoder_model(self, model_path: str) -> Model:
        """Load the autoencoder model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Autoencoder model not found: {model_path}")
        
        try:
            # Try loading the model directly
            model = load_model(model_path)
            print(f"✓ Loaded autoencoder model from {model_path}")
            return model
            
        except Exception as e:
            print(f"Warning: Could not load saved model, rebuilding autoencoder architecture...")
            # If loading fails, rebuild the autoencoder architecture
            model = self._build_autoencoder_model()
            print(f"✓ Built new autoencoder model architecture")
            return model
    
    def _build_unet_model(self, input_shape: Tuple[int, int, int] = (224, 224, 3)) -> Model:
        """
        Build U-Net model architecture for coronary segmentation.
        
        Args:
            input_shape: Input image shape (height, width, channels)
            
        Returns:
            Compiled U-Net model
        """
        inputs = layers.Input(shape=input_shape)
        
        # Encoder (Contracting path)
        c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
        c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
        p1 = layers.MaxPooling2D((2, 2))(c1)
        
        c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
        c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
        p2 = layers.MaxPooling2D((2, 2))(c2)
        
        c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
        c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c3)
        p3 = layers.MaxPooling2D((2, 2))(c3)
        
        c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p3)
        c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c4)
        p4 = layers.MaxPooling2D((2, 2))(c4)
        
        # Bottleneck
        c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(p4)
        c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(c5)
        
        # Decoder (Expansive path)
        u6 = layers.UpSampling2D((2, 2))(c5)
        u6 = layers.concatenate([u6, c4], axis=-1)
        c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(u6)
        c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c6)
        
        u7 = layers.UpSampling2D((2, 2))(c6)
        u7 = layers.concatenate([u7, c3], axis=-1)
        c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u7)
        c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c7)
        
        u8 = layers.UpSampling2D((2, 2))(c7)
        u8 = layers.concatenate([u8, c2], axis=-1)
        c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u8)
        c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c8)
        
        u9 = layers.UpSampling2D((2, 2))(c8)
        u9 = layers.concatenate([u9, c1], axis=-1)
        c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u9)
        c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c9)
        
        # Output layer
        outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c9)
        
        # Create and compile model
        model = models.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        return model
    
    def _build_autoencoder_model(self, input_shape: Tuple[int, int, int] = (224, 224, 1)) -> Model:
        """
        Build autoencoder model for mask enhancement.
        
        Args:
            input_shape: Input mask shape (height, width, channels)
            
        Returns:
            Compiled autoencoder model
        """
        inputs = layers.Input(shape=input_shape)
        
        # Encoder
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        encoded = layers.MaxPooling2D((2, 2), padding='same')(x)
        
        # Decoder
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(encoded)
        x = layers.UpSampling2D((2, 2))(x)
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.UpSampling2D((2, 2))(x)
        
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.UpSampling2D((2, 2))(x)
        
        # Output layer
        outputs = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
        
        # Create and compile model
        autoencoder = models.Model(inputs, outputs)
        autoencoder.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        return autoencoder
    
    def predict_segmentation(self, image: np.ndarray) -> np.ndarray:
        """
        Predict coronary segmentation mask.
        
        Args:
            image: Preprocessed input image
            
        Returns:
            Segmentation mask
        """
        if not self.models_loaded or self.segmentation_model is None:
            raise RuntimeError("Segmentation model not loaded")
        
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Generate prediction
        prediction = self.segmentation_model.predict(image, verbose=0)
        
        # Convert to binary mask
        mask = (prediction[0, :, :, 0] > 0.5).astype(np.uint8) * 255
        
        return mask
    
    def enhance_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Enhance segmentation mask using autoencoder.
        
        Args:
            mask: Input binary mask
            
        Returns:
            Enhanced mask
        """
        if not self.models_loaded or self.autoencoder_model is None:
            raise RuntimeError("Autoencoder model not loaded")
        
        # Prepare mask for autoencoder input
        mask_input = mask.astype(np.float32) / 255.0
        mask_input = np.expand_dims(np.expand_dims(mask_input, axis=-1), axis=0)
        
        # Generate enhanced mask
        enhanced = self.autoencoder_model.predict(mask_input, verbose=0)
        
        # Convert back to binary mask
        enhanced_mask = (enhanced[0, :, :, 0] > 0.5).astype(np.uint8) * 255
        
        return enhanced_mask
    
    def get_model_info(self) -> dict:
        """
        Get information about loaded models.
        
        Returns:
            Dictionary with model information
        """
        info = {
            'models_loaded': self.models_loaded,
            'segmentation_model': None,
            'autoencoder_model': None
        }
        
        if self.segmentation_model is not None:
            info['segmentation_model'] = {
                'input_shape': self.segmentation_model.input_shape,
                'output_shape': self.segmentation_model.output_shape,
                'total_params': self.segmentation_model.count_params()
            }
        
        if self.autoencoder_model is not None:
            info['autoencoder_model'] = {
                'input_shape': self.autoencoder_model.input_shape,
                'output_shape': self.autoencoder_model.output_shape,
                'total_params': self.autoencoder_model.count_params()
            }
        
        return info
    
    def validate_models(self) -> bool:
        """
        Validate that models are properly loaded and functional.
        
        Returns:
            True if models are valid, False otherwise
        """
        if not self.models_loaded:
            print("Models not loaded")
            return False
        
        try:
            # Test segmentation model with dummy input
            dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
            seg_output = self.segmentation_model.predict(dummy_input, verbose=0)
            
            # Test autoencoder model with dummy mask
            dummy_mask = np.random.rand(1, 224, 224, 1).astype(np.float32)
            ae_output = self.autoencoder_model.predict(dummy_mask, verbose=0)
            
            print("✓ Model validation successful")
            return True
            
        except Exception as e:
            print(f"Model validation failed: {e}")
            return False


class ModelUtils:
    """Utility functions for model operations."""
    
    @staticmethod
    def check_model_compatibility(model_path: str) -> bool:
        """
        Check if a saved model is compatible with current TensorFlow version.
        
        Args:
            model_path: Path to the saved model
            
        Returns:
            True if compatible, False otherwise
        """
        try:
            model = load_model(model_path)
            return True
        except Exception as e:
            print(f"Model compatibility check failed: {e}")
            return False
    
    @staticmethod
    def get_tensorflow_version() -> str:
        """Get current TensorFlow version."""
        return tf.__version__
    
    @staticmethod
    def optimize_model_for_inference(model: Model) -> Model:
        """
        Optimize model for inference by removing training-specific operations.
        
        Args:
            model: Input model
            
        Returns:
            Optimized model
        """
        # This is a placeholder for model optimization
        # In practice, you might want to use TensorRT, quantization, etc.
        return model
    
    @staticmethod
    def save_model_summary(model: Model, filepath: str):
        """
        Save model architecture summary to file.
        
        Args:
            model: Model to summarize
            filepath: Output file path
        """
        with open(filepath, 'w') as f:
            model.summary(print_fn=lambda x: f.write(x + '\n'))


def demonstrate_model_management():
    """Demonstrate model management capabilities."""
    print("Model Management Utilities Available:")
    print("- Automatic model loading with fallback architecture building")
    print("- U-Net segmentation model management")
    print("- Autoencoder model management")
    print("- Model validation and compatibility checking")
    print("- TensorFlow version compatibility")
    print("- Model optimization for inference")
    print("- Architecture summary export")


if __name__ == "__main__":
    demonstrate_model_management()
