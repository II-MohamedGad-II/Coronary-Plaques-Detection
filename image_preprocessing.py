"""
Image Preprocessing Utilities for Coronary Plaque Detection
=========================================================

This module contains utility functions for image preprocessing,
enhancement, and preparation for the plaque detection pipeline.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional


class ImagePreprocessor:
    """Utility class for image preprocessing operations."""
    
    @staticmethod
    def load_and_resize(image_path: str, target_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and resize image for processing.
        
        Args:
            image_path: Path to the image file
            target_size: Target size for resizing (width, height)
            
        Returns:
            Tuple of (original_image, resized_image)
        """
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        resized = cv2.resize(original, target_size)
        return original, resized
    
    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        """
        Normalize image pixel values to [0, 1] range.
        
        Args:
            image: Input image array
            
        Returns:
            Normalized image array
        """
        return image.astype(np.float32) / 255.0
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, method: str = 'histogram_eq') -> np.ndarray:
        """
        Enhance image contrast using various methods.
        
        Args:
            image: Input image
            method: Enhancement method ('histogram_eq', 'clahe', 'gamma')
            
        Returns:
            Enhanced image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        if method == 'histogram_eq':
            enhanced = cv2.equalizeHist(gray)
        elif method == 'clahe':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
        elif method == 'gamma':
            # Gamma correction for brightness enhancement
            gamma = 1.2
            enhanced = np.power(gray / 255.0, gamma) * 255.0
            enhanced = enhanced.astype(np.uint8)
        else:
            enhanced = gray
        
        # Convert back to BGR if original was color
        if len(image.shape) == 3:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        
        return enhanced
    
    @staticmethod
    def denoise_image(image: np.ndarray, method: str = 'bilateral') -> np.ndarray:
        """
        Apply denoising to the image.
        
        Args:
            image: Input image
            method: Denoising method ('bilateral', 'gaussian', 'median')
            
        Returns:
            Denoised image
        """
        if method == 'bilateral':
            return cv2.bilateralFilter(image, 9, 75, 75)
        elif method == 'gaussian':
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == 'median':
            return cv2.medianBlur(image, 5)
        else:
            return image
    
    @staticmethod
    def sharpen_image(image: np.ndarray) -> np.ndarray:
        """
        Apply sharpening filter to enhance edges.
        
        Args:
            image: Input image
            
        Returns:
            Sharpened image
        """
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)
    
    @staticmethod
    def create_image_blend(image1: np.ndarray, image2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        Blend two images with specified alpha value.
        
        Args:
            image1: First image
            image2: Second image
            alpha: Blending factor (0.0 to 1.0)
            
        Returns:
            Blended image
        """
        if image1.shape != image2.shape:
            raise ValueError("Images must have the same dimensions")
        
        return cv2.addWeighted(image1, alpha, image2, 1 - alpha, 0)
    
    @staticmethod
    def apply_morphological_operations(mask: np.ndarray, operation: str = 'closing', 
                                     kernel_size: int = 5) -> np.ndarray:
        """
        Apply morphological operations to binary mask.
        
        Args:
            mask: Binary mask
            operation: Type of operation ('opening', 'closing', 'erosion', 'dilation')
            kernel_size: Size of morphological kernel
            
        Returns:
            Processed mask
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        if operation == 'opening':
            return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        elif operation == 'closing':
            return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        elif operation == 'erosion':
            return cv2.erode(mask, kernel, iterations=1)
        elif operation == 'dilation':
            return cv2.dilate(mask, kernel, iterations=1)
        else:
            return mask
    
    @staticmethod
    def find_largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
        """
        Find the largest contour in a binary mask.
        
        Args:
            mask: Binary mask
            
        Returns:
            Largest contour or None if no contours found
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        largest_contour = max(contours, key=cv2.contourArea)
        return largest_contour
    
    @staticmethod
    def create_circular_mask(image_shape: Tuple[int, int], center: Tuple[int, int], 
                           radius: int) -> np.ndarray:
        """
        Create a circular mask.
        
        Args:
            image_shape: Shape of the image (height, width)
            center: Center of the circle (x, y)
            radius: Radius of the circle
            
        Returns:
            Binary circular mask
        """
        mask = np.zeros(image_shape, dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)
        return mask


class QualityAssessment:
    """Class for image quality assessment and validation."""
    
    @staticmethod
    def calculate_image_statistics(image: np.ndarray) -> dict:
        """
        Calculate basic image statistics.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with image statistics
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        return {
            'mean_intensity': np.mean(gray),
            'std_intensity': np.std(gray),
            'min_intensity': np.min(gray),
            'max_intensity': np.max(gray),
            'brightness_score': np.mean(gray) / 255.0,
            'contrast_score': np.std(gray) / 255.0
        }
    
    @staticmethod
    def assess_image_quality(image: np.ndarray) -> dict:
        """
        Assess overall image quality for plaque detection.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with quality assessment results
        """
        stats = QualityAssessment.calculate_image_statistics(image)
        
        # Define quality thresholds based on empirical analysis
        quality_score = 0
        recommendations = []
        
        # Brightness assessment
        if 0.3 <= stats['brightness_score'] <= 0.7:
            quality_score += 25
        else:
            recommendations.append("Consider brightness adjustment")
        
        # Contrast assessment
        if stats['contrast_score'] >= 0.15:
            quality_score += 25
        else:
            recommendations.append("Consider contrast enhancement")
        
        # Dynamic range assessment
        dynamic_range = stats['max_intensity'] - stats['min_intensity']
        if dynamic_range >= 150:
            quality_score += 25
        else:
            recommendations.append("Limited dynamic range detected")
        
        # Noise assessment (simplified)
        if stats['std_intensity'] < 80:  # High noise typically shows high std
            quality_score += 25
        else:
            recommendations.append("Potential noise detected - consider denoising")
        
        # Overall assessment
        if quality_score >= 80:
            overall_quality = "Excellent"
        elif quality_score >= 60:
            overall_quality = "Good"
        elif quality_score >= 40:
            overall_quality = "Fair"
        else:
            overall_quality = "Poor"
        
        return {
            'quality_score': quality_score,
            'overall_quality': overall_quality,
            'statistics': stats,
            'recommendations': recommendations
        }
    
    @staticmethod
    def validate_coronary_image(image: np.ndarray) -> bool:
        """
        Validate if image is suitable for coronary plaque detection.
        
        Args:
            image: Input image
            
        Returns:
            True if image passes basic validation
        """
        # Check image dimensions
        height, width = image.shape[:2]
        if height < 100 or width < 100:
            return False
        
        # Check if image is not too dark or too bright
        quality = QualityAssessment.assess_image_quality(image)
        
        return quality['quality_score'] >= 40


def demonstrate_preprocessing():
    """Demonstrate preprocessing capabilities."""
    # This function would be used to show preprocessing examples
    print("Image Preprocessing Utilities Available:")
    print("- Image loading and resizing")
    print("- Contrast enhancement (histogram equalization, CLAHE, gamma)")
    print("- Denoising (bilateral, gaussian, median)")
    print("- Image sharpening")
    print("- Morphological operations")
    print("- Quality assessment")
    print("- Image validation")


if __name__ == "__main__":
    demonstrate_preprocessing()
