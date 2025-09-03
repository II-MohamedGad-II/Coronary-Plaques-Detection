"""
Plaque Detection Algorithms
==========================

This module contains the specific algorithms for detecting soft and calcified plaques
based on the custom algorithms developed through statistical analysis.
"""

import cv2
import numpy as np
import string
from typing import Tuple, List, Dict, Optional


class SoftPlaqueDetector:
    """
    Advanced soft plaque detection algorithm.
    
    Soft plaques are dark regions around coronary vessels that are nearly invisible
    to the human eye but pose high cardiovascular risk. This algorithm uses
    pixel intensity analysis and morphological processing to detect these regions.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize soft plaque detector with configuration parameters.
        
        Args:
            config: Configuration dictionary with detection parameters
        """
        default_config = {
            'normal_pixel_range': (100, 300),
            'plaque_pixel_range': (20, 100),
            'min_area_threshold': 20,
            'small_area_threshold': 200,
            'large_area_threshold': 500,
            'outline_thickness': 10,
            'alpha_blend': 0.5
        }
        
        self.config = {**default_config, **(config or {})}
    
    def detect(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Main detection method for soft plaques.
        
        Args:
            image: Input coronary image
            mask: Coronary vessel segmentation mask
            
        Returns:
            Tuple of (result_image, detection_info)
        """
        # Step 1: Enhance image using histogram equalization
        enhanced_image = self._enhance_image(image)
        
        # Step 2: Detect normal coronary regions
        _, normal_mask = self._detect_coronary_regions(enhanced_image, mask)
        
        # Step 3: Detect potential plaque regions
        _, plaque_mask = self._detect_plaque_regions(enhanced_image, mask)
        
        # Step 4: Detect outline regions for filtering
        _, outline_mask = self._detect_outline_regions(enhanced_image, mask)
        
        # Step 5: Filter plaque mask by removing outline pixels
        filtered_plaque_mask = self._remove_outline_pixels(outline_mask, plaque_mask)
        
        # Step 6: Filter by area thresholds
        area_filtered_regions = self._filter_by_area(enhanced_image, filtered_plaque_mask)
        
        # Step 7: Apply visualization and create result
        result_image = self._create_visualization(image, area_filtered_regions)
        
        # Step 8: Generate detection statistics
        detection_info = self._analyze_detections(area_filtered_regions)
        
        return result_image, detection_info
    
    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """Apply histogram equalization for better plaque visibility."""
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray_image)
        equalized_bgr = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
        
        # Blend original and equalized images
        enhanced = cv2.addWeighted(image, 0.5, equalized_bgr, 0.5, 0)
        return enhanced
    
    def _detect_coronary_regions(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect normal coronary regions within specified pixel range."""
        return self._detect_regions_by_intensity(image, mask, self.config['normal_pixel_range'])
    
    def _detect_plaque_regions(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect potential plaque regions (dark areas)."""
        return self._detect_regions_by_intensity(image, mask, self.config['plaque_pixel_range'])
    
    def _detect_regions_by_intensity(self, image: np.ndarray, mask: np.ndarray, 
                                   pixel_range: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Generic method to detect regions by pixel intensity range."""
        # Ensure mask is grayscale and properly sized
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), 
                            interpolation=cv2.INTER_NEAREST)
        
        # Convert to grayscale and apply mask
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        masked_image = cv2.bitwise_and(gray_image, mask)
        
        # Create range mask
        range_mask = cv2.inRange(masked_image, pixel_range[0], pixel_range[1])
        
        return image, range_mask
    
    def _detect_outline_regions(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect outline regions to filter false positives."""
        # Get plaque regions first
        _, plaque_mask = self._detect_plaque_regions(image, mask)
        
        # Find contours and create outline mask
        contours, _ = cv2.findContours(plaque_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline_mask = np.zeros_like(plaque_mask)
        
        thickness = self.config['outline_thickness']
        
        for contour in contours:
            # Create contour-specific mask
            contour_mask = np.zeros_like(plaque_mask)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness)
            
            # Keep only pixels within detected regions
            filtered_mask = cv2.bitwise_and(plaque_mask, contour_mask)
            outline_mask[filtered_mask > 0] = 255
        
        return image, outline_mask
    
    def _remove_outline_pixels(self, outline_mask: np.ndarray, plaque_mask: np.ndarray) -> np.ndarray:
        """Remove outline pixels from plaque mask to reduce false positives."""
        if outline_mask.shape != plaque_mask.shape:
            raise ValueError("Masks must have the same dimensions")
        
        filtered_mask = plaque_mask.copy()
        filtered_mask[outline_mask == 255] = 0
        
        return filtered_mask
    
    def _filter_by_area(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Filter detected regions by minimum area threshold."""
        # Ensure mask is binary
        binary_mask = (mask > 0).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create filtered mask
        filtered_mask = np.zeros_like(binary_mask)
        min_area = self.config['min_area_threshold']
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                cv2.drawContours(filtered_mask, [contour], -1, 255, thickness=cv2.FILLED)
        
        # Apply filtered mask to image
        filtered_image = cv2.bitwise_and(image, image, mask=filtered_mask)
        
        return filtered_image
    
    def _create_visualization(self, original_image: np.ndarray, filtered_image: np.ndarray) -> np.ndarray:
        """Create visualization with color-coded detection results."""
        gray_filtered = cv2.cvtColor(filtered_image, cv2.COLOR_BGR2GRAY)
        mask = (gray_filtered > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        output_image = original_image.copy()
        overlay = original_image.copy()
        
        small_threshold = self.config['small_area_threshold']
        large_threshold = self.config['large_area_threshold']
        
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            
            # Classify by area and assign color
            if area >= large_threshold:
                color = (0, 0, 255)  # Red for large (high risk)
                severity = "High Risk"
            elif area >= small_threshold:
                color = (0, 255, 255)  # Yellow for medium
                severity = "Medium Risk"
            else:
                color = (0, 255, 0)  # Green for small
                severity = "Low Risk"
            
            # Draw filled contour on overlay
            cv2.drawContours(overlay, [contour], -1, color, thickness=cv2.FILLED)
            
            # Draw bounding box and label on output
            cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(output_image, "soft", (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
        
        # Blend overlay with output
        alpha = self.config['alpha_blend']
        cv2.addWeighted(overlay, alpha, output_image, 1 - alpha, 0, output_image)
        
        return output_image
    
    def _analyze_detections(self, filtered_image: np.ndarray) -> Dict:
        """Analyze detection results and provide statistics."""
        gray_filtered = cv2.cvtColor(filtered_image, cv2.COLOR_BGR2GRAY)
        mask = (gray_filtered > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detection_info = {
            'total_detections': len(contours),
            'small_plaques': 0,
            'medium_plaques': 0,
            'large_plaques': 0,
            'total_plaque_area': 0,
            'average_plaque_area': 0,
            'risk_assessment': 'Low'
        }
        
        areas = []
        for contour in contours:
            area = cv2.contourArea(contour)
            areas.append(area)
            detection_info['total_plaque_area'] += area
            
            if area >= self.config['large_area_threshold']:
                detection_info['large_plaques'] += 1
            elif area >= self.config['small_area_threshold']:
                detection_info['medium_plaques'] += 1
            else:
                detection_info['small_plaques'] += 1
        
        if areas:
            detection_info['average_plaque_area'] = np.mean(areas)
        
        # Risk assessment
        if detection_info['large_plaques'] > 0:
            detection_info['risk_assessment'] = 'High'
        elif detection_info['medium_plaques'] > 2:
            detection_info['risk_assessment'] = 'Medium'
        elif detection_info['total_detections'] > 5:
            detection_info['risk_assessment'] = 'Medium'
        
        return detection_info


class CalcifiedPlaqueDetector:
    """
    Advanced calcified plaque detection algorithm.
    
    Calcified plaques are bright calcium deposits inside coronary vessels.
    This algorithm uses intensity thresholding combined with morphological
    analysis and statistical validation.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize calcified plaque detector with configuration parameters.
        
        Args:
            config: Configuration dictionary with detection parameters
        """
        default_config = {
            'intensity_threshold': 190,
            'max_intensity_threshold': 240,
            'min_area': 15,
            'area_threshold_yellow': 200,
            'area_threshold_red': 500,
            'average_intensity_threshold': 230,
            'alpha_blend': 0.4
        }
        
        self.config = {**default_config, **(config or {})}
    
    def detect(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Main detection method for calcified plaques.
        
        Args:
            image: Input coronary image
            
        Returns:
            Tuple of (result_image, detection_info)
        """
        # Step 1: Create intensity-based mask
        binary_mask = self._create_intensity_mask(image)
        
        # Step 2: Find and analyze contours
        contours = self._find_contours(binary_mask)
        
        # Step 3: Validate and classify each contour
        valid_contours = self._validate_contours(contours, image)
        
        # Step 4: Create visualization
        result_image = self._create_visualization(image, valid_contours)
        
        # Step 5: Generate detection statistics
        detection_info = self._analyze_detections(valid_contours, image)
        
        return result_image, detection_info
    
    def _create_intensity_mask(self, image: np.ndarray) -> np.ndarray:
        """Create binary mask based on intensity threshold."""
        # Create mask for bright regions
        mask = np.where(image > self.config['intensity_threshold'], 255, 0).astype(np.uint8)
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # Convert to grayscale if needed
        if len(binary_mask.shape) == 3:
            binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_BGR2GRAY)
        
        return binary_mask
    
    def _find_contours(self, binary_mask: np.ndarray) -> List[np.ndarray]:
        """Find contours in the binary mask."""
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours
    
    def _validate_contours(self, contours: List[np.ndarray], image: np.ndarray) -> List[Dict]:
        """Validate contours based on statistical criteria."""
        valid_contours = []
        
        for contour in contours:
            validation_result = self._validate_single_contour(contour, image)
            if validation_result['is_valid']:
                valid_contours.append({
                    'contour': contour,
                    'area': validation_result['area'],
                    'intensity_stats': validation_result['intensity_stats'],
                    'classification': validation_result['classification'],
                    'bbox': cv2.boundingRect(contour)
                })
        
        return valid_contours
    
    def _validate_single_contour(self, contour: np.ndarray, image: np.ndarray) -> Dict:
        """Validate a single contour based on the developed algorithm."""
        # Calculate moments
        M = cv2.moments(contour)
        if M["m00"] == 0:
            return {'is_valid': False}
        
        # Create mask for this contour
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        
        # Get intensity values
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image
        
        island_values = gray_image[mask == 255]
        
        if len(island_values) == 0:
            return {'is_valid': False}
        
        # Calculate statistics
        island_average = np.mean(island_values)
        island_max = np.max(island_values)
        island_area = cv2.contourArea(contour)
        
        intensity_stats = {
            'average': island_average,
            'maximum': island_max,
            'area': island_area,
            'intensity_diff': abs(island_average - island_max)
        }
        
        # Apply validation criteria (based on your statistical analysis)
        is_valid = self._apply_validation_rules(intensity_stats)
        
        # Classify plaque severity
        classification = self._classify_calcified_plaque(island_area)
        
        return {
            'is_valid': is_valid,
            'area': island_area,
            'intensity_stats': intensity_stats,
            'classification': classification
        }
    
    def _apply_validation_rules(self, stats: Dict) -> bool:
        """Apply the custom validation rules developed through analysis."""
        area = stats['area']
        avg = stats['average']
        max_val = stats['maximum']
        intensity_diff = stats['intensity_diff']
        
        # Basic thresholds
        if area <= self.config['min_area'] or max_val <= self.config['max_intensity_threshold']:
            return False
        
        # Advanced validation logic (your custom algorithm)
        if max_val >= 251 and area > 100 and avg > self.config['average_intensity_threshold']:
            return True
        else:
            if intensity_diff > 40:
                return False
            elif intensity_diff > 60 and max_val > 240:
                return True
            elif intensity_diff < 30 and max_val > 230:
                return True
            elif max_val <= 230:
                return False
            else:
                return True
    
    def _classify_calcified_plaque(self, area: float) -> Dict:
        """Classify calcified plaque by severity."""
        if area > self.config['area_threshold_red']:
            return {'severity': 'severe', 'color': (0, 0, 255), 'risk': 'High'}
        elif area > self.config['area_threshold_yellow']:
            return {'severity': 'moderate', 'color': (0, 255, 255), 'risk': 'Medium'}
        else:
            return {'severity': 'mild', 'color': (0, 255, 0), 'risk': 'Low'}
    
    def _create_visualization(self, image: np.ndarray, valid_contours: List[Dict]) -> np.ndarray:
        """Create visualization with detected calcified plaques."""
        output_image = image.copy()
        if len(output_image.shape) == 2:
            output_image = cv2.cvtColor(output_image, cv2.COLOR_GRAY2BGR)
        
        overlay = output_image.copy()
        
        for contour_info in valid_contours:
            contour = contour_info['contour']
            classification = contour_info['classification']
            bbox = contour_info['bbox']
            
            color = classification['color']
            
            # Draw filled contour
            cv2.drawContours(overlay, [contour], -1, color, thickness=-1)
            
            # Add bounding box and label
            x, y, w, h = bbox
            cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(output_image, "calcified", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 3)
        
        # Blend overlay with original image
        alpha = self.config['alpha_blend']
        cv2.addWeighted(overlay, alpha, output_image, 1 - alpha, 0, output_image)
        
        return output_image
    
    def _analyze_detections(self, valid_contours: List[Dict], image: np.ndarray) -> Dict:
        """Analyze detection results and provide statistics."""
        detection_info = {
            'total_detections': len(valid_contours),
            'mild_plaques': 0,
            'moderate_plaques': 0,
            'severe_plaques': 0,
            'total_calcified_area': 0,
            'average_intensity': 0,
            'risk_assessment': 'Low'
        }
        
        total_intensity = 0
        total_pixels = 0
        
        for contour_info in valid_contours:
            classification = contour_info['classification']
            area = contour_info['area']
            intensity_stats = contour_info['intensity_stats']
            
            detection_info['total_calcified_area'] += area
            
            # Count by severity
            if classification['severity'] == 'severe':
                detection_info['severe_plaques'] += 1
            elif classification['severity'] == 'moderate':
                detection_info['moderate_plaques'] += 1
            else:
                detection_info['mild_plaques'] += 1
            
            # Accumulate intensity data
            total_intensity += intensity_stats['average'] * area
            total_pixels += area
        
        if total_pixels > 0:
            detection_info['average_intensity'] = total_intensity / total_pixels
        
        # Risk assessment
        if detection_info['severe_plaques'] > 0:
            detection_info['risk_assessment'] = 'High'
        elif detection_info['moderate_plaques'] > 1:
            detection_info['risk_assessment'] = 'Medium'
        elif detection_info['total_detections'] > 3:
            detection_info['risk_assessment'] = 'Medium'
        
        return detection_info


def demonstrate_algorithms():
    """Demonstrate the plaque detection algorithms."""
    print("Plaque Detection Algorithms Available:")
    print("\n1. Soft Plaque Detector:")
    print("   - Detects dark regions (20-100 pixel intensity)")
    print("   - Uses histogram equalization for enhancement")
    print("   - Applies morphological filtering")
    print("   - Risk classification by area")
    
    print("\n2. Calcified Plaque Detector:")
    print("   - Detects bright regions (>190 pixel intensity)")
    print("   - Statistical validation based on intensity patterns")
    print("   - Multi-level severity classification")
    print("   - Advanced filtering to reduce false positives")


if __name__ == "__main__":
    demonstrate_algorithms()
