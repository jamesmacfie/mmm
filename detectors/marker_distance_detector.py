import cv2
import numpy as np
from typing import Tuple, Dict, List
from .circle_detector import CircleDetector
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import maximum_filter

class MarkerDistanceDetector(CircleDetector):
    def __init__(self):
        """Initialize the Marker-based Distance Transform Detector (Liam's method)."""
        super().__init__()
        
        # HSV segmentation parameters
        self.saturation_threshold = 50  # Minimum saturation for candy detection
        self.blur_ksize = 5  # Gaussian blur kernel size
        
        # Distance transform parameters
        self.min_distance_between_peaks = 15  # Minimum distance between local maxima
        self.peak_threshold_relative = 0.3  # Relative threshold for peak detection
        
        # Two-pass radius estimation parameters
        self.radius_multiplier = 1.5  # Multiplier for second pass
        
    def segment_by_saturation(self, image: np.ndarray) -> np.ndarray:
        """Segment image using HSV saturation thresholding."""
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Apply Gaussian blur to reduce noise
        hsv_blurred = cv2.GaussianBlur(hsv, (self.blur_ksize, self.blur_ksize), 0)
        
        # Extract saturation channel
        saturation = hsv_blurred[:, :, 1]
        
        # Apply threshold to get binary mask of saturated regions
        _, binary_mask = cv2.threshold(saturation, self.saturation_threshold, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        return binary_mask
    
    def compute_distance_transform(self, binary_mask: np.ndarray) -> np.ndarray:
        """Compute Euclidean distance transform."""
        # Compute distance transform
        distance_map = distance_transform_edt(binary_mask)
        
        return distance_map
    
    def find_local_maxima(self, distance_map: np.ndarray, min_distance: int) -> List[Tuple[int, int, float]]:
        """Find local maxima in the distance transform using scipy."""
        # Apply maximum filter to find local maxima
        local_maxima = maximum_filter(distance_map, size=min_distance) == distance_map
        
        # Apply threshold
        threshold_mask = distance_map >= self.min_radius
        
        # Combine conditions
        peaks_mask = local_maxima & threshold_mask
        
        # Remove border peaks
        border_width = min_distance // 2
        peaks_mask[:border_width, :] = False
        peaks_mask[-border_width:, :] = False
        peaks_mask[:, :border_width] = False
        peaks_mask[:, -border_width:] = False
        
        # Get coordinates of peaks
        y_coords, x_coords = np.where(peaks_mask)
        
        # Extract peak information
        peaks = []
        for i in range(len(x_coords)):
            x, y = x_coords[i], y_coords[i]
            distance_value = distance_map[y, x]
            peaks.append((x, y, distance_value))
        
        return peaks
    
    def two_pass_radius_estimation(self, distance_map: np.ndarray) -> List[Tuple[int, int, int]]:
        """Implement two-pass approach for radius estimation."""
        # First pass: with minimum radius
        peaks_first = self.find_local_maxima(distance_map, self.min_distance_between_peaks)
        
        if not peaks_first:
            return []
        
        # Calculate median radius from first pass
        radii_first = [distance for _, _, distance in peaks_first]
        median_radius = np.median(radii_first)
        
        # Second pass: with 1.5× the median radius
        adjusted_min_distance = int(median_radius * self.radius_multiplier)
        peaks_second = self.find_local_maxima(distance_map, max(adjusted_min_distance, self.min_distance_between_peaks))
        
        # Convert to integer coordinates and radii
        final_detections = []
        for x, y, distance in peaks_second:
            radius = int(distance)
            
            # Apply radius constraints
            if self.min_radius <= radius <= self.max_radius:
                final_detections.append((x, y, radius))
        
        return final_detections
    
    def average_hue_on_unit_circle(self, hue_values: np.ndarray) -> float:
        """Average hue values correctly on the unit circle."""
        if len(hue_values) == 0:
            return 0
        
        # Convert hue to radians (0-179 -> 0-2π)
        hue_radians = hue_values * (2 * np.pi / 180)
        
        # Convert to unit vectors
        x_components = np.cos(hue_radians)
        y_components = np.sin(hue_radians)
        
        # Average the components
        mean_x = np.mean(x_components)
        mean_y = np.mean(y_components)
        
        # Convert back to angle
        mean_angle = np.arctan2(mean_y, mean_x)
        
        # Convert back to hue (0-2π -> 0-179)
        mean_hue = (mean_angle * (180 / (2 * np.pi))) % 180
        
        return mean_hue
    
    def classify_marker_color(self, image: np.ndarray, center: Tuple[int, int], radius: int) -> str:
        """Classify color using proper hue averaging."""
        x, y = center
        
        # Create a mask for the circle
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        inner_radius = max(1, int(radius * 0.7))  # Use inner region to avoid edge effects
        cv2.circle(mask, (x, y), inner_radius, 255, -1)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Extract hue values within the mask
        hue_channel = hsv[:, :, 0]
        sat_channel = hsv[:, :, 1]
        val_channel = hsv[:, :, 2]
        
        # Get pixels within the mask with sufficient saturation
        mask_pixels = mask > 0
        sat_threshold = 30  # Minimum saturation for color classification
        valid_pixels = mask_pixels & (sat_channel > sat_threshold)
        
        if not np.any(valid_pixels):
            return 'unknown'
        
        hue_values = hue_channel[valid_pixels]
        sat_values = sat_channel[valid_pixels]
        val_values = val_channel[valid_pixels]
        
        # Average hue correctly on unit circle
        mean_hue = self.average_hue_on_unit_circle(hue_values)
        mean_sat = np.mean(sat_values)
        mean_val = np.mean(val_values)
        
        # Find best matching color
        best_color = 'unknown'
        best_score = float('inf')
        
        for color_name, ranges in self.color_ranges.items():
            if color_name == 'red':
                # Red has two ranges due to HSV wraparound
                lower1, upper1, lower2, upper2 = ranges
                
                # Check both ranges
                score1 = self._calculate_color_distance([mean_hue, mean_sat, mean_val], lower1, upper1)
                score2 = self._calculate_color_distance([mean_hue, mean_sat, mean_val], lower2, upper2)
                score = min(score1, score2)
            else:
                lower, upper = ranges
                score = self._calculate_color_distance([mean_hue, mean_sat, mean_val], lower, upper)
            
            if score < best_score:
                best_score = score
                best_color = color_name
        
        # If no good match found, classify as unknown
        if best_score > 30:  # Threshold for unknown classification
            best_color = 'unknown'
        
        return best_color
    
    def _calculate_color_distance(self, color: List[float], lower: List[float], upper: List[float]) -> float:
        """Calculate distance to a color range."""
        distance = 0
        for i in range(3):
            if color[i] < lower[i]:
                distance += (lower[i] - color[i]) ** 2
            elif color[i] > upper[i]:
                distance += (color[i] - upper[i]) ** 2
        return np.sqrt(distance)
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Detect and count candies using marker-based distance transform (Liam's method).
        
        Returns:
            processed_image: Image with detected circles drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        # Step 1: Segment by saturation
        binary_mask = self.segment_by_saturation(image)
        
        # Step 2: Compute distance transform
        distance_map = self.compute_distance_transform(binary_mask)
        
        # Step 3: Two-pass radius estimation with local maxima
        detections = self.two_pass_radius_estimation(distance_map)
        
        # Step 4: Additional validation if strict mode is enabled
        if self.strict_mode and detections:
            validated_detections = []
            for (x, y, r) in detections:
                if self.validate_candy_region(image, (x, y), r):
                    validated_detections.append((x, y, r))
            detections = validated_detections
        
        color_counts = {}
        total_count = 0
        
        # Step 5: Classify colors and draw results
        for x, y, r in detections:
            # Classify color using proper hue averaging
            color = self.classify_marker_color(image, (x, y), r)
            
            # Update counts
            color_counts[color] = color_counts.get(color, 0) + 1
            total_count += 1
            
            # Draw the detection with color-coded outline
            color_bgr = self.get_color_bgr(color)
            cv2.circle(output, (x, y), r, color_bgr, 2)
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            
            # Add color label
            cv2.putText(output, color, (x - 20, y - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output, total_count, color_counts
    
    def get_color_bgr(self, color_name: str) -> Tuple[int, int, int]:
        """Get BGR color for drawing based on color name."""
        color_map = {
            'red': (0, 0, 255),
            'orange': (0, 165, 255),
            'yellow': (0, 255, 255),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'purple': (128, 0, 128),
            'brown': (42, 42, 165),
            'pink': (147, 20, 255),
            'unknown': (128, 128, 128)  # Gray for unknown
        }
        return color_map.get(color_name, (255, 255, 255))  # Default to white
    
    def get_visualization_images(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Get visualization images for debugging."""
        # Saturation segmentation
        binary_mask = self.segment_by_saturation(image)
        
        # Distance transform
        distance_map = self.compute_distance_transform(binary_mask)
        
        # Normalize distance map for visualization
        distance_vis = cv2.normalize(distance_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        distance_vis = cv2.applyColorMap(distance_vis, cv2.COLORMAP_JET)
        
        return {
            'saturation_mask': cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR),
            'distance_transform': distance_vis
        }
    
    def update_marker_parameters(self, **kwargs):
        """Update marker-based detection parameters."""
        marker_params = ['saturation_threshold', 'blur_ksize', 'min_distance_between_peaks', 
                        'peak_threshold_relative', 'radius_multiplier']
        
        for key, value in kwargs.items():
            if key in marker_params and hasattr(self, key):
                setattr(self, key, value)