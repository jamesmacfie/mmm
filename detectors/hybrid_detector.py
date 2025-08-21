import cv2
import numpy as np
from typing import Tuple, Dict, List
from .circle_detector import CircleDetector

class HybridDetector(CircleDetector):
    def __init__(self):
        """Initialize the Hybrid Detector with enhanced parameters."""
        super().__init__()
        
        # Additional parameters for contour detection
        self.min_contour_area = 200
        self.max_contour_area = 8000
        self.circularity_threshold = 0.4  # Lowered to detect more oval shapes
        self.solidity_threshold = 0.6  # Lowered for more tolerance
        
    def detect_contours(self, image: np.ndarray) -> List[np.ndarray]:
        """Detect circular contours in the image."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Morphological operations to clean up the image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return contours
    
    def filter_circular_contours(self, contours: List[np.ndarray]) -> List[Tuple[int, int, int]]:
        """Filter contours to find circular candy-like shapes."""
        circles = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if area < self.min_contour_area or area > self.max_contour_area:
                continue
            
            # Calculate perimeter and circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
                
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Filter by circularity
            if circularity < self.circularity_threshold:
                continue
            
            # Calculate solidity (convexity)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
                
            solidity = area / hull_area
            
            # Filter by solidity
            if solidity < self.solidity_threshold:
                continue
            
            # Get enclosing circle
            (x, y), radius = cv2.minEnclosingCircle(contour)
            
            # Additional size check
            if radius < self.min_radius or radius > self.max_radius:
                continue
            
            circles.append((int(x), int(y), int(radius)))
        
        return circles
    
    def non_maximum_suppression(self, circles: List[Tuple[int, int, int]], overlap_threshold: float = 0.3) -> List[Tuple[int, int, int]]:
        """Apply non-maximum suppression to remove overlapping detections."""
        if len(circles) == 0:
            return []
        
        # Convert to numpy array for easier processing
        circles_array = np.array(circles)
        
        # Calculate areas
        areas = np.pi * circles_array[:, 2] ** 2
        
        # Sort by area (largest first)
        sorted_indices = np.argsort(areas)[::-1]
        
        keep = []
        while len(sorted_indices) > 0:
            # Keep the circle with the largest area
            current_idx = sorted_indices[0]
            keep.append(current_idx)
            
            if len(sorted_indices) == 1:
                break
            
            # Calculate distances to remaining circles
            current_circle = circles_array[current_idx]
            remaining_circles = circles_array[sorted_indices[1:]]
            
            # Calculate center distances
            distances = np.sqrt(
                (remaining_circles[:, 0] - current_circle[0]) ** 2 +
                (remaining_circles[:, 1] - current_circle[1]) ** 2
            )
            
            # Calculate minimum distance for overlap
            min_distances = current_circle[2] + remaining_circles[:, 2]
            overlap_ratios = distances / min_distances
            
            # Keep circles that don't overlap significantly
            non_overlapping = overlap_ratios > overlap_threshold
            sorted_indices = sorted_indices[1:][non_overlapping]
        
        return [circles[i] for i in keep]
    
    def merge_detections(self, hough_circles: np.ndarray, contour_circles: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
        """Merge results from HoughCircles and contour detection."""
        all_circles = []
        
        # Add HoughCircles results
        if len(hough_circles) > 0:
            for (x, y, r) in hough_circles:
                all_circles.append((x, y, r))
        
        # Add contour-based circles
        all_circles.extend(contour_circles)
        
        # Apply non-maximum suppression to merged results
        final_circles = self.non_maximum_suppression(all_circles)
        
        return final_circles
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Enhanced detection combining HoughCircles and contour analysis.
        
        Returns:
            processed_image: Image with detected circles drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        # Method 1: HoughCircles detection
        hough_circles = self.detect_circles(image)
        
        # Method 2: Contour-based detection
        contours = self.detect_contours(image)
        contour_circles = self.filter_circular_contours(contours)
        
        # Merge and deduplicate results
        final_circles = self.merge_detections(hough_circles, contour_circles)
        
        color_counts = {}
        total_count = 0
        
        for (x, y, r) in final_circles:
            # Classify color
            color = self.classify_color(image, (x, y), r)
            
            # Update counts
            color_counts[color] = color_counts.get(color, 0) + 1
            total_count += 1
            
            # Draw the circle and center
            cv2.circle(output, (x, y), r, (0, 255, 0), 2)
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            
            # Add color label
            cv2.putText(output, color, (x - 20, y - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add confidence indicator (circle thickness based on detection method)
            # Thicker circle for high-confidence detections
            cv2.circle(output, (x, y), r + 2, (255, 255, 0), 1)
        
        return output, total_count, color_counts