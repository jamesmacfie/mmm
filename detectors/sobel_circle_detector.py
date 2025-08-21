import cv2
import numpy as np
from typing import Tuple, Dict, List
from .circle_detector import CircleDetector
from scipy import ndimage

class SobelCircleDetector(CircleDetector):
    def __init__(self):
        """Initialize the Sobel + Circle Hybrid Detector (Liam's refinement)."""
        super().__init__()
        
        # Sobel-specific parameters
        self.sobel_ksize = 3  # Sobel kernel size
        self.blur_ksize = 5  # Gaussian blur kernel size
        self.edge_threshold = 50  # Threshold for edge magnitude
        
        # Circle detection parameters (refined for Sobel edges)
        self.circle_dp = 1.2
        self.circle_min_dist = 25
        self.circle_param1 = 50  # Edge threshold for HoughCircles
        self.circle_param2 = 20  # Lower threshold for Sobel-detected edges
        
    def apply_sobel_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Apply Sobel edge detection for preprocessing."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        
        # Apply Sobel filters in X and Y directions
        sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=self.sobel_ksize)
        sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=self.sobel_ksize)
        
        # Compute edge magnitude
        edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Normalize to 0-255 range
        edge_magnitude = np.clip(edge_magnitude, 0, 255).astype(np.uint8)
        
        # Apply threshold to get binary edge image
        _, edge_binary = cv2.threshold(edge_magnitude, self.edge_threshold, 255, cv2.THRESH_BINARY)
        
        return edge_binary
    
    def detect_circles_on_edges(self, edge_image: np.ndarray) -> np.ndarray:
        """Detect circles on the Sobel-processed edge image."""
        # Apply HoughCircles on the edge image
        circles = cv2.HoughCircles(
            edge_image,
            cv2.HOUGH_GRADIENT,
            dp=self.circle_dp,
            minDist=self.circle_min_dist,
            param1=self.circle_param1,
            param2=self.circle_param2,  # Lower threshold since edges are already detected
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            return circles
        
        return np.array([])
    
    def classify_circle_color(self, image: np.ndarray, center: Tuple[int, int], radius: int) -> str:
        """Classify the color of a detected circle with enhanced accuracy."""
        x, y = center
        
        # Create a mask for the circle (slightly smaller to avoid edge artifacts)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        inner_radius = max(1, int(radius * 0.8))  # Use inner 80% to avoid edge effects
        cv2.circle(mask, (x, y), inner_radius, 255, -1)
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Calculate mean color in the circle region
        mean_color = cv2.mean(hsv, mask=mask)[:3]
        
        # Find the best matching color
        best_color = 'unknown'
        best_score = float('inf')
        
        for color_name, ranges in self.color_ranges.items():
            if color_name == 'red':
                # Red has two ranges due to HSV wraparound
                lower1, upper1, lower2, upper2 = ranges
                
                # Calculate distance to first range
                dist1 = sum(min(abs(mean_color[i] - lower1[i]), abs(mean_color[i] - upper1[i])) 
                           for i in range(3) if lower1[i] <= mean_color[i] <= upper1[i])
                if all(lower1[i] <= mean_color[i] <= upper1[i] for i in range(3)):
                    dist1 = 0
                
                # Calculate distance to second range
                dist2 = sum(min(abs(mean_color[i] - lower2[i]), abs(mean_color[i] - upper2[i])) 
                           for i in range(3) if lower2[i] <= mean_color[i] <= upper2[i])
                if all(lower2[i] <= mean_color[i] <= upper2[i] for i in range(3)):
                    dist2 = 0
                
                score = min(dist1, dist2)
            else:
                lower, upper = ranges
                # Calculate distance to color range
                score = sum(max(0, lower[i] - mean_color[i], mean_color[i] - upper[i]) for i in range(3))
            
            if score < best_score:
                best_score = score
                best_color = color_name
        
        # If no good match found, classify as unknown
        if best_score > 50:  # Threshold for unknown classification
            best_color = 'unknown'
        
        return best_color
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Detect and count candies using Sobel + Circle detection (Liam's method).
        
        Returns:
            processed_image: Image with detected circles drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        # Step 1: Apply Sobel edge detection
        edge_image = self.apply_sobel_preprocessing(image)
        
        # Step 2: Detect circles on the edge image
        circles = self.detect_circles_on_edges(edge_image)
        
        # Step 3: Remove duplicates and validate
        if len(circles) > 0:
            # Remove overlapping detections
            circles = self.remove_overlapping_circles(circles)
            
            # Additional validation if strict mode is enabled
            if self.strict_mode:
                validated_circles = []
                for (x, y, r) in circles:
                    if self.validate_candy_region(image, (x, y), r):
                        validated_circles.append((x, y, r))
                circles = np.array(validated_circles) if validated_circles else np.array([])
        
        color_counts = {}
        total_count = 0
        
        # Step 4: Classify colors for each detected circle
        if len(circles) > 0:
            for (x, y, r) in circles:
                # Classify color
                color = self.classify_circle_color(image, (x, y), r)
                
                # Update counts
                color_counts[color] = color_counts.get(color, 0) + 1
                total_count += 1
                
                # Draw the detection
                cv2.circle(output, (x, y), r, (255, 0, 255), 2)  # Magenta for Sobel+Circle
                cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
                
                # Add color label
                cv2.putText(output, color, (x - 20, y - r - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output, total_count, color_counts
    
    def remove_overlapping_circles(self, circles: np.ndarray, overlap_threshold: float = 0.5) -> np.ndarray:
        """Remove overlapping circle detections."""
        if len(circles) <= 1:
            return circles
        
        # Calculate areas
        areas = np.pi * circles[:, 2] ** 2
        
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
            current_circle = circles[current_idx]
            remaining_circles = circles[sorted_indices[1:]]
            
            # Calculate center distances
            distances = np.sqrt(
                (remaining_circles[:, 0] - current_circle[0]) ** 2 +
                (remaining_circles[:, 1] - current_circle[1]) ** 2
            )
            
            # Calculate minimum distance for overlap
            min_distances = (current_circle[2] + remaining_circles[:, 2]) * overlap_threshold
            overlap_ratios = distances / min_distances
            
            # Keep circles that don't overlap significantly
            non_overlapping = overlap_ratios > 1.0
            sorted_indices = sorted_indices[1:][non_overlapping]
        
        return circles[keep]
    
    def get_edge_visualization(self, image: np.ndarray) -> np.ndarray:
        """Get visualization of the Sobel edge detection for debugging."""
        edge_image = self.apply_sobel_preprocessing(image)
        
        # Convert to 3-channel for display
        edge_viz = cv2.cvtColor(edge_image, cv2.COLOR_GRAY2BGR)
        
        return edge_viz
    
    def update_sobel_circle_parameters(self, **kwargs):
        """Update Sobel + Circle specific parameters."""
        sobel_circle_params = ['sobel_ksize', 'blur_ksize', 'edge_threshold', 
                              'circle_dp', 'circle_min_dist', 'circle_param1', 'circle_param2']
        
        for key, value in kwargs.items():
            if key in sobel_circle_params and hasattr(self, key):
                setattr(self, key, value)