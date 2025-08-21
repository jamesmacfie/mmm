import cv2
import numpy as np
from typing import Tuple, Dict, List
from .circle_detector import CircleDetector

class SobelDetector(CircleDetector):
    def __init__(self):
        """Initialize the Sobel Edge Detector with edge-based approach."""
        super().__init__()
        
        # Parameters specific to Sobel approach
        self.min_area = 150  # Minimum area for a candy region
        self.max_area = 8000  # Maximum area for a candy region
        self.circularity_threshold = 0.4  # How circular the region must be
        self.solidity_threshold = 0.6  # How solid (vs concave) the region must be
        
        # Sobel-specific parameters
        self.sobel_ksize = 3  # Sobel kernel size
        self.edge_threshold_low = 50  # Lower threshold for edge magnitude
        self.edge_threshold_high = 150  # Upper threshold for edge magnitude
        self.blur_ksize = 5  # Gaussian blur kernel size
        
    def apply_sobel_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """Apply Sobel edge detection to find edges."""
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
        _, edge_binary = cv2.threshold(edge_magnitude, self.edge_threshold_low, 255, cv2.THRESH_BINARY)
        
        return edge_binary
    
    def process_edges(self, edge_image: np.ndarray) -> np.ndarray:
        """Process edge image to create better contours."""
        # Apply morphological operations to connect edge fragments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # Closing to connect nearby edge fragments
        processed = cv2.morphologyEx(edge_image, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Dilation to strengthen edges
        processed = cv2.dilate(processed, kernel, iterations=1)
        
        # Fill small holes
        kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel_fill, iterations=1)
        
        return processed
    
    def analyze_contour(self, contour: np.ndarray) -> Tuple[bool, Tuple[int, int], int]:
        """Analyze a contour to determine if it's a valid candy."""
        area = cv2.contourArea(contour)
        
        # Filter by area
        if area < self.min_area or area > self.max_area:
            return False, (0, 0), 0
        
        # Calculate circularity
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return False, (0, 0), 0
        
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        if circularity < self.circularity_threshold:
            return False, (0, 0), 0
        
        # Calculate solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return False, (0, 0), 0
        
        solidity = area / hull_area
        
        if solidity < self.solidity_threshold:
            return False, (0, 0), 0
        
        # Get center and radius
        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            return False, (0, 0), 0
        
        cx = int(moments['m10'] / moments['m00'])
        cy = int(moments['m01'] / moments['m00'])
        
        # Calculate approximate radius from area
        radius = int(np.sqrt(area / np.pi))
        
        # Check radius constraints
        if radius < self.min_radius or radius > self.max_radius:
            return False, (0, 0), 0
        
        return True, (cx, cy), radius
    
    def detect_edge_contours(self, image: np.ndarray) -> List[Tuple[int, int, int]]:
        """Detect circular contours using Sobel edge detection."""
        # Apply Sobel edge detection
        edge_image = self.apply_sobel_edge_detection(image)
        
        # Process edges to improve contour detection
        processed_edges = self.process_edges(edge_image)
        
        # Find contours
        contours, _ = cv2.findContours(processed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_detections = []
        
        for contour in contours:
            is_valid, center, radius = self.analyze_contour(contour)
            
            if is_valid:
                # Additional validation using inherited method if strict mode is enabled
                if self.strict_mode:
                    if not self.validate_candy_region(image, center, radius):
                        continue
                
                valid_detections.append((center[0], center[1], radius))
        
        return valid_detections
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Detect and count candies using Sobel edge detection.
        
        Returns:
            processed_image: Image with detected regions drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        # Detect circular regions using Sobel edges
        detections = self.detect_edge_contours(image)
        
        # Remove overlapping detections
        detections = self.remove_duplicate_detections(detections)
        
        color_counts = {}
        total_count = 0
        
        # Classify colors and draw detections
        for x, y, r in detections:
            # Classify color using inherited method
            color = self.classify_color(image, (x, y), r)
            
            # Update counts
            color_counts[color] = color_counts.get(color, 0) + 1
            total_count += 1
            
            # Draw the detection
            cv2.circle(output, (x, y), r, (0, 255, 255), 2)  # Yellow for Sobel detections
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            
            # Add color label
            cv2.putText(output, color, (x - 20, y - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output, total_count, color_counts
    
    def remove_duplicate_detections(self, detections: List[Tuple[int, int, int]], 
                                  overlap_threshold: float = 20) -> List[Tuple[int, int, int]]:
        """Remove overlapping detections."""
        if len(detections) <= 1:
            return detections
        
        # Sort by radius (larger first)
        detections.sort(key=lambda x: x[2], reverse=True)
        
        filtered = []
        for detection in detections:
            x1, y1, r1 = detection
            is_duplicate = False
            
            for x2, y2, r2 in filtered:
                # Calculate distance between centers
                distance = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                
                # If centers are too close, consider it a duplicate
                if distance < overlap_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(detection)
        
        return filtered
    
    def get_edge_visualization(self, image: np.ndarray) -> np.ndarray:
        """Get visualization of the edge detection process for debugging."""
        edge_image = self.apply_sobel_edge_detection(image)
        processed_edges = self.process_edges(edge_image)
        
        # Convert to 3-channel for display
        edge_viz = cv2.cvtColor(processed_edges, cv2.COLOR_GRAY2BGR)
        
        return edge_viz
    
    def update_sobel_parameters(self, **kwargs):
        """Update Sobel-specific parameters."""
        sobel_params = ['sobel_ksize', 'edge_threshold_low', 'edge_threshold_high', 'blur_ksize']
        
        for key, value in kwargs.items():
            if key in sobel_params and hasattr(self, key):
                setattr(self, key, value)