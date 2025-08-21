import cv2
import numpy as np
from typing import Tuple, Dict, List
from .circle_detector import CircleDetector

class FloodFillDetector(CircleDetector):
    def __init__(self):
        """Initialize the Flood Fill Detector with color-based approach."""
        super().__init__()
        
        # Parameters specific to flood fill approach
        self.min_area = 150  # Minimum area for a candy region
        self.max_area = 8000  # Maximum area for a candy region
        self.circularity_threshold = 0.3  # How circular the region must be
        self.solidity_threshold = 0.6  # How solid (vs concave) the region must be
        
    def create_color_mask(self, image: np.ndarray, color_name: str) -> np.ndarray:
        """Create a mask for a specific color range."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        if color_name not in self.color_ranges:
            return np.zeros(image.shape[:2], dtype=np.uint8)
        
        ranges = self.color_ranges[color_name]
        
        if color_name == 'red':
            # Red has two ranges due to HSV wraparound
            lower1, upper1, lower2, upper2 = ranges
            mask1 = cv2.inRange(hsv, np.array(lower1), np.array(upper1))
            mask2 = cv2.inRange(hsv, np.array(lower2), np.array(upper2))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            lower, upper = ranges
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        return mask
    
    def analyze_region(self, contour: np.ndarray) -> Tuple[bool, Tuple[int, int], int]:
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
    
    def detect_color_regions(self, image: np.ndarray, color_name: str) -> List[Tuple[int, int, int]]:
        """Detect regions of a specific color using flood fill approach."""
        # Create color mask
        mask = self.create_color_mask(image, color_name)
        
        # Find connected components
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_regions = []
        
        for contour in contours:
            is_valid, center, radius = self.analyze_region(contour)
            
            if is_valid:
                # Additional validation using inherited method if strict mode is enabled
                if self.strict_mode:
                    if not self.validate_candy_region(image, center, radius):
                        continue
                
                valid_regions.append((center[0], center[1], radius))
        
        return valid_regions
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Detect and count candies using flood fill approach.
        
        Returns:
            processed_image: Image with detected regions drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        color_counts = {}
        total_count = 0
        all_detections = []
        
        # Process each color
        for color_name in self.color_ranges.keys():
            regions = self.detect_color_regions(image, color_name)
            
            if regions:
                color_counts[color_name] = len(regions)
                total_count += len(regions)
                
                # Add to all detections with color info
                for x, y, r in regions:
                    all_detections.append((x, y, r, color_name))
        
        # Remove any overlapping detections
        all_detections = self.remove_overlapping_detections(all_detections)
        
        # Recount after removing overlaps
        color_counts = {}
        total_count = 0
        
        # Draw detections
        for x, y, r, color_name in all_detections:
            # Update counts
            color_counts[color_name] = color_counts.get(color_name, 0) + 1
            total_count += 1
            
            # Draw the detection with color-coded outline
            color_bgr = self.get_color_bgr(color_name)
            cv2.circle(output, (x, y), r, color_bgr, 2)
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            
            # Add color label
            cv2.putText(output, color_name, (x - 20, y - r - 10),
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
            'pink': (147, 20, 255)
        }
        return color_map.get(color_name, (255, 255, 255))  # Default to white
    
    def remove_overlapping_detections(self, detections: List[Tuple[int, int, int, str]], 
                                    overlap_threshold: float = 15) -> List[Tuple[int, int, int, str]]:
        """Remove overlapping detections between different colors."""
        if len(detections) <= 1:
            return detections
        
        # Sort by area (larger first)
        detections.sort(key=lambda x: x[2] * x[2], reverse=True)
        
        filtered = []
        for detection in detections:
            x1, y1, r1, color1 = detection
            is_duplicate = False
            
            for x2, y2, r2, color2 in filtered:
                # Calculate distance between centers
                distance = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                
                # If centers are too close, consider it a duplicate
                if distance < overlap_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(detection)
        
        return filtered