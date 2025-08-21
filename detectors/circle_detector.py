import cv2
import numpy as np
from typing import Tuple, Dict

class CircleDetector:
    def __init__(self):
        """Initialize the Circle Detector with default parameters."""
        # HoughCircles parameters - optimized for candy detection
        self.dp = 1.2  # Inverse ratio of accumulator resolution
        self.min_dist = 25  # Minimum distance between circle centers
        self.param1 = 60  # Upper threshold for edge detection (increased for better edge filtering)
        self.param2 = 35  # Accumulator threshold for center detection (increased to reduce false positives)
        self.min_radius = 8  # Minimum radius for candies
        self.max_radius = 50  # Maximum radius for candies
        
        # Strict mode for noisy backgrounds
        self.strict_mode = False
        
        # Expanded color ranges for better detection (HSV)
        # More forgiving ranges to handle lighting variations
        self.color_ranges = {
            'red': [(0, 30, 30), (15, 255, 255), (165, 30, 30), (180, 255, 255)],
            'orange': [(8, 30, 30), (30, 255, 255)],
            'yellow': [(20, 30, 30), (45, 255, 255)],
            'green': [(35, 30, 30), (90, 255, 255)],
            'blue': [(85, 30, 30), (130, 255, 255)],
            'purple': [(120, 30, 30), (160, 255, 255)],
            'brown': [(5, 30, 20), (25, 255, 200)],
            'pink': [(150, 30, 30), (175, 255, 255)]
        }
        
        # Ellipse detection parameters
        self.enable_ellipse_detection = True
        self.min_ellipse_area = 200
        self.max_ellipse_area = 8000
        self.aspect_ratio_tolerance = 0.4  # How oval-shaped we allow (0=perfect circle, 1=any ratio)
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess the image for better circle detection."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to preserve edges while reducing noise
        filtered = cv2.bilateralFilter(gray, 11, 50, 50)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(filtered)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(enhanced, (9, 9), 2)
        
        return blurred
    
    def detect_circles(self, image: np.ndarray) -> np.ndarray:
        """Detect circles in the preprocessed image."""
        preprocessed = self.preprocess_image(image)
        
        # Detect circles using HoughCircles
        circles = cv2.HoughCircles(
            preprocessed,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            return circles
        
        return np.array([])
    
    def detect_ellipses(self, image: np.ndarray) -> list:
        """Detect elliptical shapes (angled candies) using contour detection."""
        ellipses = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to preserve edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Apply adaptive threshold for better edge detection
        thresh = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Filter by area
            area = cv2.contourArea(contour)
            if area < self.min_ellipse_area or area > self.max_ellipse_area:
                continue
            
            # Need at least 5 points to fit an ellipse
            if len(contour) >= 5:
                try:
                    # Fit an ellipse to the contour
                    ellipse = cv2.fitEllipse(contour)
                    (center_x, center_y), (width, height), angle = ellipse
                    
                    # Calculate aspect ratio
                    if width > 0 and height > 0:
                        aspect_ratio = min(width, height) / max(width, height)
                        
                        # Filter based on aspect ratio (how circular it is)
                        if aspect_ratio > (1 - self.aspect_ratio_tolerance):
                            # Convert to circle-like format (x, y, radius)
                            radius = int((width + height) / 4)  # Average radius
                            
                            # Check size constraints
                            if self.min_radius <= radius <= self.max_radius:
                                ellipses.append((int(center_x), int(center_y), radius))
                except:
                    # fitEllipse can fail on some contours
                    continue
        
        return ellipses
    
    def validate_candy_region(self, image: np.ndarray, center: Tuple[int, int], radius: int) -> bool:
        """Validate if a detected region is actually a candy based on various criteria."""
        x, y = center
        
        # Check bounds
        if x - radius < 0 or y - radius < 0 or x + radius >= image.shape[1] or y + radius >= image.shape[0]:
            return False
        
        # Create a mask for the circle
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), radius, 255, -1)
        
        # Check color consistency within the region
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masked_hsv = cv2.bitwise_and(hsv, hsv, mask=mask)
        
        # Calculate standard deviation of color values in the region
        non_zero_pixels = masked_hsv[mask > 0]
        if len(non_zero_pixels) == 0:
            return False
        
        # Check color variance - candies should have relatively uniform color
        std_hue = np.std(non_zero_pixels[:, 0])
        std_sat = np.std(non_zero_pixels[:, 1])
        std_val = np.std(non_zero_pixels[:, 2])
        
        # Candies typically have consistent color (low variance)
        # But allow some variance for shadows and highlights
        if self.strict_mode:
            # Stricter thresholds for noisy backgrounds
            if std_hue > 25 or std_sat > 50 or std_val > 50:
                return False
        else:
            if std_hue > 40 or std_sat > 80 or std_val > 80:
                return False
        
        # Check edge strength - candies should have strong edges
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Create a slightly larger mask for edge detection
        edge_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(edge_mask, (x, y), radius + 2, 255, 4)
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150)
        masked_edges = cv2.bitwise_and(edges, edges, mask=edge_mask)
        
        # Count edge pixels
        edge_pixels = np.sum(masked_edges > 0)
        expected_circumference = 2 * np.pi * radius
        
        # Should have at least 30% of expected circumference as edge pixels
        min_edge_ratio = 0.4 if self.strict_mode else 0.3
        if edge_pixels < expected_circumference * min_edge_ratio:
            return False
        
        # Check for minimum saturation (to avoid detecting grayscale/background objects)
        mean_saturation = np.mean(non_zero_pixels[:, 1])
        min_saturation = 40 if self.strict_mode else 30
        if mean_saturation < min_saturation:  # Low saturation indicates not a colorful candy
            return False
        
        return True
    
    def classify_color(self, image: np.ndarray, center: Tuple[int, int], radius: int) -> str:
        """Classify the color of a detected circle."""
        x, y = center
        
        # Create a mask for the circle
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), radius, 255, -1)
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Calculate mean color in the circle region
        mean_color = cv2.mean(hsv, mask=mask)[:3]
        
        # Find the best matching color
        best_color = 'unknown'
        for color_name, ranges in self.color_ranges.items():
            if color_name == 'red':
                # Red has two ranges due to HSV wraparound
                lower1, upper1, lower2, upper2 = ranges
                in_range1 = all(lower1[i] <= mean_color[i] <= upper1[i] for i in range(3))
                in_range2 = all(lower2[i] <= mean_color[i] <= upper2[i] for i in range(3))
                if in_range1 or in_range2:
                    best_color = color_name
                    break
            else:
                lower, upper = ranges
                if all(lower[i] <= mean_color[i] <= upper[i] for i in range(3)):
                    best_color = color_name
                    break
        
        return best_color
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Detect and count candies in the image using both circle and ellipse detection.
        
        Returns:
            processed_image: Image with detected shapes drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        # Detect circles
        circles = self.detect_circles(image)
        
        # Detect ellipses (for angled candies)
        all_detections = []
        
        # Add circle detections
        if len(circles) > 0:
            for (x, y, r) in circles:
                all_detections.append((x, y, r, 'circle'))
        
        # Add ellipse detections if enabled
        if self.enable_ellipse_detection:
            ellipses = self.detect_ellipses(image)
            for (x, y, r) in ellipses:
                all_detections.append((x, y, r, 'ellipse'))
        
        # Remove duplicate detections (same candy detected as both circle and ellipse)
        all_detections = self.remove_duplicates(all_detections)
        
        color_counts = {}
        total_count = 0
        
        for detection in all_detections:
            x, y, r, shape_type = detection
            
            # Validate that this is actually a candy and not background noise
            if not self.validate_candy_region(image, (x, y), r):
                continue
            
            # Classify color
            color = self.classify_color(image, (x, y), r)
            
            # Update counts
            color_counts[color] = color_counts.get(color, 0) + 1
            total_count += 1
            
            # Draw based on detection type
            if shape_type == 'ellipse':
                # Draw with different color for ellipse detections
                cv2.circle(output, (x, y), r, (255, 165, 0), 2)  # Orange for ellipses
            else:
                cv2.circle(output, (x, y), r, (0, 255, 0), 2)  # Green for circles
            
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            
            # Add color label
            cv2.putText(output, color, (x - 20, y - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output, total_count, color_counts
    
    def remove_duplicates(self, detections: list, overlap_threshold: float = 20) -> list:
        """Remove duplicate detections that are too close together."""
        if len(detections) <= 1:
            return detections
        
        # Sort by radius (larger first)
        detections.sort(key=lambda x: x[2], reverse=True)
        
        filtered = []
        for detection in detections:
            x1, y1, r1, type1 = detection
            is_duplicate = False
            
            for x2, y2, r2, type2 in filtered:
                # Calculate distance between centers
                distance = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                
                # If centers are too close, consider it a duplicate
                if distance < overlap_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(detection)
        
        return filtered
    
    def update_parameters(self, **kwargs):
        """Update detection parameters."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)