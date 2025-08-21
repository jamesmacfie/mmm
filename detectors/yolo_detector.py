import cv2
import numpy as np
from typing import Tuple, Dict, List
from ultralytics import YOLO
from .circle_detector import CircleDetector

class YOLODetector(CircleDetector):
    def __init__(self, model_path: str = "yolov8n.pt"):
        """Initialize the YOLO Detector."""
        super().__init__()
        
        # Load YOLO model
        try:
            self.model = YOLO(model_path)
            self.model_loaded = True
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.model_loaded = False
        
        # Confidence threshold for detections
        self.confidence_threshold = 0.3
        
        # For custom candy detection, we'll focus on detecting circular objects
        # and then apply our color classification
        self.target_classes = ['donut', 'orange', 'apple']  # Objects that might look like candies
        
    def detect_with_yolo(self, image: np.ndarray) -> List[Tuple[int, int, int, float]]:
        """Detect objects using YOLO and filter for candy-like shapes."""
        if not self.model_loaded:
            return []
        
        # Run YOLO detection
        results = self.model(image, conf=self.confidence_threshold)
        
        detections = []
        
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Calculate center and approximate radius
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Use smaller dimension as diameter estimate
                    radius = int(min(width, height) / 2)
                    
                    # Filter by size (candy-like objects)
                    if self.min_radius <= radius <= self.max_radius:
                        detections.append((center_x, center_y, radius, confidence))
        
        return detections
    
    def detect_circular_regions(self, image: np.ndarray) -> List[Tuple[int, int, int]]:
        """
        Use YOLO for general object detection, then apply circle detection
        to find candy-like objects in detected regions.
        """
        if not self.model_loaded:
            # Fallback to circle detection if YOLO fails
            circles = self.detect_circles(image)
            if len(circles) > 0:
                return [(x, y, r) for x, y, r in circles]
            return []
        
        # Get YOLO detections
        yolo_detections = self.detect_with_yolo(image)
        
        # Also get circle detections for comparison
        circle_detections = self.detect_circles(image)
        
        # Combine detections
        all_detections = []
        
        # Add YOLO detections
        for x, y, r, conf in yolo_detections:
            all_detections.append((x, y, r))
        
        # Add circle detections
        if len(circle_detections) > 0:
            for x, y, r in circle_detections:
                all_detections.append((x, y, r))
        
        # Remove duplicates using non-maximum suppression
        return self.remove_duplicate_detections(all_detections)
    
    def remove_duplicate_detections(self, detections: List[Tuple[int, int, int]], 
                                  overlap_threshold: float = 0.5) -> List[Tuple[int, int, int]]:
        """Remove overlapping detections."""
        if len(detections) <= 1:
            return detections
        
        # Convert to numpy array
        detections_array = np.array(detections)
        
        # Calculate areas
        areas = np.pi * detections_array[:, 2] ** 2
        
        # Sort by area (largest first)
        sorted_indices = np.argsort(areas)[::-1]
        
        keep = []
        while len(sorted_indices) > 0:
            # Keep the detection with the largest area
            current_idx = sorted_indices[0]
            keep.append(current_idx)
            
            if len(sorted_indices) == 1:
                break
            
            # Calculate distances to remaining detections
            current_detection = detections_array[current_idx]
            remaining_detections = detections_array[sorted_indices[1:]]
            
            # Calculate center distances
            distances = np.sqrt(
                (remaining_detections[:, 0] - current_detection[0]) ** 2 +
                (remaining_detections[:, 1] - current_detection[1]) ** 2
            )
            
            # Calculate overlap threshold distances
            threshold_distances = (current_detection[2] + remaining_detections[:, 2]) * overlap_threshold
            
            # Keep detections that don't overlap significantly
            non_overlapping = distances > threshold_distances
            sorted_indices = sorted_indices[1:][non_overlapping]
        
        return [detections[i] for i in keep]
    
    def detect_and_count(self, image: np.ndarray) -> Tuple[np.ndarray, int, Dict[str, int]]:
        """
        Advanced detection using YOLO + traditional computer vision.
        
        Returns:
            processed_image: Image with detected circles drawn
            total_count: Total number of candies detected
            color_counts: Dictionary with count per color
        """
        # Make a copy for drawing
        output = image.copy()
        
        # Detect circular regions using YOLO + circle detection
        detections = self.detect_circular_regions(image)
        
        color_counts = {}
        total_count = 0
        
        for (x, y, r) in detections:
            # Classify color using the inherited method
            color = self.classify_color(image, (x, y), r)
            
            # Update counts
            color_counts[color] = color_counts.get(color, 0) + 1
            total_count += 1
            
            # Draw the detection with enhanced visualization
            # Main circle
            cv2.circle(output, (x, y), r, (0, 255, 0), 2)
            # Center point
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            # Confidence ring (for YOLO detections)
            cv2.circle(output, (x, y), r + 3, (255, 0, 255), 1)
            
            # Add color label with background for better visibility
            label = f"{color}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            # Draw background rectangle for text
            cv2.rectangle(output, 
                         (x - label_size[0]//2 - 2, y - r - 25),
                         (x + label_size[0]//2 + 2, y - r - 5),
                         (0, 0, 0), -1)
            
            # Draw text
            cv2.putText(output, label, 
                       (x - label_size[0]//2, y - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output, total_count, color_counts
    
    def update_model(self, model_path: str):
        """Update the YOLO model."""
        try:
            self.model = YOLO(model_path)
            self.model_loaded = True
            return True
        except Exception as e:
            print(f"Error loading new model: {e}")
            return False