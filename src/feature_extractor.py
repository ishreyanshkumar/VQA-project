import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torchvision
import os

# Import Detectron2 components
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
import detectron2.data.transforms as T

def load_feature_model(cfg_file, weights_file, device_str='cpu'):
    """
    Loads and builds the Detectron2 feature extraction model based on the
    provided config and weights.
    """
    try:
        cfg = get_cfg()
        cfg.merge_from_file(cfg_file)
        cfg.MODEL.WEIGHTS = weights_file
        cfg.MODEL.DEVICE = device_str
        
        # Set feature extraction parameters (must match original training logic)
        MAX_FEATURES = 100
        cfg.MODEL.RPN.POST_NMS_TOPK_TEST = MAX_FEATURES
        cfg.MODEL.ROI_HEADS.DETECTIONS_PER_IMAGE = MAX_FEATURES
        
        model = build_model(cfg)
        model.eval()
        checkpointer = DetectionCheckpointer(model)
        checkpointer.load(cfg.MODEL.WEIGHTS)
        return model, cfg
    except Exception as e:
        # Provide a specific import error message if loading fails
        raise ImportError(f"Failed to load Detectron2 model/config: {e}. Check paths and Detectron2 installation.")


def extract_features(model, cfg, image_path, max_features):
    """
    Extracts adaptive K visual features (2048-dim) from the image using the 
    Detectron2 model. Returns normalized features and their bounding boxes.
    """
    
    # Get thresholds from config
    CONF_THRESHOLD = 0.3
    NMS_THRESHOLD = cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST
    
    # --- Image Preprocessing ---
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
        
    height, width = original_image.shape[:2]
    
    transform_gen = T.ResizeShortestEdge(
        [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], 
        cfg.INPUT.MAX_SIZE_TEST
    )
    image = transform_gen.get_transform(original_image).apply_image(original_image)
    image_tensor = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))
    image_tensor = image_tensor.to(cfg.MODEL.DEVICE)
    
    inputs = [{"image": image_tensor, "height": height, "width": width}]
    
    # --- Feature Extraction ---
    with torch.no_grad():
        images = model.preprocess_image(inputs)
        features = model.backbone(images.tensor)
        proposals, _ = model.proposal_generator(images, features, None)
        
        top_proposals_boxes = proposals[0].proposal_boxes[:max_features]

        box_features_pooled = model.roi_heads.pooler(
            [features[f] for f in model.roi_heads.in_features], [top_proposals_boxes]
        )
        
        extracted_features = model.roi_heads.res5(box_features_pooled)
        final_features = torch.mean(extracted_features, dim=(2, 3)) 
        
        # --- Get Scores, Apply Deltas, and Perform NMS ---
        predictions = model.roi_heads.box_predictor(final_features)
        scores, proposal_deltas = predictions
        probabilities = torch.nn.functional.softmax(scores, dim=1)
        rpn_boxes = top_proposals_boxes.tensor
        box_transform = model.roi_heads.box2box_transform
        
        if proposal_deltas.shape[1] > 4:
            max_probs, max_classes = probabilities[:, 1:].max(dim=1)
            proposal_deltas = proposal_deltas.view(max_features, -1, 4) 
            class_indices = max_classes.view(max_features, 1, 1).expand(max_features, 1, 4)
            proposal_deltas = proposal_deltas.gather(1, class_indices).squeeze(1)
        
        refined_boxes = box_transform.apply_deltas(proposal_deltas, rpn_boxes)
        max_scores, max_classes = probabilities[:, 1:].max(dim=1) 
        
        keep_thresh = max_scores > CONF_THRESHOLD
        
        filtered_boxes = refined_boxes[keep_thresh]
        filtered_scores = max_scores[keep_thresh]
        filtered_features = final_features[keep_thresh]
        
        keep_nms = torchvision.ops.nms(filtered_boxes, filtered_scores, NMS_THRESHOLD)
        
        adaptive_features = filtered_features[keep_nms]
        adaptive_boxes = filtered_boxes[keep_nms]
        
        # --- Scale boxes to original image coordinates ---
        new_height, new_width = image_tensor.shape[1:3]
        scale_x = width / new_width
        scale_y = height / new_height
        
        final_boxes = adaptive_boxes.clone()
        final_boxes[:, 0] *= scale_x
        final_boxes[:, 1] *= scale_y
        final_boxes[:, 2] *= scale_x
        final_boxes[:, 3] *= scale_y
        
        # Clamp boxes to be within image dimensions
        final_boxes[:, 0] = torch.clamp(final_boxes[:, 0], min=0, max=width)
        final_boxes[:, 1] = torch.clamp(final_boxes[:, 1], min=0, max=height)
        final_boxes[:, 2] = torch.clamp(final_boxes[:, 2], min=0, max=width)
        final_boxes[:, 3] = torch.clamp(final_boxes[:, 3], min=0, max=height)
        
        return adaptive_features.cpu().numpy(), final_boxes.cpu().numpy()

def get_visualization_image(image_path, boxes):
    """
    Draws the extracted bounding boxes on the original image and returns a plt Figure.
    """
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert for matplotlib
    
    # Create a figure that is appropriate for Streamlit display
    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(img)
    ax.set_title(f"Bottom-Up Attention: {len(boxes)} Features Identified")
    ax.axis('off')
    
    for box in boxes:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle(
            (x1, y1), (x2 - x1), (y2 - y1), 
            linewidth=2, edgecolor='lime', facecolor='none', alpha=0.7
        )
        ax.add_patch(rect)
        
    return fig