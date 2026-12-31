import os
os.environ["TQDM_DISABLE"] = "1"
import cv2
import numpy as np
import torch

from stretch4_grasping_demo.torch_device import select_device

def load_sam2_model(model_id, tracking_mode, device=None, dtype=torch.float32):
    """
    Loads a SAM 2 family model and its processor from Hugging Face. Besides SAM 2 / 2.1
    checkpoints, this accepts EdgeTAM checkpoints (such as yonigozlan/EdgeTAM-hf), a
    lighter on-device variant of SAM 2 with the same interface.
    """
    from transformers import AutoConfig
    device = device or select_device()
    model_type = AutoConfig.from_pretrained(model_id).model_type
    is_edgetam = model_type.startswith('edgetam')
    family = 'EdgeTAM' if is_edgetam else 'SAM 2.1'
    print(f"Loading {family} from Hugging Face ({model_id}) using {tracking_mode} mode on {device} ({dtype})...")

    if tracking_mode == 'image':
        from transformers import Sam2Model, Sam2Processor, EdgeTamModel
        model_class = EdgeTamModel if is_edgetam else Sam2Model
        try:
            sam2_model = model_class.from_pretrained(model_id, dtype=dtype).to(device).eval()
            sam2_processor = Sam2Processor.from_pretrained(model_id)
            return sam2_model, sam2_processor
        except Exception as e:
            print(f"Failed to load {family} Image Model: {e}")
            return None, None

    elif tracking_mode in ['video', 'camera']:
        from transformers import Sam2VideoModel, Sam2VideoProcessor, EdgeTamVideoModel
        model_class = EdgeTamVideoModel if is_edgetam else Sam2VideoModel
        try:
            sam2_model = model_class.from_pretrained(model_id, dtype=dtype).to(device).eval()
            sam2_processor = Sam2VideoProcessor.from_pretrained(model_id)
            return sam2_model, sam2_processor
        except Exception as e:
            print(f"Failed to load {family} Video Model: {e}")
            print("Falling back to image mode...")
            return load_sam2_model(model_id, 'image', device, dtype)

    return None, None

class SAM2Tracker:
    def __init__(self, predictor, tracking_mode, model=None):
        # We overload the arguments so we can pass (model, processor) or (processor)
        # Note: In visually_servo_gripper.py, it expects `tracker = SAM2Tracker(predictor, args.tracking_mode)`
        # We will assume `predictor` is a tuple of (model, processor) here.
        if isinstance(predictor, tuple) and len(predictor) == 2:
            self.model = predictor[0]
            self.processor = predictor[1]
        else:
            self.model = model
            self.processor = predictor
            
        self.tracking_mode = tracking_mode
        # Run on whichever device and precision the model was loaded with.
        first_param = next(self.model.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype
        
        self.last_mask = None
        
        # specific to video mode
        self.video_inference_session = None
        self.video_frame_idx = 0
        
    def _preprocess(self, **kwargs):
        # The fast image processors can resize and normalize on the GPU, which is much
        # faster than doing it on the robot's busy CPU.
        inputs = self.processor(return_tensors="pt", device=self.device, **kwargs).to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        return inputs

    def initialize_tracking(self, rgb_image, point, box=None):
        """
        Starts tracking the object at pixel point (x, y). If box (x_min, y_min, x_max, y_max)
        is given, it prompts the segmentation instead of point, which is more reliable
        for objects whose center pixel is not on the object.
        """
        if box is not None:
            prompt = {'input_boxes': [[[float(v) for v in box]]]}
        else:
            prompt = {'input_points': [[[[float(point[0]), float(point[1])]]]], 'input_labels': [[[1]]]}

        if self.tracking_mode == 'image':
            inputs = self._preprocess(images=rgb_image, **prompt)
            with torch.no_grad():
                outputs = self.model(**inputs)
            self.last_mask = (outputs.pred_masks[0, 0, 0] > 0.0).cpu().numpy().squeeze()
            
        elif self.tracking_mode in ['video', 'camera']:
            self.video_frame_idx = 0
            self.video_inference_session = self.processor.init_video_session(inference_device=self.device, dtype=self.dtype)
            
            inputs = self._preprocess(images=[rgb_image])
            pixel_values = inputs["pixel_values"][0]
            
            self.video_inference_session.add_new_frame(pixel_values, frame_idx=self.video_frame_idx)
            
            # Add points to the session
            self.processor.process_new_points_or_boxes_for_video_frame(
                self.video_inference_session,
                frame_idx=self.video_frame_idx,
                obj_ids=[1],
                original_size=rgb_image.shape[:2],
                **prompt
            )
            
            # Propagate to get the mask
            with torch.no_grad():
                generator = self.model.propagate_in_video_iterator(self.video_inference_session, start_frame_idx=self.video_frame_idx, max_frame_num_to_track=1)
                for output in generator:
                    masks = self.processor.post_process_masks(
                        [output.pred_masks], 
                        original_sizes=[rgb_image.shape[:2]]
                    )
                    self.last_mask = (masks[0][0] > 0.0).cpu().numpy().squeeze()
                    break
        
        return self.last_mask

    def update_tracking(self, rgb_image):
        """
        Updates the tracker with a new frame.
        Returns: last_mask, target_lost (boolean)
        """
        target_lost = False
        H, W = rgb_image.shape[:2]
        
        if self.tracking_mode == 'image':
            y, x = np.where(self.last_mask > 0)
            
            if len(y) < 10:
                target_lost = True
            else:
                x_min, x_max = x.min(), x.max()
                y_min, y_max = y.min(), y.max()
                margin = 15
                x_min, x_max = max(0, x_min - margin), min(W, x_max + margin)
                y_min, y_max = max(0, y_min - margin), min(H, y_max + margin)
                
                input_boxes = [[[[float(x_min), float(y_min), float(x_max), float(y_max)]]]]
                
                inputs = self._preprocess(images=rgb_image, input_boxes=input_boxes)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                self.last_mask = (outputs.pred_masks[0, 0, 0] > 0.0).cpu().numpy().squeeze()
                
                if np.sum(self.last_mask) < 20:
                    target_lost = True
                    
        elif self.tracking_mode in ['video', 'camera']:
            self.video_frame_idx += 1
            
            inputs = self._preprocess(images=[rgb_image])
            pixel_values = inputs["pixel_values"][0]
            
            self.video_inference_session.add_new_frame(pixel_values, frame_idx=self.video_frame_idx)
            
            with torch.no_grad():
                generator = self.model.propagate_in_video_iterator(self.video_inference_session, start_frame_idx=self.video_frame_idx, max_frame_num_to_track=1)
                for output in generator:
                    masks = self.processor.post_process_masks(
                        [output.pred_masks], 
                        original_sizes=[rgb_image.shape[:2]]
                    )
                    self.last_mask = (masks[0][0] > 0.0).cpu().numpy().squeeze()
                    break
                generator.close()  # Force generator cleanup
                    
            if np.sum(self.last_mask) < 20:
                target_lost = True

            # Prune video inference session history to prevent memory leak
            session = self.video_inference_session
            history_limit = 32
            
            # Keep keys in processed_frames to preserve session.num_frames / dictionary length,
            # but replace old heavy frame tensors with None to free GPU memory.
            if session.processed_frames:
                for k in list(session.processed_frames.keys()):
                    if k < self.video_frame_idx:
                        session.processed_frames[k] = None
                
            # Keep only the last 16 frames of outputs/histories
            for obj_idx in list(session.output_dict_per_obj.keys()):
                non_cond = session.output_dict_per_obj[obj_idx]["non_cond_frame_outputs"]
                keys_to_delete = [k for k in non_cond.keys() if k < self.video_frame_idx - history_limit]
                for k in keys_to_delete:
                    non_cond.pop(k, None)
                    
                tracked = session.frames_tracked_per_obj[obj_idx]
                keys_to_delete = [k for k in tracked.keys() if k < self.video_frame_idx - history_limit]
                for k in keys_to_delete:
                    tracked.pop(k, None)

        return self.last_mask, target_lost
