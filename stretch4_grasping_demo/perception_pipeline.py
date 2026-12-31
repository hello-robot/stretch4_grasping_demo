import numpy as np
from stretch4_grasping_demo import vlm_utils as vlm
from stretch4_grasping_demo import sam2_utils as sam2
from stretch4_compliant_gripper import gripper_camera as gc
from stretch4_grasping_demo import visual_servo_fsm_params as vp
from stretch4_grasping_demo.perception_utils import get_median_object_depth

class PerceptionPipeline:
    def __init__(self, tracker, grasp_estimator, detector, args):
        """detector finds the target object: a vlm_utils.MolmoPointer or an open_vocab_detector.OpenVocabDetector."""
        self.tracker = tracker
        self.grasp_estimator = grasp_estimator
        self.detector = detector
        self.args = args

    def run_object_detection(self, rgb_image, object_description, depth_image=None):
        """
        Returns (target_point, target_box, pt_scaled, text): the target pixel and box (the box is
        None for Molmo 2), the target pixel scaled for display, and the detector's response.
        """
        target_point, target_box, generated_text = self.detector.detect(rgb_image, object_description, depth_image)
        print(f"[FIND_OBJECT] {self.detector.name} response: {generated_text}")

        pt_scaled = None
        if target_point is not None:
            pt_scaled = (int(target_point[0] * self.args.display_scale), int(target_point[1] * self.args.display_scale))
        return target_point, target_box, pt_scaled, generated_text

    def update_tracking_and_grasp(self, fsm, rgb_image, depth_image, rgb_camera_info, H, W):
        last_mask, target_lost = self.tracker.update_tracking(rgb_image)
        if target_lost:
            return None, True, None

        target_grasp = None
        _, centroid = vlm.compute_look_at_rot_velocities(last_mask, W, H, vp.KP_YAW, vp.KP_PITCH, image_servo_mode='image_center_to_object') if getattr(vlm, 'compute_look_at_rot_velocities', None) else (None, None)
        if centroid is None:
            from stretch4_grasping_demo.perception_utils import compute_look_at_rot_velocities
            _, centroid = compute_look_at_rot_velocities(last_mask, W, H, vp.KP_YAW, vp.KP_PITCH, image_servo_mode='image_center_to_object')
        
        median_depth = get_median_object_depth(last_mask, depth_image)
        
        if self.grasp_estimator is not None and median_depth is not None:
            object_center_3d = gc.pixel_to_3d(centroid, median_depth, rgb_camera_info)
            target_grasp = self.grasp_estimator.estimate(last_mask, depth_image, rgb_camera_info, object_center_3d)

            if target_grasp is not None:
                if fsm.current_state in [fsm.current_state.ALIGN_GRASP, fsm.current_state.PRE_GRASP]:
                    fsm.reference_y_3d = target_grasp.center_3d[1]
                    import copy
                    fsm.last_good_target_grasp = copy.deepcopy(target_grasp)
                
                elif fsm.current_state in [fsm.current_state.APPROACH_GRASP, fsm.current_state.EXECUTE_GRASP, fsm.current_state.LIFT_OBJECT, fsm.current_state.RETRACT_GRASP] and hasattr(fsm, 'reference_y_3d'):
                    fy = rgb_camera_info['camera_matrix'][1, 1]
                    cy_img = rgb_camera_info['camera_matrix'][1, 2]
                    
                    y_pixel = (fsm.reference_y_3d * fy / median_depth) + cy_img
                    y_pixel_int = int(np.round(y_pixel))
                    y_pixel_int = np.clip(y_pixel_int, 0, H - 1)
                    
                    mask_2d = last_mask.squeeze()
                    row_pixels = np.where(mask_2d[y_pixel_int, :] > 0)[0]
                    
                    if len(row_pixels) == 0:
                        if hasattr(fsm, 'last_good_target_grasp'):
                            cx, cy = gc.pixel_from_3d(fsm.last_good_target_grasp.center_3d, rgb_camera_info)
                            new_center_3d = gc.pixel_to_3d((cx, cy), median_depth, rgb_camera_info)
                            shift_3d = new_center_3d - fsm.last_good_target_grasp.center_3d
                            
                            target_grasp.center_3d = new_center_3d
                            target_grasp.left_contact_3d = fsm.last_good_target_grasp.left_contact_3d + shift_3d
                            target_grasp.right_contact_3d = fsm.last_good_target_grasp.right_contact_3d + shift_3d
                            target_grasp.grasp_width = fsm.last_good_target_grasp.grasp_width
                            target_grasp.grasp_axis_3d = fsm.last_good_target_grasp.grasp_axis_3d
                    else:
                        left_x = row_pixels[0]
                        right_x = row_pixels[-1]
                        center_x = (left_x + right_x) / 2.0
                        
                        if depth_image is not None:
                            left_depth = depth_image[y_pixel_int, left_x] / 1000.0
                            right_depth = depth_image[y_pixel_int, right_x] / 1000.0
                            center_depth = depth_image[y_pixel_int, int(center_x)] / 1000.0
                            
                            if left_depth <= 0.0: left_depth = median_depth
                            if right_depth <= 0.0: right_depth = median_depth
                            if center_depth <= 0.0: center_depth = median_depth
                        else:
                            left_depth = right_depth = center_depth = median_depth

                        new_center_3d = gc.pixel_to_3d((center_x, y_pixel_int), center_depth, rgb_camera_info)
                        left_contact_3d = gc.pixel_to_3d((left_x, y_pixel_int), left_depth, rgb_camera_info)
                        right_contact_3d = gc.pixel_to_3d((right_x, y_pixel_int), right_depth, rgb_camera_info)
                        
                        grasp_axis_3d = right_contact_3d - left_contact_3d
                        width = np.linalg.norm(grasp_axis_3d)
                        if width > 1e-4:
                            grasp_axis_3d = grasp_axis_3d / width
                        else:
                            grasp_axis_3d = target_grasp.grasp_axis_3d
                        
                        if hasattr(fsm, 'last_good_target_grasp'):
                            fsm.last_good_target_grasp.center_3d = new_center_3d
                            fsm.last_good_target_grasp.left_contact_3d = left_contact_3d
                            fsm.last_good_target_grasp.right_contact_3d = right_contact_3d
                            fsm.last_good_target_grasp.grasp_width = width
                            fsm.last_good_target_grasp.grasp_axis_3d = grasp_axis_3d
                    
                    if hasattr(fsm, 'last_good_target_grasp'):
                        target_grasp.center_3d = fsm.last_good_target_grasp.center_3d
                        target_grasp.left_contact_3d = fsm.last_good_target_grasp.left_contact_3d
                        target_grasp.right_contact_3d = fsm.last_good_target_grasp.right_contact_3d
                        target_grasp.grasp_width = fsm.last_good_target_grasp.grasp_width
                        target_grasp.grasp_axis_3d = fsm.last_good_target_grasp.grasp_axis_3d

        return last_mask, False, target_grasp
