"""
Loads the perception models for the arguments from shared_arguments: a SAM 2 family
tracker and an object finder (Molmo 2, or with --local an open-vocabulary detector).
"""
from stretch4_grasping_demo import sam2_utils as sam2
from stretch4_grasping_demo import torch_device


def _device_and_dtype(args):
    device = torch_device.select_device()
    # Remote desktops keep full precision. The robot's integrated GPU needs reduced precision to keep up.
    dtype = torch_device.select_dtype(device, reduced_precision=args.local)
    return device, dtype


def load_tracker(args):
    """Returns a SAM2Tracker for args.sam2_model_id and args.tracking_mode, or None if loading failed."""
    device, dtype = _device_and_dtype(args)
    if args.local:
        print(f"Running perception locally on {torch_device.device_name(device)} ({device}).")
        if device == 'cpu':
            print("WARNING: No GPU found. Perception will be very slow on the CPU. See the README for installing PyTorch with Intel GPU (XPU) support.")
    model, processor = sam2.load_sam2_model(args.sam2_model_id, args.tracking_mode, device, dtype)
    if model is None:
        return None
    return sam2.SAM2Tracker((model, processor), args.tracking_mode)


def load_detector(args):
    """
    Returns an object with detect(rgb_image, object_description, depth_image) -> (point, box, text)
    and a name for display, or None if loading failed.
    """
    if args.local:
        from stretch4_grasping_demo.open_vocab_detector import OpenVocabDetector
        device, dtype = _device_and_dtype(args)
        return OpenVocabDetector(args.detector_model_id, device, dtype)

    from stretch4_grasping_demo import vlm_utils as vlm
    molmo_proc, molmo_model = vlm.load_molmo_model()
    if not molmo_model or not molmo_proc:
        return None
    return vlm.MolmoPointer(molmo_proc, molmo_model)
