import torch


def select_device():
    """
    Returns the best available PyTorch device: an NVIDIA GPU ('cuda'), then an
    Intel GPU ('xpu', such as the Arc graphics in Stretch 4's Intel NUC), then 'cpu'.
    """
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return 'xpu'
    return 'cpu'


def select_dtype(device, reduced_precision):
    """
    Returns float32 unless reduced_precision is set and device is a GPU, in which
    case it returns bfloat16 where supported, otherwise float16. Reduced precision
    roughly halves inference time on the Intel Arc GPU.
    """
    if not reduced_precision or device == 'cpu':
        return torch.float32
    if device == 'cuda' and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def device_name(device):
    if device == 'cuda':
        return torch.cuda.get_device_name(0)
    if device == 'xpu':
        return torch.xpu.get_device_name(0)
    return 'CPU'
