"""检查官方推理需要的 GPU 运算，并记录硬件信息。"""
import json
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

assert torch.cuda.is_available(), "CUDA 不可用"
assert torch.cuda.is_bf16_supported(), "GPU 不支持 BF16"
q = torch.randn(1, 8, 128, 64, device="cuda", dtype=torch.bfloat16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    result = torch.nn.functional.scaled_dot_product_attention(q, q, q)
assert torch.isfinite(result).all().item(), "Flash Attention 输出异常"
torch.cuda.synchronize()
print(json.dumps({
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "capability": torch.cuda.get_device_capability(0),
    "bf16": True,
    "flash_attention": True,
    "free_bytes": torch.cuda.mem_get_info()[0],
}, indent=2))
