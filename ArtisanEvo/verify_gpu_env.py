import torch
import os
import sys

print(f"Python executable: {sys.executable}")
print(f"PID: {os.getpid()}")
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    try:
        print(f"Memory allocated: {torch.cuda.memory_allocated(0)}")
        print(f"Memory reserved: {torch.cuda.memory_reserved(0)}")
        
        # Try a large allocation (10GB)
        t = torch.zeros(2500, 1000, 1000, device='cuda', dtype=torch.float32) # 2.5B floats * 4 bytes = 10GB
        print("Large tensor (10GB) allocation successful.")
        del t
    except Exception as e:
        print(f"Allocation failed: {e}")
else:
    print("CUDA not available.")
