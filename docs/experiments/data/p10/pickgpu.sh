# sourced in a job: show the GPUs, pick the 80 GB one with the least memory used
# (no compute apps preferred), export it as CUDA_VISIBLE_DEVICES (PCI bus order).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv
CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' -v min="${GPU_MIN_MIB:-80000}" '$2 >= min {print $3 + 1000*$4, $1}' | sort -n | head -1 | awk '{print $2}')
export CUDA_VISIBLE_DEVICES
echo "picked GPU $CUDA_VISIBLE_DEVICES"
