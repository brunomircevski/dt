# Sourced in a GPU job: log the GPUs, then pick an idle GPU (under 1 GiB used,
# 0% utilisation), the largest first; sets CUDA_VISIBLE_DEVICES, GPU_MIB, GPU_MIN_MIB.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
pick=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' '$3 < 1024 && $4 == 0 {print $2, $1}' | sort -k1,1nr | head -1)
[ -n "$pick" ] || { echo "no idle GPU"; exit 1; }
export GPU_MIB=${pick% *} CUDA_VISIBLE_DEVICES=${pick#* } GPU_MIN_MIB=40000
echo "picked GPU $CUDA_VISIBLE_DEVICES ($GPU_MIB MiB)"
