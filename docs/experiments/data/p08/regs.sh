#!/usr/bin/env bash
# regs.sh <tree binary>: registers/stack/shared of every kernel, per arch (short names)
/usr/local/cuda/bin/cuobjdump --dump-resource-usage "$1" | awk '
/^arch = / {arch=$3}
/Function/ {name=$2; sub(/^_ZN2dt[0-9]+_GLOBAL__N__[0-9a-f_]+_gpu_grower_cu_[0-9a-f]+/,"",name); sub(/:$/,"",name); name=substr(name,1,60)}
/REG:/ {print arch, name, $1, $2, $3}'
