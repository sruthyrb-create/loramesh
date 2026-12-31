#!/usr/bin/env bash
# Example GPU node pool on GKE (T4 is the cheapest; L4 has bf16 + FP8). Adjust zone/project.
# GKE can install the driver itself (gpu-driver-version=default) -> then install the GPU Operator with driver.enabled=false.
set -euo pipefail
gcloud container node-pools create gpu-t4 --cluster "${CLUSTER:-loramesh}" --zone "${ZONE:-us-central1-a}" \
  --machine-type n1-standard-8 --accelerator type=nvidia-tesla-t4,count=1,gpu-driver-version=default \
  --num-nodes 1 --enable-autoscaling --min-nodes 0 --max-nodes 4 \
  --node-taints nvidia.com/gpu=present:NoSchedule
# EKS equivalent: eksctl create nodegroup --instance-types g4dn.xlarge (T4) or g6.xlarge (L4) --nodes-min 0 --nodes-max 4
