#!/usr/bin/env bash
# Cluster add-ons: NVIDIA GPU Operator (GPU clusters only), kube-prometheus-stack, KEDA.
#   GPU cluster:   bash deploy/cluster/install-addons.sh gpu
#   kind (CPU):    kind create cluster --name loramesh --config deploy/cluster/kind.yaml
#                  bash deploy/cluster/install-addons.sh cpu
# Guide: docs/06-kubernetes-autoscaling.md
set -euo pipefail
MODE=${1:-gpu}

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add kedacore https://kedacore.github.io/charts
[[ "$MODE" == gpu ]] && helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update

# Prometheus + Grafana + Prometheus Operator (gives us the ServiceMonitor CRD).
# serviceMonitorSelectorNilUsesHelmValues=false -> Prometheus picks up ServiceMonitors from ANY namespace/label.
helm upgrade --install kps prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  --set prometheus.prometheusSpec.serviceMonitorSelectorNilUsesHelmValues=false \
  --set prometheus.prometheusSpec.scrapeInterval=5s \
  --set fullnameOverride=kps-kube-prometheus --wait --timeout 15m

if [[ "$MODE" == gpu ]]; then
  # GPU Operator installs: driver (DaemonSet), container toolkit, device plugin (advertises nvidia.com/gpu),
  # GPU Feature Discovery (node labels), DCGM + dcgm-exporter (GPU metrics), MIG manager.
  # On GKE/EKS images that already ship the driver add: --set driver.enabled=false
  helm upgrade --install gpu-operator nvidia/gpu-operator -n gpu-operator --create-namespace \
    --set dcgmExporter.serviceMonitor.enabled=true --wait --timeout 15m
  kubectl get nodes -L nvidia.com/gpu.present,nvidia.com/gpu.product,nvidia.com/gpu.count
fi

# KEDA: turns Prometheus queries into HPA external metrics.
helm upgrade --install keda kedacore/keda -n keda --create-namespace --wait --timeout 15m

kubectl create namespace loramesh --dry-run=client -o yaml | kubectl apply -f -
if [[ "$MODE" == gpu && -n "${HF_TOKEN:-}" ]]; then
  kubectl -n loramesh create secret generic hf-token --from-literal=token="$HF_TOKEN" \
    --dry-run=client -o yaml | kubectl apply -f -
fi
echo "add-ons ready. Next: kubectl apply -k deploy/k8s/overlays/${MODE/cpu/kind-cpu}"
