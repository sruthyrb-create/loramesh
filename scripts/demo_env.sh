#!/usr/bin/env bash
# Isolated, auto-expiring LoRAMesh demo environments — one open-source vCluster per demo user.
#
#   bash scripts/demo_env.sh setup                 # once: install the expiry reaper (CronJob)
#   bash scripts/demo_env.sh create alice 60       # alice gets her own virtual cluster for 60 minutes
#   bash scripts/demo_env.sh list                  # all demo environments + time left
#   bash scripts/demo_env.sh test alice            # helm test inside alice's virtual cluster
#   bash scripts/demo_env.sh peek alice            # what alice sees inside her virtual cluster (namespaces + pods)
#   bash scripts/demo_env.sh shell alice           # interactive shell in alice's virtual cluster (leave with Ctrl+D)
#   bash scripts/demo_env.sh delete alice          # remove now (otherwise the reaper does it at expiry)
#
# Each user gets: host namespace demo-<user> (labels + expiry + LimitRange + ResourceQuota)
#   -> vCluster "<user>" in it (own API server: own namespaces, RBAC, CRDs)
#   -> LoRAMesh installed inside with Helm (values-kind.yaml + deploy/vcluster/values-demo.yaml)
# Guide: docs/12-vcluster-demo-environments.md
set -euo pipefail
cd "$(dirname "$0")/.."

cmd=${1:-help}
user=${2:-}
ttl_min=${3:-60}
ns="demo-${user}"

need_user() {
  [[ "$user" =~ ^[a-z0-9]([a-z0-9-]{0,18}[a-z0-9])?$ ]] || {
    echo "user name must be 1-20 chars: lowercase letters, digits, '-'"; exit 1; }
}
in_vcluster() {  # run a command with kubectl/helm pointed at the user's virtual cluster
  vcluster connect "$user" -n "$ns" -- "$@"
}

case "$cmd" in
  setup)
    kubectl apply -f deploy/vcluster/reaper.yaml
    ;;

  create)
    need_user
    [[ "$ttl_min" =~ ^[0-9]+$ ]] || { echo "TTL must be minutes"; exit 1; }
    expires=$(( $(date +%s) + ttl_min * 60 ))
    kubectl create namespace "$ns"
    kubectl label namespace "$ns" loramesh.dev/demo=true loramesh.dev/owner="$user"
    kubectl annotate namespace "$ns" loramesh.dev/expires-at="$expires"
    kubectl -n "$ns" apply -f deploy/vcluster/quota.yaml
    echo ">> creating virtual cluster '$user' in namespace $ns"
    vcluster create "$user" -n "$ns" --connect=false
    echo ">> installing LoRAMesh inside the virtual cluster"
    in_vcluster helm upgrade --install loramesh deploy/helm/loramesh -n loramesh --create-namespace \
      -f deploy/helm/loramesh/values-kind.yaml -f deploy/vcluster/values-demo.yaml --wait --timeout 8m
    echo ">> ready: '$user' expires at $(date -d "@$expires" '+%H:%M:%S') (${ttl_min} min)"
    ;;

  list)
    kubectl get namespaces -l loramesh.dev/demo=true \
      -o custom-columns='NAMESPACE:.metadata.name,OWNER:.metadata.labels.loramesh\.dev/owner,EXPIRES_AT:.metadata.annotations.loramesh\.dev/expires-at,STATUS:.status.phase'
    echo "(EXPIRES_AT is Unix time; now = $(date +%s))"
    vcluster list
    ;;

  test)
    need_user
    in_vcluster helm test loramesh -n loramesh
    ;;

  peek)
    need_user
    echo ">> namespaces inside '$user's virtual cluster:"
    in_vcluster kubectl get namespaces
    echo ">> pods inside '$user's virtual cluster:"
    in_vcluster kubectl get pods -A
    ;;

  shell)
    need_user
    echo ">> kubectl and helm in this shell talk to '$user's virtual cluster. Press Ctrl+D to leave."
    in_vcluster bash
    ;;

  delete)
    need_user
    vcluster delete "$user" -n "$ns" || true
    kubectl delete namespace "$ns" --ignore-not-found
    ;;

  *)
    sed -n '2,13p' "$0"
    ;;
esac
