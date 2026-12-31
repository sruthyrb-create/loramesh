# One `terraform apply` builds the whole local platform:
#   kind cluster -> images loaded -> Prometheus + KEDA + Argo CD (Helm) -> Argo CD Application
#   -> Argo CD deploys LoRAMesh from GitHub (deploy/helm/loramesh + values-kind.yaml)
# Guide: docs/11-terraform-and-argocd.md

# ----------------------------------------------------------------------------- cluster
resource "kind_cluster" "this" {
  name            = var.cluster_name
  kubeconfig_path = pathexpand(var.kubeconfig_path)
  wait_for_ready  = true

  kind_config {
    kind        = "Cluster"
    api_version = "kind.x-k8s.io/v1alpha4"

    node {
      role = "control-plane"
    }

    dynamic "node" {
      for_each = range(var.worker_count)
      content {
        role = "worker"
      }
    }
  }
}

# Copy locally built images into every node. Re-runs whenever the cluster is recreated.
resource "terraform_data" "load_images" {
  triggers_replace = [kind_cluster.this.id, var.local_images]

  provisioner "local-exec" {
    command = "kind load docker-image ${join(" ", var.local_images)} --name ${kind_cluster.this.name}"
  }
}

# ----------------------------------------------------------------------------- Helm
# Static kubeconfig path + context (known at plan time); depends_on orders everything after the cluster.
provider "helm" {
  kubernetes = {
    config_path    = pathexpand(var.kubeconfig_path)
    config_context = "kind-${var.cluster_name}"
  }
}

resource "helm_release" "kube_prometheus_stack" {
  name             = "kps"
  repository       = "https://prometheus-community.github.io/helm-charts"
  chart            = "kube-prometheus-stack"
  version          = "97.3.1"
  namespace        = "monitoring"
  create_namespace = true
  timeout          = 900
  depends_on       = [kind_cluster.this]

  values = [yamlencode({
    fullnameOverride = "kps-kube-prometheus" # KEDA queries http://kps-kube-prometheus-prometheus.monitoring.svc:9090
    prometheus = {
      prometheusSpec = {
        serviceMonitorSelectorNilUsesHelmValues = false # scrape ServiceMonitors from every namespace
        scrapeInterval                          = "5s"
      }
    }
  })]
}

resource "helm_release" "keda" {
  name             = "keda"
  repository       = "https://kedacore.github.io/charts"
  chart            = "keda"
  version          = "2.21.2"
  namespace        = "keda"
  create_namespace = true
  timeout          = 600
  depends_on       = [kind_cluster.this]
}

resource "helm_release" "argocd" {
  name             = "argocd"
  repository       = "https://argoproj.github.io/argo-helm"
  chart            = "argo-cd"
  version          = "10.21.2"
  namespace        = "argocd"
  create_namespace = true
  timeout          = 600
  depends_on       = [kind_cluster.this]

  values = [yamlencode({
    configs       = { params = { "server.insecure" = true } } # plain HTTP behind kubectl port-forward (local only)
    dex           = { enabled = false }                       # no SSO on a laptop; saves memory
    notifications = { enabled = false }
  })]
}

# The Argo CD Application ("deploy this chart from this Git path, keep it in sync").
# A tiny local chart, so the CRD it uses (installed by argo-cd above) doesn't need to exist at plan time.
resource "helm_release" "loramesh_app" {
  name      = "loramesh-app"
  chart     = "${path.module}/charts/loramesh-app"
  namespace = "argocd"

  depends_on = [
    helm_release.argocd,
    helm_release.kube_prometheus_stack, # ServiceMonitor CRD
    helm_release.keda,                  # ScaledObject CRD
    terraform_data.load_images,
  ]

  values = [yamlencode({
    repoURL        = var.repo_url
    targetRevision = var.target_revision
  })]
}

# metrics-server: CPU/memory metrics for `kubectl top` and CPU-based HPAs (the gateway HPA).
# kind's kubelets use self-signed certificates, so skip TLS verification (local clusters only).
resource "helm_release" "metrics_server" {
  name       = "metrics-server"
  repository = "https://kubernetes-sigs.github.io/metrics-server/"
  chart      = "metrics-server"
  version    = "3.14.0"
  version    = "X.Y.Z"
  namespace  = "kube-system"
  timeout    = 300
  depends_on = [kind_cluster.this]

  values = [yamlencode({
    args = ["--kubelet-insecure-tls"]
  })]
}
