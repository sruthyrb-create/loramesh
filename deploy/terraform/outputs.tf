output "kubectl_context" {
  value = "kind-${var.cluster_name}"
}

output "next_steps" {
  value = <<-EOT
    Watch Argo CD deploy LoRAMesh:   kubectl -n argocd get applications -w
    Pods:                            kubectl -n loramesh get pods
    Argo CD UI:                      kubectl -n argocd port-forward svc/argocd-server 8081:80   -> http://localhost:8081
    Argo CD admin password:          kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d; echo
  EOT
}
