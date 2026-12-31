variable "cluster_name" {
  description = "kind cluster name (kubectl context becomes kind-<name>)"
  type        = string
  default     = "loramesh"
}

variable "kubeconfig_path" {
  description = "kubeconfig file kind writes the cluster's credentials into"
  type        = string
  default     = "~/.kube/config"
}

variable "worker_count" {
  description = "kind worker nodes (in addition to the control plane)"
  type        = number
  default     = 2
}

variable "local_images" {
  description = "Locally built images to copy into the kind nodes (build them first, see docs/11)"
  type        = list(string)
  default     = ["loramesh-worker-cpu:dev", "loramesh-gateway:dev"]
}

variable "repo_url" {
  description = "Git repo Argo CD deploys from"
  type        = string
  default     = "https://github.com/sruthyrb-create/loramesh.git"
}

variable "target_revision" {
  description = "Branch, tag or commit Argo CD tracks"
  type        = string
  default     = "main"
}
