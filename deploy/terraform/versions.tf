terraform {
  required_version = ">= 1.5"
  required_providers {
    kind = {
      source  = "tehcyx/kind" # creates/destroys kind clusters (Kubernetes in Docker)
      version = ">= 0.4"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 3.0" # v3 syntax: kubernetes = { ... } (an attribute, not a block)
    }
  }
}
