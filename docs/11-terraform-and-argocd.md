# 11 · Terraform + Argo CD: the whole platform from one command, deployed from Git

**Files:** `deploy/terraform/` (`versions.tf`, `variables.tf`, `main.tf`, `outputs.tf`, `charts/loramesh-app/`)

---

## 1. The big picture

Until now, building the environment meant typing commands in order: create the cluster, load the images, run `install-addons.sh`, run `helm upgrade --install`.
Two tools replace that:

| Tool | Answers | Idea |
|---|---|---|
| **Terraform** | *What infrastructure should exist?* | **Infrastructure as code.** You declare the end state (a cluster with Prometheus, KEDA and Argo CD); `terraform apply` works out the steps, `terraform destroy` removes it all |
| **Argo CD** | *What should be running on it, right now?* | **GitOps.** The Git repo is the source of truth. Argo CD keeps comparing the cluster with Git and fixes any difference: new commits are deployed, manual changes are undone |

```
terraform apply
  ├─ kind_cluster            3-node Kubernetes cluster in Docker
  ├─ terraform_data          kind load docker-image (our two images)
  ├─ helm_release kps        Prometheus + Grafana + Prometheus Operator
  ├─ helm_release keda       autoscaler
  ├─ helm_release argocd     Argo CD
  └─ helm_release loramesh-app   an Argo CD *Application*:
                                  "deploy deploy/helm/loramesh with values-kind.yaml from github.com/sruthyrb-create/loramesh@main"
                                        │
                     Argo CD ───────────┘──► pulls Git ──► renders the Helm chart ──► applies it ──► keeps it in sync
```

Terraform builds the **platform**; Argo CD owns the **application**. That split is deliberate. Terraform is good at creating things
once and destroying them. Argo CD is good at continuously reconciling things that change often, like app config.

## 2. Terraform concepts used here

- **Providers** are plugins that talk to an API: `tehcyx/kind` (creates kind clusters) and `hashicorp/helm` (installs charts). `terraform init` downloads them.
- **Resources** are things Terraform creates and tracks: `kind_cluster`, `helm_release`, `terraform_data`.
- **State** (`terraform.tfstate`) is Terraform's record of what it created. It's **never committed to Git** (it can contain credentials); see `.gitignore`.
- **Plan / apply / destroy:** `plan` shows what would change, `apply` does it, `destroy` removes everything in state.
- **Dependencies:** mostly inferred from references; `depends_on` adds explicit order (e.g. the Application waits for Argo CD, KEDA and Prometheus).
- **`terraform_data` + `local-exec`:** runs a local command (`kind load docker-image`) as part of the plan; `triggers_replace` re-runs it whenever the cluster is recreated.
- **Helm provider v3 syntax:** `kubernetes = { ... }` is an **attribute** now (v2 used a block). Values are passed as `yamlencode({...})`, which works the same in both versions.
- **Why a tiny local chart for the Argo CD Application:** a raw Kubernetes manifest for the `Application` custom resource would fail at *plan* time on a fresh run,
  because its CRD only exists after Argo CD is installed. Wrapping it in a 1-template Helm chart defers it to apply time, after `depends_on`.

## 3. Argo CD concepts used here

- **Application:** one deployable unit: *source* (repo + path + Helm values) → *destination* (cluster + namespace).
- **Sync status:** `Synced` (cluster = Git) or `OutOfSync`. **Health:** `Healthy` / `Progressing` / `Degraded`, from each resource's status.
- **`automated: {prune: true, selfHeal: true}`:**
  - new commits are deployed automatically (Argo CD checks Git about every 3 minutes, or immediately on refresh);
  - resources removed from Git are deleted (*prune*);
  - manual changes in the cluster are reverted (*self-heal*). This is the fix for the **configuration drift** we hit with `kubectl patch` (interview-prep #26).
- **`valuesObject: {tests: {enabled: false}}`:** `helm test` pods are for manual checks, not continuous sync.
- **KEDA + Argo CD:** the chart omits `replicas` when KEDA is on, so Argo CD and KEDA never fight over the replica count (the lesson from #27, which matters even more with self-heal).

## 4. Commands

```bash
cd deploy/terraform
terraform init        # download providers, write .terraform.lock.hcl (commit the lock file)
terraform validate    # check against the providers' schemas
terraform plan        # preview
terraform apply       # build everything (~5–10 min the first time)
terraform destroy     # remove the cluster and everything in it
```

**GitOps demo (step 9):**
```bash
# 1) Change config in Git, not in the cluster
sed -i 's/^  MAX_BATCH: "8"/  MAX_BATCH: "8"\n  MAX_QUEUE: "16"/' deploy/helm/loramesh/values-kind.yaml
git commit -am "values-kind: MAX_QUEUE 16" && git push
kubectl -n argocd annotate application loramesh argocd.argoproj.io/refresh=normal --overwrite   # check Git now
kubectl -n loramesh get configmap loramesh-config -o jsonpath='{.data.MAX_QUEUE}'               # -> 16, pods rolled

# 2) Self-heal: change the cluster by hand and watch Argo CD undo it
kubectl -n loramesh patch configmap loramesh-config --type merge -p '{"data":{"MAX_QUEUE":"999"}}'
sleep 15; kubectl -n loramesh get configmap loramesh-config -o jsonpath='{.data.MAX_QUEUE}'      # -> back to 16
```
