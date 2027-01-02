# LoRAMesh runbook (kind + Helm + Terraform + Argo CD + vCluster)

What to check, what usually breaks, and how to fix it. Every row in the failure table below happened during this build, and
the numbers in brackets point to the full story in `docs/interview-prep.md`.

| Piece | Where | Managed by |
|---|---|---|
| Cluster `loramesh` (1 control plane + 2 workers) | Docker containers `loramesh-*` | Terraform (`deploy/terraform`) |
| Prometheus + Grafana (`kps`) | namespace `monitoring` | Terraform → Helm |
| KEDA | namespace `keda` | Terraform → Helm |
| metrics-server | namespace `kube-system` | Terraform → Helm |
| Argo CD | namespace `argocd` | Terraform → Helm |
| LoRAMesh (gateway + workers) | namespace `loramesh` | **Argo CD** (Application `loramesh`, tracks `main`, `values-kind.yaml`) |
| Demo environments | namespaces `demo-<user>` | `scripts/demo_env.sh` + reaper CronJob in `demo-reaper` |

**Golden rule:** change LoRAMesh through **git**, not `kubectl edit` or `helm upgrade`. Argo CD's self-heal undoes manual changes within about 20 s.

---

## 1. Health check (about 1 minute)

```bash
kubectl get nodes                                   # 3 × Ready
kubectl -n argocd get applications                  # loramesh: Synced  Healthy
kubectl -n loramesh get pods,scaledobject,hpa       # ≥2 workers 1/1, gateway 1/1; ScaledObject READY True
kubectl top nodes                                   # works = metrics-server OK
kubectl -n demo-reaper get cronjob,jobs             # reaper exists; last job recent and Complete
bash scripts/demo_env.sh list                       # demo users + expiry (Unix time vs "now")
```
End-to-end smoke test: `helm test loramesh -n loramesh` (expect `Phase: Succeeded`).
Note: tests are disabled in the Argo-managed release (`tests.enabled=false`). If the test pod is missing, use a one-off request instead:
```bash
kubectl -n loramesh run smoke -i --rm --restart=Never --image=loramesh-gateway:dev --command -- \
  python -c "import urllib.request,json;r=urllib.request.urlopen(urllib.request.Request('http://loramesh-gateway/v1/completions',json.dumps({'prompt':'Hello','max_tokens':16,'adapter':'pirate'}).encode(),{'content-type':'application/json'}));print(r.status,r.read()[:300])"
```

## 2. Failure → cause → fix

| Symptom | Likely cause | Check | Fix |
|---|---|---|---|
| `kubectl` says *connection refused* | WSL or Docker stopped the kind containers | `docker ps -a --filter name=loramesh-` | `docker start $(docker ps -aq --filter name=loramesh-)`, wait 30 s |
| Worker restarts about every 5 min, log says "No such file" | Model file unreadable for the non-root user (mode 0600) [#20] | `kubectl -n loramesh logs <worker> --previous` | Rebuild image with `chmod -R a+rX artifacts`, `kind load`, `rollout restart` |
| `/readyz` says "loading" forever | Model load failed; old code hid the error [#21] | `curl …/readyz` shows `load failed: …` | Fix the underlying load error |
| New image has no effect | Same `:dev` tag; pods keep the old image [#23] | `kubectl -n loramesh get pods -o wide` (age) | `kind load docker-image …` then `kubectl -n loramesh rollout restart deploy/loramesh-worker` |
| 503s during a rollout or drain | Only one worker replica [#25] | `kubectl -n loramesh get deploy` | Keep `minReplicaCount ≥ 2` (kind overlay) |
| Worker count "fights" (jumps back) | Something besides KEDA sets `replicas` [#26] | `kubectl -n loramesh get hpa` | Never set `replicas` in the worker Deployment; KEDA owns it |
| Huge TTFT under overload (26 s p50) | Queue too deep (MAX_QUEUE 64) [#30] | queue metric flat at 8 + 64 = 72 | Lower `MAX_QUEUE` in `values-kind.yaml` **via git** (16 now) |
| port-forward dies during a load test | port-forward isn't built for load [#31] | "lost connection to pod" | Run load tests **in-cluster** (section 4) |
| Worker `ready=false` then restarts | Injected or real OOM → liveness fails 3 × 10 s [#33] | `kubectl -n loramesh describe pod` events | Expected self-recovery (~45 s). If repeated, lower batch or sequence length |
| Argo app `Degraded` | Gateway HPA has no metrics API [#36] | `kubectl -n loramesh describe hpa` → `metrics.k8s.io` not found | metrics-server (already in Terraform). `terraform apply` if missing |
| Argo app `OutOfSync` and it comes back | Someone changed the cluster by hand | `kubectl -n argocd get app loramesh -o yaml` → status | Nothing to do; self-heal reverts it. Make the change in git |
| Git change not applied yet | Argo polls git about every 3 min | Application `status.sync.revision` ≠ latest commit | Force it: `kubectl -n argocd annotate application loramesh argocd.argoproj.io/refresh=normal --overwrite` |
| Helm "cannot re-use a name" or "invalid ownership" | Objects created by `kubectl apply` or another release [#34] | `kubectl get <obj> -o yaml` → annotations | Delete the old objects first; one owner per object |
| `demo_env.sh create` times out, worker missing | Tenant quota too small; vCluster's own control plane uses it [#38] | virtual-cluster events: `exceeded quota` | Raise `limits.memory` in `deploy/vcluster/quota.yaml` (10 Gi fits one environment) |
| Demo environment outlives its expiry | Reaper not installed or failing [#39] | `kubectl -n demo-reaper get cronjob,jobs` | `bash scripts/demo_env.sh setup`. Read logs: `kubectl -n demo-reaper logs -l job-name --tail 20` |
| Ubuntu window closes unexpectedly | `exit` typed in the main shell | — | Reopen; nothing is lost. Use `demo_env.sh peek`, or Ctrl+D inside `shell` |

## 3. Routine procedures

**Change configuration (the GitOps way)**
```bash
# edit deploy/helm/loramesh/values-kind.yaml (e.g. MAX_QUEUE)
git commit -am "Set MAX_QUEUE to N" && git push
kubectl -n argocd annotate application loramesh argocd.argoproj.io/refresh=normal --overwrite   # optional: don't wait for the poll
kubectl -n loramesh rollout status deploy/loramesh-worker    # the checksum annotation rolls pods on config change
```
**Roll back:** `git revert <commit> && git push`. Argo CD then syncs the previous state. Don't use `helm rollback` on an Argo-managed release.

**Rebuild everything from scratch**
```bash
cd deploy/terraform
terraform destroy      # removes the cluster
terraform apply        # ~8 min: cluster, images, add-ons, Argo CD, app
bash ../../scripts/demo_env.sh setup    # the reaper is not in Terraform yet
```
Never commit `terraform.tfstate`: it contains cluster credentials (it's git-ignored).

**Demo environments**
```bash
bash scripts/demo_env.sh create <user> <minutes>   # ~3 min; ~1.6 GB memory actually reserved per environment
bash scripts/demo_env.sh test <user>               # helm test inside their virtual cluster
bash scripts/demo_env.sh peek <user>               # what they see
bash scripts/demo_env.sh delete <user>             # early removal
kubectl annotate namespace demo-<user> --overwrite loramesh.dev/expires-at=$(( $(date +%s) + 3600 ))   # extend 1 h
```
Capacity on this laptop (11 GB for WSL): about 2–3 demo environments alongside the main LoRAMesh.

## 4. Load testing (always in-cluster)
```bash
kubectl -n loramesh run loadgen -i --rm --restart=Never --image=loramesh-gateway:dev --command -- \
  python - --url http://loramesh-gateway --rps 5 --duration 60 --adapters base,shout,pirate,count < scripts/loadtest.py
```
In a second terminal, watch the autoscaler: `kubectl -n loramesh get hpa,pods -w` (Ctrl+C to stop).

## 5. Where to look deeper
- Logs: `kubectl -n loramesh logs deploy/loramesh-gateway --tail 50`, add `--previous` for a crashed container
- Events: `kubectl -n <ns> get events --sort-by=.lastTimestamp | tail -20`
- Grafana: `kubectl -n monitoring port-forward svc/kps-grafana 3000:80` → http://localhost:3000
- Argo CD UI: `kubectl -n argocd port-forward svc/argocd-server 8081:80` → http://localhost:8081, user `admin`, password
  `kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d`
- Concepts: docs/06 (autoscaling), docs/10 (Helm), docs/11 (Terraform and Argo CD), docs/12 (vCluster)
