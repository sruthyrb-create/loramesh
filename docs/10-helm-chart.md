# 10 · Packaging LoRAMesh as a Helm chart

**Files:** `deploy/helm/loramesh/` (chart), `values-kind.yaml`, `values-gpu.yaml`

---

## 1. Why Helm (after Kustomize already worked)

Kustomize **patches** fixed YAML files. That works, but it has limits:

| Need | Kustomize | Helm |
|---|---|---|
| Change a setting | write a JSON patch with exact paths (`/spec/triggers/0/metadata/threshold`) | `--set autoscaling.inflightPerReplica=6` or one line in a values file |
| Optional pieces (PVC, GPU trigger, HPA) | `$patch: delete` / `op: remove` by array index (fragile) | `{{- if .Values.x.enabled }}` |
| Install twice (two teams, a demo copy) | copy the overlay, rename everything | `helm install team-b ...` → every name gets the `team-b-` prefix |
| See what's installed, roll back | nothing built in | `helm list`, `helm history`, `helm rollback` |
| Smoke test after install | separate script | `helm test` |

**Vocabulary:**
- **Chart:** the package, a folder of templates plus default values.
- **Values:** the settings that fill the templates.
- **Release:** one installed copy of a chart, with a name.
- **Revision:** each install/upgrade of a release, numbered, so you can roll back.

## 2. What's in the chart

```
deploy/helm/loramesh/
  Chart.yaml              name, version
  values.yaml             defaults = GPU cluster with Llama 3 8B
  values-kind.yaml        laptop: CPU tiny model, no GPU, no PVC, 2–3 workers
  values-gpu.yaml         T4/L4 notes
  templates/
    _helpers.tpl          name prefix, labels, selectors, worker DNS name
    configmap.yaml        config: → worker env vars
    worker-deployment.yaml, worker-service.yaml (headless), worker-pdb.yaml, adapters-pvc.yaml
    gateway.yaml          Deployment + Service + HPA
    servicemonitors.yaml  Prometheus scraping (worker + gateway)
    scaledobject.yaml     KEDA triggers (each optional)
    tests/test-completion.yaml   `helm test` pod
    NOTES.txt             printed after install
```

**Values layering:** `values.yaml` is read first, then each `-f file`, then `--set`. Later sources override earlier ones,
and maps merge key by key. That's why `values-kind.yaml` only lists what differs from the defaults.

## 3. Design decisions worth explaining in an interview

1. **No `replicas` when KEDA is on** (`{{- if not .Values.autoscaling.enabled }}`). The autoscaler must be the only owner of that field.
   We learned this the hard way (interview-prep #27).
2. **Config checksum annotation.** `checksum/config: {{ include ".../configmap.yaml" . | sha256sum }}` on the pod template. Pods only read
   environment variables at start, so changing the ConfigMap alone does nothing to running pods. Changing the hash changes the pod template,
   which triggers a rolling update. With Kustomize you needed `kubectl rollout restart`.
3. **Release-scoped names and selectors.** Every name starts with the release name, and selectors include `app.kubernetes.io/instance`,
   so two releases in one namespace never select each other's pods. The gateway's `WORKER_DNS` is computed from the release name.
   This is what makes one isolated copy per demo user possible later (step 10, vCluster).
4. **Optional pieces are switches:** `worker.gpu`, `worker.adapters.pvc.enabled`, `gateway.hpa.enabled`, `monitoring.serviceMonitor.enabled`,
   and each KEDA trigger (`ttftP95Seconds: ""` turns it off).
5. **`helm.sh/resource-policy: keep` on the adapter PVC:** `helm uninstall` never deletes your adapter library.
6. **`helm test`** sends one completion through the gateway **Service** from inside the cluster and fails unless tokens come back.

## 4. Validation before it ever touched the cluster

- `helm lint --strict` with each values file
- `helm template ... | kubeconform -strict` with Kubernetes 1.37 and KEDA/Prometheus-Operator schemas: 11/11 (kind), 12/12 (GPU)
- Field-by-field comparison with the Kustomize output that ran on the cluster: identical config, image, resources, probes, preStop,
  volumes, grace period, KEDA triggers, min/max (gateway env only reordered alphabetically)
- **Bug caught by kubeconform:** the pod template listed `app.kubernetes.io/instance` twice (once from the common labels, once from the selector).
  Python's YAML loader silently kept the last value, so my own comparison missed it; the strict parser didn't.

## 5. Daily commands

```bash
helm upgrade --install loramesh deploy/helm/loramesh -n loramesh --create-namespace \
  -f deploy/helm/loramesh/values-kind.yaml --wait          # install or upgrade (idempotent)
helm list -n loramesh                                       # what's installed, which revision
helm get values loramesh -n loramesh                        # the values in use right now
helm diff ...                                               # (plugin) preview changes before upgrading
helm history loramesh -n loramesh                           # every revision
helm rollback loramesh 1 -n loramesh                        # back to revision 1
helm test loramesh -n loramesh                              # smoke test
helm uninstall loramesh -n loramesh                         # remove (the adapter PVC is kept)
```
`--set` is for experiments. Permanent changes go in a values file in Git; otherwise the cluster drifts from the repo (the lesson from #26).
Argo CD (step 9) will enforce that automatically.
