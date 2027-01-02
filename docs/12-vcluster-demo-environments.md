# 12 · Isolated, auto-expiring demo environments with vCluster

**Files:** `scripts/demo_env.sh`, `deploy/vcluster/` (`values-demo.yaml`, `quota.yaml`, `reaper.yaml`)

---

## 1. The problem

You want to give each person (a demo attendee, a reviewer, a teammate) their **own** LoRAMesh to play with: they can install,
break and delete anything, without affecting anyone else, and without a cluster per person.

| Option | Isolation | Cost |
|---|---|---|
| One namespace per user | Weak: shared CRDs and cluster-wide objects; users need careful RBAC; no admin rights | Cheap |
| One real cluster per user | Strong | Expensive and slow (minutes, real nodes) |
| **One virtual cluster per user (vCluster)** | Strong for most purposes: each user gets **their own API server**, so their own namespaces, RBAC, CRDs and cluster-admin rights | A few hundred MB, seconds to create |

## 2. How vCluster works

```
host cluster (kind)
 └─ namespace demo-alice            ← quota + expiry live here
     ├─ alice control plane pod     ← a real Kubernetes API server + data store, just for alice
     ├─ syncer                      ← copies pods/services from alice's virtual cluster into this namespace
     └─ loramesh-worker-…-x-loramesh-x-alice   ← alice's pods, running on the HOST nodes
```
- Alice's `kubectl` talks to **her** API server. She sees her own namespaces (`loramesh`, `default`, …), not the host's.
- Low-level objects that actually run (pods, services, endpoints) are **synced** down to the host namespace with translated names, so they
  use the host's nodes, network and our images, which are already loaded on the nodes.
- Higher-level objects (Deployments, ConfigMaps, CRDs, RBAC) stay **virtual**: they exist only in alice's API server.

## 3. What the script does

`bash scripts/demo_env.sh create alice 60`:
1. creates host namespace `demo-alice`, labels it `loramesh.dev/demo=true`, and annotates it `loramesh.dev/expires-at=<now+60 min>`;
2. applies a **LimitRange + ResourceQuota** to it (≤ 12 pods, 2 CPU and 3 GiB requested, 6 GiB limits). Every pod of alice's virtual cluster
   runs in this namespace, so this caps her whole environment. The LimitRange gives defaults to containers that declare nothing, because a quota
   rejects pods without requests;
3. `vcluster create alice -n demo-alice --connect=false`;
4. `vcluster connect alice -n demo-alice -- helm upgrade --install loramesh ...`: installs our chart **inside** alice's virtual cluster, with
   `values-demo.yaml` (no KEDA, ServiceMonitors, HPA or PDB, since a fresh virtual cluster has no CRDs or metrics-server; 1 worker + 1 gateway).

**Expiry:** `reaper.yaml` installs a CronJob (every 2 min) that lists namespaces labelled `loramesh.dev/demo=true` and deletes those
whose `expires-at` has passed. Deleting the namespace removes the whole virtual cluster. Design points:
- **Least privilege:** its ClusterRole can only `list` and `delete` namespaces, and it only ever lists labelled ones.
- **No extra image:** it uses our gateway image (already on the nodes; has Python) and calls the Kubernetes API directly with its service-account token.
- **Tested before use** against a fake API: of 4 demo namespaces (expired, fresh, no expiry, already terminating) only the expired, active one was deleted.

## 4. Commands

```bash
bash scripts/demo_env.sh setup              # once: install the reaper
bash scripts/demo_env.sh create alice 15    # 15-minute demo environment
bash scripts/demo_env.sh list               # all demos + expiry
bash scripts/demo_env.sh test alice         # helm test inside alice's virtual cluster
bash scripts/demo_env.sh peek alice         # what alice sees inside her virtual cluster
bash scripts/demo_env.sh shell alice        # interactive shell there (Ctrl+D to leave)
bash scripts/demo_env.sh delete alice       # remove now
kubectl -n demo-reaper logs job/<latest>    # what the reaper decided
```

## 5. Measured on the laptop (kind, vCluster 0.38.1)
- `create`: virtual cluster up in ~2–3 min; LoRAMesh installed and ready inside it; `helm test` Succeeded in 3 s
- Isolation: inside, the user sees only default, kube-*, loramesh (no host namespaces or pods)
- One environment uses requests 970m CPU / 1.6 GB memory, limits 6.8 GB, 4 pods → quota set to 10 Gi limits
- Expiry: reaper deleted an expired environment in a 4 s job (`EXPIRED 106254 s ago -> deleted`)
- Lessons: interview-prep #38 (control plane counts against the quota), #39 (check the reaper itself is running)
