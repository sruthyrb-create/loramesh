# make install · make artifacts · make test · make local · make loadtest · make k8s-validate
PY ?= python3
TARGETS = q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj

install:
	$(PY) -m pip install -r requirements-dev.txt

artifacts:            ## tiny CPU model + 3 PEFT adapters (~4 min on a laptop)
	$(PY) scripts/make_tiny_model.py --out artifacts/tiny-llama
	for s in shout pirate count; do $(PY) scripts/train_lora.py --base artifacts/tiny-llama --style $$s --out artifacts/adapters/$$s --steps 400; done

test:
	$(PY) -m pytest -q tests

test-gpu:
	$(PY) -m pytest -q -s tests/test_gpu.py

setup-wsl:
	bash scripts/setup_wsl.sh

local:                ## 2 workers + gateway on :8080
	bash scripts/run_local.sh 2

stop:
	bash scripts/run_local.sh stop

loadtest:
	$(PY) scripts/loadtest.py --url http://127.0.0.1:8080 --rps 6 --duration 25 --out results/run.json

autoscale-demo:       ## gateway only, then the local autoscaler manages workers
	PORT=8080 POLL_INTERVAL=0.5 $(PY) -m loramesh.gateway & sleep 2; $(PY) scripts/local_autoscaler.py --min 1 --max 3 --target 4

k8s-validate:         ## needs kustomize + kubeconform on PATH
	for o in gpu kind-cpu; do kustomize build deploy/k8s/overlays/$$o | kubeconform -strict -summary \
	  -schema-location default -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'; done

images:
	docker build -f docker/Dockerfile.worker   -t loramesh-worker:dev .
	docker build -f docker/Dockerfile.cpu-demo -t loramesh-worker-cpu:dev .
	docker build -f docker/Dockerfile.gateway  -t loramesh-gateway:dev .

.PHONY: test-gpu setup-wsl install artifacts test local stop loadtest autoscale-demo k8s-validate images
