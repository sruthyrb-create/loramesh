{{/* Resource name prefix: the release name unless nameOverride is set. */}}
{{- define "loramesh.prefix" -}}
{{- default .Release.Name .Values.nameOverride | trunc 40 | trimSuffix "-" -}}
{{- end -}}

{{/* Labels on every resource. */}}
{{- define "loramesh.labels" -}}
app.kubernetes.io/part-of: loramesh
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{/* Selectors include the release name so two releases in one namespace never select each other's pods. */}}
{{- define "loramesh.workerSelector" -}}
app.kubernetes.io/name: loramesh-worker
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "loramesh.gatewaySelector" -}}
app.kubernetes.io/name: loramesh-gateway
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* DNS name of the headless worker Service, used by the gateway for discovery. */}}
{{- define "loramesh.workerDNS" -}}
{{ include "loramesh.prefix" . }}-worker-headless.{{ .Release.Namespace }}.svc.cluster.local
{{- end -}}
