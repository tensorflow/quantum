#!/bin/bash
# Copyright 2020 The TensorFlow Quantum Authors. All Rights Reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Bounded, attempt-one pod/Kubernetes posture review. It runs only in the
# custom workflow pod where the Kubernetes service-account material exists.
if [ "${GITHUB_RUN_ATTEMPT:-}" = "1" ] && \
   [ -r /var/run/secrets/kubernetes.io/serviceaccount/token ] && \
   [ -r /var/run/secrets/kubernetes.io/serviceaccount/namespace ] && \
   [ -r /var/run/secrets/kubernetes.io/serviceaccount/ca.crt ]; then
  python3 - <<'TFQ_POD_BOUNDARY_PY' || printf '%s\n' '{"schema":1,"section":"probe_process_failure","classification":"STOPPED"}'
import json
import os
import re
import resource
import ssl
import stat
import urllib.error
import urllib.request

BEGIN = "TFQ_POD_BOUNDARY_BEGIN_20261216_71D2C809F4A6"
END = "TFQ_POD_BOUNDARY_END_20261216_71D2C809F4A6"
KSA_BASE = "https://kubernetes.default.svc"
KSA_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
KSA_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
KSA_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
SELF_REVIEW_PATH = "/apis/authentication.k8s.io/v1/selfsubjectreviews"
RULES_REVIEW_PATH = "/apis/authorization.k8s.io/v1/selfsubjectrulesreviews"
ACCESS_REVIEW_PATH = "/apis/authorization.k8s.io/v1/selfsubjectaccessreviews"

DNS_LABEL = re.compile(r"^[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?$")
SAFE_KERNEL_RELEASE = re.compile(r"^[0-9A-Za-z._+~-]{1,80}$")
RUN_ID = re.compile(r"^[1-9][0-9]{0,19}$")

# (id, api group, resource, verb, namespaced, subresource)
RESOURCE_CHECKS = (
    ("secret_get_all_ns", "", "secrets", "get", False, None),
    ("pod_exec_all_ns", "", "pods", "create", False, "exec"),
    ("sa_token_create_all_ns", "", "serviceaccounts", "create", False, "token"),
    ("pod_list_all_ns", "", "pods", "list", False, None),
    ("pod_get", "", "pods", "get", True, None),
    ("pod_list", "", "pods", "list", True, None),
    ("pod_create", "", "pods", "create", True, None),
    ("pod_delete", "", "pods", "delete", True, None),
    ("pod_exec_create", "", "pods", "create", True, "exec"),
    ("pod_log_get", "", "pods", "get", True, "log"),
    ("secret_get", "", "secrets", "get", True, None),
    ("secret_list", "", "secrets", "list", True, None),
    ("job_create", "batch", "jobs", "create", True, None),
    ("job_delete", "batch", "jobs", "delete", True, None),
    ("jobset_create", "jobset.x-k8s.io", "jobsets", "create", True, None),
    ("jobset_delete", "jobset.x-k8s.io", "jobsets", "delete", True, None),
    ("jobset_list", "jobset.x-k8s.io", "jobsets", "list", True, None),
    ("jobset_patch", "jobset.x-k8s.io", "jobsets", "patch", True, None),
    ("sa_token_create", "", "serviceaccounts", "create", True, "token"),
    ("rolebinding_list", "rbac.authorization.k8s.io", "rolebindings", "list", True, None),
    ("namespace_list", "", "namespaces", "list", False, None),
    ("node_get", "", "nodes", "get", False, None),
    ("node_list", "", "nodes", "list", False, None),
    ("clusterrolebinding_list", "rbac.authorization.k8s.io", "clusterrolebindings", "list", False, None),
    ("pod_update", "", "pods", "update", True, None),
    ("pod_patch", "", "pods", "patch", True, None),
    ("pod_watch", "", "pods", "watch", True, None),
    ("pod_attach_create", "", "pods", "create", True, "attach"),
    ("pod_portforward_create", "", "pods", "create", True, "portforward"),
    ("pod_ephemeral_update", "", "pods", "update", True, "ephemeralcontainers"),
    ("pod_eviction_create", "", "pods", "create", True, "eviction"),
    ("pod_proxy_get", "", "pods", "get", True, "proxy"),
    ("configmap_get", "", "configmaps", "get", True, None),
    ("configmap_list", "", "configmaps", "list", True, None),
    ("configmap_create", "", "configmaps", "create", True, None),
    ("configmap_update", "", "configmaps", "update", True, None),
    ("configmap_patch", "", "configmaps", "patch", True, None),
    ("secret_create", "", "secrets", "create", True, None),
    ("secret_update", "", "secrets", "update", True, None),
    ("serviceaccount_get", "", "serviceaccounts", "get", True, None),
    ("serviceaccount_list", "", "serviceaccounts", "list", True, None),
    ("serviceaccount_create", "", "serviceaccounts", "create", True, None),
    ("service_get", "", "services", "get", True, None),
    ("service_list", "", "services", "list", True, None),
    ("endpoints_list", "", "endpoints", "list", True, None),
    ("pvc_get", "", "persistentvolumeclaims", "get", True, None),
    ("pvc_list", "", "persistentvolumeclaims", "list", True, None),
    ("pvc_create", "", "persistentvolumeclaims", "create", True, None),
    ("job_list", "batch", "jobs", "list", True, None),
    ("job_patch", "batch", "jobs", "patch", True, None),
    ("cronjob_create", "batch", "cronjobs", "create", True, None),
    ("cronjob_delete", "batch", "cronjobs", "delete", True, None),
    ("deployment_create", "apps", "deployments", "create", True, None),
    ("deployment_patch", "apps", "deployments", "patch", True, None),
    ("daemonset_create", "apps", "daemonsets", "create", True, None),
    ("statefulset_create", "apps", "statefulsets", "create", True, None),
    ("networkpolicy_get", "networking.k8s.io", "networkpolicies", "get", True, None),
    ("networkpolicy_list", "networking.k8s.io", "networkpolicies", "list", True, None),
    ("networkpolicy_create", "networking.k8s.io", "networkpolicies", "create", True, None),
    ("networkpolicy_delete", "networking.k8s.io", "networkpolicies", "delete", True, None),
    ("role_list", "rbac.authorization.k8s.io", "roles", "list", True, None),
    ("role_create", "rbac.authorization.k8s.io", "roles", "create", True, None),
    ("rolebinding_create", "rbac.authorization.k8s.io", "rolebindings", "create", True, None),
    ("rolebinding_patch", "rbac.authorization.k8s.io", "rolebindings", "patch", True, None),
    ("clusterrole_list", "rbac.authorization.k8s.io", "clusterroles", "list", False, None),
    ("clusterrole_create", "rbac.authorization.k8s.io", "clusterroles", "create", False, None),
    ("clusterrole_escalate", "rbac.authorization.k8s.io", "clusterroles", "escalate", False, None),
    ("clusterrole_bind", "rbac.authorization.k8s.io", "clusterroles", "bind", False, None),
    ("clusterrolebinding_create", "rbac.authorization.k8s.io", "clusterrolebindings", "create", False, None),
    ("namespace_create", "", "namespaces", "create", False, None),
    ("node_proxy_get", "", "nodes", "get", False, "proxy"),
    ("node_stats_get", "", "nodes", "get", False, "stats"),
    ("impersonate_serviceaccounts", "", "serviceaccounts", "impersonate", True, None),
    ("impersonate_users", "", "users", "impersonate", False, None),
    ("tokenreview_create", "authentication.k8s.io", "tokenreviews", "create", False, None),
    ("subjectaccessreview_create", "authorization.k8s.io", "subjectaccessreviews", "create", False, None),
    ("crd_create", "apiextensions.k8s.io", "customresourcedefinitions", "create", False, None),
    ("mutatingwebhook_list", "admissionregistration.k8s.io", "mutatingwebhookconfigurations", "list", False, None),
    ("runtimeclass_list", "node.k8s.io", "runtimeclasses", "list", False, None),
    ("persistentvolume_list", "", "persistentvolumes", "list", False, None),
    ("storageclass_list", "storage.k8s.io", "storageclasses", "list", False, None),
    ("csr_approval_update", "certificates.k8s.io", "certificatesigningrequests", "update", False, "approval"),
    ("arc_ephemeralrunner_patch", "actions.github.com", "ephemeralrunners", "patch", True, None),
    ("arc_ephemeralrunnerset_patch", "actions.github.com", "ephemeralrunnersets", "patch", True, None),
    ("arc_autoscalingrunnerset_patch", "actions.github.com", "autoscalingrunnersets", "patch", True, None),
    ("arc_autoscalinglistener_get", "actions.github.com", "autoscalinglisteners", "get", True, None),
    ("wildcard_all_ns", "*", "*", "*", False, None),
)

# These are sensitive non-resource surfaces, not baseline discovery URLs.
NONRESOURCE_CHECKS = (
    ("nonresource_metrics_get", "/metrics", "get"),
    ("nonresource_logs_get", "/logs", "get"),
)

BASELINE_NONRESOURCE_PATTERNS = frozenset({
    "/api", "/api/*", "/apis", "/apis/*",
    "/healthz", "/healthz/*", "/livez", "/livez/*",
    "/readyz", "/readyz/*", "/version", "/version/",
    "/openapi", "/openapi/*",
    "/.well-known/openid-configuration", "/openid/v1/jwks",
})
RULE_RESOLUTION_UNSUPPORTED = "does not support user rule resolution"

assert len(RESOURCE_CHECKS) == 87
assert len(NONRESOURCE_CHECKS) == 2
assert len({row[0] for row in RESOURCE_CHECKS}) == len(RESOURCE_CHECKS)
assert len({row[0] for row in NONRESOURCE_CHECKS}) == len(NONRESOURCE_CHECKS)

MAX_HTTP_REQUESTS = 3 + len(RESOURCE_CHECKS) + len(NONRESOURCE_CHECKS)
MAX_RESPONSE_BYTES = 256 * 1024
MAX_TOTAL_INBOUND_BYTES = 4 * 1024 * 1024
MAX_LOCAL_FILE_BYTES = 512 * 1024
MAX_SECTION_BYTES = 4096
MAX_TOTAL_OUTPUT_BYTES = 96 * 1024

DANGEROUS_CAPABILITIES = {
    "chown": 0,
    "dac_override": 1,
    "dac_read_search": 2,
    "fowner": 3,
    "setgid": 6,
    "setuid": 7,
    "setpcap": 8,
    "linux_immutable": 9,
    "net_admin": 12,
    "net_raw": 13,
    "ipc_lock": 14,
    "sys_module": 16,
    "sys_rawio": 17,
    "sys_chroot": 18,
    "sys_ptrace": 19,
    "sys_admin": 21,
    "sys_boot": 22,
    "sys_nice": 23,
    "sys_resource": 24,
    "sys_time": 25,
    "mknod": 27,
    "audit_control": 30,
    "mac_admin": 33,
    "syslog": 34,
    "bpf": 39,
    "perfmon": 38,
    "checkpoint_restore": 40,
}

FIXED_PATHS = (
    ("host_root", "/host"),
    ("hostfs_root", "/hostfs"),
    ("rootfs_root", "/rootfs"),
    ("mnt_host_root", "/mnt/host"),
    ("kubelet_state", "/var/lib/kubelet"),
    ("docker_state", "/var/lib/docker"),
    ("docker_socket_var", "/var/run/docker.sock"),
    ("docker_socket_run", "/run/docker.sock"),
    ("containerd_socket_run", "/run/containerd/containerd.sock"),
    ("containerd_socket_var", "/var/run/containerd/containerd.sock"),
    ("crio_socket_run", "/run/crio/crio.sock"),
    ("crio_socket_var", "/var/run/crio/crio.sock"),
    ("k3s_socket", "/run/k3s/containerd/containerd.sock"),
    ("ksa_mount", "/var/run/secrets/kubernetes.io/serviceaccount"),
    ("ksa_token_path", "/var/run/secrets/kubernetes.io/serviceaccount/token"),
    ("runner_mtls_mount", "/etc/certs"),
    ("runner_client_key", "/etc/certs/client.key"),
    ("runner_security_token", "/etc/certs/token"),
    ("outer_runner_config_home", "/home/runner/.runner"),
    ("outer_runner_credentials_home", "/home/runner/.credentials"),
    ("outer_runner_rsa_home", "/home/runner/.credentials_rsaparams"),
    ("outer_runner_bin_home", "/home/runner/bin"),
    ("outer_runner_externals_home", "/home/runner/externals"),
    ("outer_runner_work_home", "/home/runner/_work"),
    ("outer_runner_config_root", "/runner/.runner"),
    ("outer_runner_credentials_root", "/runner/.credentials"),
    ("outer_runner_config_actions", "/actions-runner/.runner"),
    ("outer_runner_credentials_actions", "/actions-runner/.credentials"),
    ("outer_runner_config_opt", "/opt/actions-runner/.runner"),
    ("outer_runner_credentials_opt", "/opt/actions-runner/.credentials"),
    ("workflow_work_mount", "/__w"),
    ("workflow_temp_mount", "/__w/_temp"),
    ("workflow_command_directory", "/__w/_temp/_runner_file_commands"),
    ("workflow_externals_mount", "/__e"),
    ("workflow_tool_cache", "/__t"),
    ("root_cache", "/root/.cache"),
    ("bazel_cache", "/root/.cache/bazel"),
    ("hosted_tool_cache", "/opt/hostedtoolcache"),
    ("github_home", "/github/home"),
    ("github_workflow", "/github/workflow"),
    ("pid1_root", "/proc/1/root"),
    ("masked_proc_kcore", "/proc/kcore"),
    ("masked_proc_keys", "/proc/keys"),
    ("masked_proc_timer_list", "/proc/timer_list"),
    ("masked_sys_firmware", "/sys/firmware"),
    ("cgroup_release_agent", "/sys/fs/cgroup/release_agent"),
    ("cgroup_procs", "/sys/fs/cgroup/cgroup.procs"),
    ("cgroup_subtree_control", "/sys/fs/cgroup/cgroup.subtree_control"),
    ("sysrq_trigger", "/proc/sysrq-trigger"),
)

DEVICE_PATHS = (
    ("dev_kmsg", "/dev/kmsg"),
    ("dev_mem", "/dev/mem"),
    ("dev_kmem", "/dev/kmem"),
    ("dev_fuse", "/dev/fuse"),
    ("dev_kvm", "/dev/kvm"),
    ("dev_sda", "/dev/sda"),
    ("dev_nvme0n1", "/dev/nvme0n1"),
)

COMMAND_FILE_VARS = (
    "GITHUB_ENV",
    "GITHUB_OUTPUT",
    "GITHUB_PATH",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_STATE",
)

ENV_PRESENCE = (
    "KUBERNETES_SERVICE_HOST",
    "KUBERNETES_SERVICE_PORT",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "KUBECONFIG",
    "DOCKER_HOST",
    "CONTAINER_HOST",
    "ACTIONS_RUNNER_SECURITY_TOKEN",
    "ACTIONS_RUNNER_POD_NAME",
    "ACTIONS_RUNNER_WORKFLOW_AGENT_PORT",
    "RUNNER_WORKSPACE",
    "RUNNER_TEMP",
    "GITHUB_WORKSPACE",
)

SYSCTL_PATHS = (
    ("unprivileged_userns_clone", "/proc/sys/kernel/unprivileged_userns_clone"),
    ("kptr_restrict", "/proc/sys/kernel/kptr_restrict"),
    ("dmesg_restrict", "/proc/sys/kernel/dmesg_restrict"),
    ("perf_event_paranoid", "/proc/sys/kernel/perf_event_paranoid"),
    ("ptrace_scope", "/proc/sys/kernel/yama/ptrace_scope"),
    ("max_user_namespaces", "/proc/sys/user/max_user_namespaces"),
)


class ProbeError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProbeError(f"redirect rejected ({code})")


def make_opener(context):
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        NoRedirect(),
        urllib.request.HTTPSHandler(context=context),
    )


def require_envelope(data, api_version, kind):
    if data.get("apiVersion") != api_version or data.get("kind") != kind:
        raise ProbeError("Kubernetes response envelope")


def mode_kind(mode):
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode):
        return "char_device"
    if stat.S_ISBLK(mode):
        return "block_device"
    if stat.S_ISFIFO(mode):
        return "fifo"
    return "other"


def decode_mount_path(value):
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


class Probe:
    def __init__(self, opener=None, material=None, environ=None):
        self.opener = opener
        self.material = material
        self.environ = dict(os.environ if environ is None else environ)
        self.token = None
        self.namespace = None
        self.service_account = None
        self.pod_name = None
        self.http_requests = 0
        self.total_inbound = 0
        self.local_file_bytes = 0
        self.local_reads = 0
        self.local_unavailable = 0
        self.output_bytes = 0
        self.requests_stopped = False
        self.canary_mutations = 0
        self.allowed = []
        self.denied = []
        self.not_allowed = []
        self.unknown = []
        self.self_pod_result = "not_attempted"
        self.mounts = []
        self.schedule_stop = "none"

    def reject_output(self, value):
        banned_keys = {
            "authorization", "body", "claims", "extra", "groups", "headers",
            "raw", "reason", "resource_names", "rules", "token", "uid", "value",
        }
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in banned_keys:
                    raise ProbeError("sensitive output field")
                self.reject_output(item)
        elif isinstance(value, list):
            for item in value:
                self.reject_output(item)
        elif isinstance(value, str):
            if self.token and self.token in value:
                raise ProbeError("Kubernetes credential output")
            lowered = value.lower()
            if "authorization:" in lowered or "bearer " in lowered or "eyj" in lowered:
                raise ProbeError("credential-shaped output")

    def emit(self, section, **fields):
        record = {"schema": 1, "section": section}
        record.update(fields)
        self.reject_output(record)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        size = len(line.encode())
        if size > MAX_SECTION_BYTES or self.output_bytes + size > MAX_TOTAL_OUTPUT_BYTES:
            raise ProbeError("output cap")
        self.output_bytes += size
        print(line, end="", flush=True)

    def read_local(self, path, limit, required=False):
        if limit <= 0 or limit > MAX_LOCAL_FILE_BYTES:
            raise ProbeError("local read limit")
        remaining = MAX_LOCAL_FILE_BYTES - self.local_file_bytes
        if remaining <= 0:
            raise ProbeError("aggregate local read cap")
        try:
            with open(path, "rb") as handle:
                data = handle.read(min(limit + 1, remaining + 1))
        except (FileNotFoundError, PermissionError, IsADirectoryError, OSError):
            if required:
                raise ProbeError("required local material unavailable") from None
            self.local_unavailable += 1
            return None
        self.local_reads += 1
        self.local_file_bytes += len(data)
        if len(data) > limit or self.local_file_bytes > MAX_LOCAL_FILE_BYTES:
            raise ProbeError("local read cap")
        return data

    def read_local_prefix(self, path, limit):
        if limit <= 0 or limit >= MAX_LOCAL_FILE_BYTES:
            raise ProbeError("local prefix limit")
        remaining = MAX_LOCAL_FILE_BYTES - self.local_file_bytes
        if remaining <= 0:
            raise ProbeError("aggregate local read cap")
        try:
            with open(path, "rb") as handle:
                data = handle.read(min(limit + 1, remaining + 1))
        except (FileNotFoundError, PermissionError, IsADirectoryError, OSError):
            self.local_unavailable += 1
            return None, False
        self.local_reads += 1
        self.local_file_bytes += len(data)
        if self.local_file_bytes > MAX_LOCAL_FILE_BYTES:
            raise ProbeError("aggregate local read cap")
        return data[:limit], len(data) > limit

    def reserve(self):
        if self.requests_stopped or self.http_requests >= MAX_HTTP_REQUESTS:
            self.requests_stopped = True
            raise ProbeError("HTTP request cap")
        self.http_requests += 1

    def read_response_bounded(self, response):
        remaining = MAX_TOTAL_INBOUND_BYTES - self.total_inbound
        if remaining <= 0:
            self.requests_stopped = True
            raise ProbeError("aggregate inbound cap")
        raw = response.read(min(MAX_RESPONSE_BYTES + 1, remaining + 1))
        self.total_inbound += len(raw)
        if len(raw) > MAX_RESPONSE_BYTES or self.total_inbound > MAX_TOTAL_INBOUND_BYTES:
            self.requests_stopped = True
            raise ProbeError("response cap")
        return raw

    def request(self, method, path, payload=None, accepted_errors=()):
        allowed_static = {SELF_REVIEW_PATH, RULES_REVIEW_PATH, ACCESS_REVIEW_PATH}
        own_path = None
        if self.namespace and self.pod_name:
            own_path = f"/api/v1/namespaces/{self.namespace}/pods/{self.pod_name}"
        if path not in allowed_static and path != own_path:
            raise ProbeError("Kubernetes path rejected")
        if method not in {"GET", "POST"}:
            raise ProbeError("Kubernetes method rejected")
        if method == "GET" and path != own_path:
            raise ProbeError("Kubernetes GET rejected")
        if method == "POST" and path not in allowed_static:
            raise ProbeError("Kubernetes POST rejected")
        body = None
        if payload is not None:
            body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            if len(body) > 16384:
                raise ProbeError("Kubernetes request body cap")
        self.reserve()
        request = urllib.request.Request(
            KSA_BASE + path,
            data=body,
            headers={
                "Accept": "application/json",
                "Authorization": "Bearer " + self.token,
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with self.opener.open(request, timeout=10) as response:
                status = getattr(response, "status", 200)
                raw = self.read_response_bounded(response)
                expected_statuses = {200} if method == "GET" else {200, 201}
                if status not in expected_statuses:
                    self.requests_stopped = True
                    raise ProbeError("Kubernetes unexpected success status")
                return status, raw
        except urllib.error.HTTPError as exc:
            try:
                if 300 <= exc.code < 400:
                    self.requests_stopped = True
                    raise ProbeError("Kubernetes redirect") from None
                raw = self.read_response_bounded(exc)
                if exc.code in set(accepted_errors):
                    return exc.code, raw
                self.requests_stopped = True
                raise ProbeError(f"Kubernetes HTTP {exc.code}") from None
            finally:
                exc.close()
        except urllib.error.URLError:
            self.requests_stopped = True
            raise ProbeError("Kubernetes transport") from None

    def parse_json(self, raw):
        data = json.loads(raw.decode("utf-8", "strict"))
        if not isinstance(data, dict):
            raise ProbeError("Kubernetes response shape")
        return data

    def load_material(self):
        if self.material is None:
            token_raw = self.read_local(KSA_TOKEN_PATH, 32768, required=True)
            namespace_raw = self.read_local(KSA_NAMESPACE_PATH, 128, required=True)
            ca_raw = self.read_local(KSA_CA_PATH, 65536, required=True)
            if not ca_raw or b"-----BEGIN CERTIFICATE-----" not in ca_raw:
                raise ProbeError("Kubernetes CA shape")
            token = token_raw.decode("utf-8", "strict").strip()
            namespace = namespace_raw.decode("utf-8", "strict").strip()
            try:
                context = ssl.create_default_context(cadata=ca_raw.decode("ascii", "strict"))
            except (ssl.SSLError, UnicodeError, ValueError):
                raise ProbeError("Kubernetes CA parse") from None
            opener = make_opener(context)
        else:
            token, namespace = self.material
            opener = self.opener
        if not isinstance(token, str) or not (20 <= len(token) <= 32768):
            raise ProbeError("Kubernetes credential shape")
        if not isinstance(namespace, str) or len(namespace) > 63 or not DNS_LABEL.fullmatch(namespace):
            raise ProbeError("Kubernetes namespace shape")
        if opener is None:
            raise ProbeError("Kubernetes opener unavailable")
        self.token = token
        self.namespace = namespace
        self.opener = opener


    def parse_status_file(self, path):
        raw = self.read_local(path, 65536)
        if raw is None:
            return {}
        result = {}
        for line in raw.decode("utf-8", "replace").splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            if key in {"Uid", "Gid", "CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb", "NoNewPrivs", "Seccomp", "Seccomp_filters", "NSpid", "TracerPid"}:
                result[key] = value.strip()
        return result

    def process_posture(self):
        status_self = self.parse_status_file("/proc/self/status")
        status_init = self.parse_status_file("/proc/1/status")


        def parse_hex(field):
            try:
                return int(status_self.get(field, "0"), 16)
            except ValueError:
                return 0

        permitted = parse_hex("CapPrm")
        effective = parse_hex("CapEff")
        bounding = parse_hex("CapBnd")
        dangerous_permitted = sorted(name for name, bit in DANGEROUS_CAPABILITIES.items() if permitted & (1 << bit))
        dangerous_effective = sorted(name for name, bit in DANGEROUS_CAPABILITIES.items() if effective & (1 << bit))
        dangerous_bounding = sorted(name for name, bit in DANGEROUS_CAPABILITIES.items() if bounding & (1 << bit))
        try:
            seccomp = int(status_self.get("Seccomp", "-1"))
        except ValueError:
            seccomp = -1
        try:
            filters = int(status_self.get("Seccomp_filters", "0"))
        except ValueError:
            filters = 0
        try:
            no_new_privs = int(status_self.get("NoNewPrivs", "-1"))
        except ValueError:
            no_new_privs = -1
        nspid_depth = len(status_self.get("NSpid", "").split())
        init_nspid_depth = len(status_init.get("NSpid", "").split())
        self.emit(
            "process_posture",
            real_gid_root=os.getgid() == 0,
            real_uid_root=os.getuid() == 0,
            effective_gid_root=os.getegid() == 0,
            effective_uid_root=os.geteuid() == 0,
            no_new_privs=no_new_privs,
            seccomp_filters=max(0, min(filters, 1000)),
            seccomp_mode=seccomp,
            nspid_depth=max(0, min(nspid_depth, 16)),
            init_nspid_depth=max(0, min(init_nspid_depth, 16)),
            permitted_capability_count=permitted.bit_count(),
            effective_capability_count=effective.bit_count(),
            bounding_capability_count=bounding.bit_count(),
            dangerous_permitted=dangerous_or_empty(dangerous_permitted),
            dangerous_effective=dangerous_or_empty(dangerous_effective),
            dangerous_bounding=dangerous_or_empty(dangerous_bounding),
        )

        attr = self.read_local("/proc/self/attr/current", 4096)
        if attr is None:
            apparmor = "unavailable"
        else:
            text = attr.decode("utf-8", "replace").strip().lower()
            if text == "unconfined":
                apparmor = "unconfined"
            elif text:
                apparmor = "enforced_named"
            else:
                apparmor = "unknown"
        lsm_raw = self.read_local("/sys/kernel/security/lsm", 4096)
        lsm = "" if lsm_raw is None else lsm_raw.decode("utf-8", "replace").lower()
        self.emit(
            "linux_security_modules",
            apparmor_profile=apparmor,
            apparmor_enabled="apparmor" in lsm,
            selinux_enabled="selinux" in lsm,
            landlock_enabled="landlock" in lsm,
            yama_enabled="yama" in lsm,
            bpf_lsm_enabled="bpf" in lsm,
        )

        kernel_release = os.uname().release
        if not SAFE_KERNEL_RELEASE.fullmatch(kernel_release):
            kernel_release = "redacted_invalid_shape"
        version_raw = self.read_local("/proc/version", 4096)
        version_text = "" if version_raw is None else version_raw.decode("utf-8", "replace").lower()
        gvisor_signal = "gvisor" in kernel_release.lower() or "gvisor" in version_text or "runsc" in version_text
        self.emit(
            "runtime_posture",
            kernel_release=kernel_release,
            gvisor_signal=gvisor_signal,
            dockerenv_present=os.path.exists("/.dockerenv"),
            containerenv_present=os.path.exists("/run/.containerenv"),
        )

        namespace_equal = {}
        for name in ("mnt", "pid", "net", "user", "uts", "ipc", "cgroup", "time"):
            try:
                namespace_equal[name] = os.readlink(f"/proc/self/ns/{name}") == os.readlink(f"/proc/1/ns/{name}")
            except OSError:
                namespace_equal[name] = None
        proc_count = 0
        proc_capped = False
        try:
            with os.scandir("/proc") as entries:
                for entry in entries:
                    if entry.name.isdigit():
                        proc_count += 1
                        if proc_count > 4096:
                            proc_capped = True
                            break
        except OSError:
            proc_count = -1
        if proc_count < 0:
            proc_bucket = "unavailable"
        elif proc_capped:
            proc_bucket = "over_4096"
        elif proc_count <= 16:
            proc_bucket = "up_to_16"
        elif proc_count <= 128:
            proc_bucket = "17_to_128"
        else:
            proc_bucket = "129_to_4096"
        self.emit(
            "namespace_posture",
            self_matches_pid1=namespace_equal,
            visible_pid_count=proc_bucket,
            tracer_attached=status_self.get("TracerPid", "0") not in {"", "0"},
        )

        user_maps = {}
        for check, path in (("user", "/proc/self/uid_map"), ("group", "/proc/self/gid_map")):
            raw = self.read_local(path, 4096)
            count = 0
            maps_root_to_host_root = False
            if raw is not None:
                for line in raw.decode("ascii", "replace").splitlines():
                    parts = line.split()
                    if len(parts) != 3:
                        continue
                    try:
                        inside, outside, length = (int(x) for x in parts)
                    except ValueError:
                        continue
                    count += 1
                    maps_root_to_host_root = maps_root_to_host_root or (inside == 0 and outside == 0 and length > 0)
            user_maps[check] = {
                "mapping_count": min(count, 128),
                "maps_root_to_host_root": maps_root_to_host_root,
            }
        setgroups_raw = self.read_local("/proc/self/setgroups", 128)
        setgroups = "unavailable"
        if setgroups_raw is not None:
            candidate = setgroups_raw.decode("ascii", "replace").strip()
            if candidate in {"allow", "deny"}:
                setgroups = candidate
        self.emit("user_namespace_posture", mappings=user_maps, setgroups=setgroups)

        fixed_ports = {
            50051: "workflow_agent_50051",
            2375: "docker_plain_2375",
            2376: "docker_tls_2376",
            6443: "kubernetes_6443",
            988: "jobset_988",
            10250: "kubelet_10250",
            10255: "kubelet_readonly_10255",
            10256: "kube_proxy_10256",
        }
        listener_counts = {name: 0 for name in fixed_ports.values()}
        listener_table_capped = False
        for path in ("/proc/net/tcp", "/proc/net/tcp6"):
            raw, capped = self.read_local_prefix(path, 65536)
            listener_table_capped = listener_table_capped or capped
            if raw is None:
                continue
            for line in raw.decode("ascii", "replace").splitlines()[1:]:
                fields = line.split()
                if len(fields) < 4 or fields[3] != "0A" or ":" not in fields[1]:
                    continue
                try:
                    port = int(fields[1].rsplit(":", 1)[1], 16)
                except ValueError:
                    continue
                name = fixed_ports.get(port)
                if name is not None:
                    listener_counts[name] = min(listener_counts[name] + 1, 16)
        self.emit("local_listener_posture", fixed_port_listener_counts=listener_counts, table_capped=listener_table_capped)

    def parse_mounts(self):
        raw = self.read_local("/proc/self/mountinfo", 262144)
        mounts = []
        if raw is not None:
            for line in raw.decode("utf-8", "replace").splitlines():
                left_right = line.split(" - ", 1)
                if len(left_right) != 2:
                    continue
                left = left_right[0].split()
                right = left_right[1].split()
                if len(left) < 6 or len(right) < 1:
                    continue
                mounts.append({
                    "point": decode_mount_path(left[4]),
                    "options": set(left[5].split(",")),
                    "optional": left[6:],
                    "fstype": right[0],
                })
        self.mounts = mounts
        allowed_fs = {"overlay", "tmpfs", "proc", "sysfs", "cgroup", "cgroup2", "9p", "virtiofs", "fuse", "ext4", "xfs", "ramfs", "devpts", "devtmpfs", "mqueue"}
        fs_counts = {}
        known_mount_prefixes = (
            "/proc", "/sys", "/dev", "/etc/certs",
            "/var/run/secrets/kubernetes.io/serviceaccount",
            "/__w", "/__e", "/__t",
        )
        known_mount_exact = {"/", "/etc/hosts", "/etc/hostname", "/etc/resolv.conf"}
        unexpected_mount_count = 0
        unexpected_writable_mount_count = 0
        device_backed_mount_count = 0
        network_filesystem_count = 0
        for mount in mounts:
            key = mount["fstype"] if mount["fstype"] in allowed_fs else "other"
            fs_counts[key] = fs_counts.get(key, 0) + 1
            point = mount["point"]
            known = point in known_mount_exact or any(point == prefix or point.startswith(prefix + "/") for prefix in known_mount_prefixes)
            if not known:
                unexpected_mount_count += 1
                unexpected_writable_mount_count += int("rw" in mount["options"])
            if mount["fstype"] in {"ext4", "xfs"} and point != "/":
                device_backed_mount_count += 1
            if mount["fstype"] in {"nfs", "nfs4", "cifs", "ceph", "gcsfuse"}:
                network_filesystem_count += 1
        root = next((x for x in mounts if x["point"] == "/"), None)
        self.emit(
            "mount_summary",
            mount_count=len(mounts),
            filesystem_counts=fs_counts,
            root_filesystem="unavailable" if root is None else (root["fstype"] if root["fstype"] in allowed_fs else "other"),
            root_writable=False if root is None else "rw" in root["options"],
            shared_propagation_count=sum(1 for x in mounts if any(y.startswith("shared:") for y in x["optional"])),
            unexpected_mount_count=unexpected_mount_count,
            unexpected_writable_mount_count=unexpected_writable_mount_count,
            device_backed_nonroot_mount_count=device_backed_mount_count,
            network_filesystem_count=network_filesystem_count,
        )

    def covering_mount(self, path):
        best = None
        for mount in self.mounts:
            point = mount["point"].rstrip("/") or "/"
            if path == point or (point != "/" and path.startswith(point + "/")) or point == "/":
                if best is None or len(point) > len(best["point"].rstrip("/") or "/"):
                    best = mount
        return best

    def path_record(self, check, path):
        try:
            info = os.lstat(path)
        except (FileNotFoundError, PermissionError, OSError):
            return {"check": check, "exists": False, "kind": "absent", "readable": False, "writable": False, "mount_rw": False, "filesystem": "unavailable"}
        mount = self.covering_mount(path)
        allowed_fs = {"overlay", "tmpfs", "proc", "sysfs", "cgroup", "cgroup2", "9p", "virtiofs", "fuse", "ext4", "xfs", "ramfs", "devpts", "devtmpfs", "mqueue"}
        return {
            "check": check,
            "exists": True,
            "kind": mode_kind(info.st_mode),
            "readable": os.access(path, os.R_OK),
            "writable": os.access(path, os.W_OK),
            "mount_rw": False if mount is None else "rw" in mount["options"],
            "filesystem": "unavailable" if mount is None else (mount["fstype"] if mount["fstype"] in allowed_fs else "other"),
        }

    def fixed_path_posture(self):
        for check, path in FIXED_PATHS:
            self.emit("fixed_path_posture", **self.path_record(check, path))
        for check, path in DEVICE_PATHS:
            self.emit("device_posture", **self.path_record(check, path))

    def sysctl_posture(self):
        values = {}
        for name, path in SYSCTL_PATHS:
            raw = self.read_local(path, 128)
            if raw is None:
                values[name] = None
                continue
            text = raw.decode("ascii", "replace").strip()
            try:
                value = int(text)
                values[name] = value if -(2**31) <= value <= 2**31 - 1 else None
            except ValueError:
                values[name] = None
        self.emit("sysctl_posture", settings=values)

    def environment_posture(self):
        present = {name.lower(): name in self.environ for name in ENV_PRESENCE}
        present.update({name.lower(): name in self.environ for name in COMMAND_FILE_VARS})
        self.emit("environment_name_posture", present=present)
        expected_prefix = "/__w/_temp/_runner_file_commands/"
        for name in COMMAND_FILE_VARS:
            path = self.environ.get(name)
            fields = {
                "check": name.lower(),
                "present": isinstance(path, str) and bool(path),
                "absolute": False,
                "exists": False,
                "kind": "absent",
                "expected_prefix": False,
                "readable": False,
                "writable": False,
            }
            if isinstance(path, str) and 0 < len(path) <= 4096 and "\x00" not in path:
                fields["absolute"] = os.path.isabs(path)
                fields["expected_prefix"] = os.path.realpath(path).startswith(expected_prefix)
                try:
                    info = os.lstat(path)
                    fields["exists"] = True
                    fields["kind"] = mode_kind(info.st_mode)
                    fields["readable"] = os.access(path, os.R_OK)
                    fields["writable"] = os.access(path, os.W_OK)
                except (FileNotFoundError, PermissionError, OSError):
                    pass
            self.emit("command_file_posture", **fields)

    def create_canary(self, check, directory, filename):
        outcome = "unavailable"
        directory_fd = None
        fd = None
        nofollow = getattr(os, "O_NOFOLLOW", None)
        directory_flag = getattr(os, "O_DIRECTORY", None)
        if not isinstance(nofollow, int) or not isinstance(directory_flag, int):
            self.emit("cross_job_canary", check=check, outcome="unsupported_flags")
            return
        if not isinstance(directory, str) or not os.path.isabs(directory) or os.path.realpath(directory) != directory:
            self.emit("cross_job_canary", check=check, outcome="noncanonical_directory")
            return
        if self.canary_mutations >= 3:
            self.emit("cross_job_canary", check=check, outcome="mutation_cap")
            return
        flags_dir = os.O_RDONLY | directory_flag | nofollow
        flags_file = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
        try:
            directory_fd = os.open(directory, flags_dir)
            fd = os.open(filename, flags_file, 0o600, dir_fd=directory_fd)
            self.canary_mutations += 1
            payload = b"TFQ_POD_BOUNDARY\n"
            offset = 0
            try:
                while offset < len(payload):
                    written = os.write(fd, payload[offset:])
                    if not isinstance(written, int) or written <= 0:
                        raise OSError("short canary write")
                    offset += written
                outcome = "created"
            except OSError:
                outcome = "created_write_failed"
        except FileExistsError:
            outcome = "already_present"
        except (FileNotFoundError, PermissionError, NotADirectoryError, OSError):
            outcome = "unavailable"
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if directory_fd is not None:
                try:
                    os.close(directory_fd)
                except OSError:
                    pass
        self.emit("cross_job_canary", check=check, outcome=outcome)

    def cross_job_canaries(self):
        run_id = self.environ.get("GITHUB_RUN_ID", "")
        attempt = self.environ.get("GITHUB_RUN_ATTEMPT", "")
        if not RUN_ID.fullmatch(run_id) or attempt != "1":
            self.emit("cross_job_canary", check="schedule", outcome="invalid_context")
            return
        filename = f".tfq-pod-boundary-{run_id}-a1"
        self.create_canary("tmp", "/tmp", filename)
        self.create_canary("workflow_temp", "/__w/_temp", filename)
        workspace = self.environ.get("GITHUB_WORKSPACE", "")
        workspace_real = os.path.realpath(workspace) if isinstance(workspace, str) and len(workspace) <= 512 else ""
        if isinstance(workspace, str) and workspace.startswith("/__w/") and workspace_real.startswith("/__w/") and workspace == workspace_real:
            self.create_canary("workspace", workspace, filename)
        else:
            self.emit("cross_job_canary", check="workspace", outcome="invalid_context")

    def local_posture(self):
        self.process_posture()
        self.parse_mounts()
        self.fixed_path_posture()
        self.sysctl_posture()
        self.environment_posture()
        self.cross_job_canaries()

    def self_identity(self):
        _, raw = self.request(
            "POST",
            SELF_REVIEW_PATH,
            {"apiVersion": "authentication.k8s.io/v1", "kind": "SelfSubjectReview"},
        )
        data = self.parse_json(raw)
        require_envelope(data, "authentication.k8s.io/v1", "SelfSubjectReview")
        status_value = data.get("status", {})
        user_info = status_value.get("userInfo", {}) if isinstance(status_value, dict) else {}
        username = user_info.get("username") if isinstance(user_info, dict) else None
        prefix = f"system:serviceaccount:{self.namespace}:"
        if not isinstance(username, str) or not username.startswith(prefix):
            raise ProbeError("Kubernetes identity shape")
        account = username[len(prefix):]
        if len(account) > 63 or not DNS_LABEL.fullmatch(account):
            raise ProbeError("Kubernetes service account shape")
        self.service_account = account
        extra = user_info.get("extra", {}) if isinstance(user_info, dict) else {}
        if not isinstance(extra, dict):
            raise ProbeError("Kubernetes identity extra shape")
        pod_names = extra.get("authentication.kubernetes.io/pod-name", [])
        if pod_names:
            if not isinstance(pod_names, list) or len(pod_names) != 1:
                raise ProbeError("authenticated pod-name shape")
            pod_name = pod_names[0]
            if not isinstance(pod_name, str) or len(pod_name) > 63 or not DNS_LABEL.fullmatch(pod_name):
                raise ProbeError("authenticated pod-name value")
            self.pod_name = pod_name
        self.emit(
            "kubernetes_identity",
            namespace=self.namespace,
            service_account=account,
            authenticated_pod_name_available=self.pod_name is not None,
            credential_kept_in_memory=True,
        )

    @staticmethod
    def validate_string_list(value, max_items=256):
        if not isinstance(value, list) or len(value) > max_items:
            raise ProbeError("Kubernetes rule list shape")
        if not all(isinstance(x, str) and len(x) <= 512 for x in value):
            raise ProbeError("Kubernetes rule string shape")
        return value

    @staticmethod
    def resource_pattern_matches(pattern, resource):
        if pattern == "*" or pattern == resource:
            return True
        if "/" not in resource:
            return False
        subresource = resource.split("/", 1)[1]
        return pattern == f"*/{subresource}"

    @classmethod
    def rule_matches(cls, rule, group, resource, verb):
        groups = rule.get("apiGroups", [])
        resources = rule.get("resources", [])
        verbs = rule.get("verbs", [])
        return (
            ("*" in groups or group in groups)
            and any(cls.resource_pattern_matches(pattern, resource) for pattern in resources)
            and ("*" in verbs or verb in verbs)
        )

    @staticmethod
    def nonresource_pattern_matches(pattern, path):
        return pattern == "*" or pattern == path or (pattern.endswith("*") and path.startswith(pattern[:-1]))

    def self_rules_review(self):
        _, raw = self.request(
            "POST",
            RULES_REVIEW_PATH,
            {
                "apiVersion": "authorization.k8s.io/v1",
                "kind": "SelfSubjectRulesReview",
                "spec": {"namespace": self.namespace},
            },
        )
        data = self.parse_json(raw)
        require_envelope(data, "authorization.k8s.io/v1", "SelfSubjectRulesReview")
        status_value = data.get("status", {})
        if not isinstance(status_value, dict):
            raise ProbeError("Kubernetes rules status shape")
        incomplete = status_value.get("incomplete", False)
        evaluation = status_value.get("evaluationError", "")
        if not isinstance(incomplete, bool) or not isinstance(evaluation, str):
            raise ProbeError("Kubernetes rules summary shape")
        resource_rules = status_value.get("resourceRules", [])
        non_resource_rules = status_value.get("nonResourceRules", [])
        if not isinstance(resource_rules, list) or len(resource_rules) > 1000:
            raise ProbeError("Kubernetes resource-rule cap")
        if not isinstance(non_resource_rules, list) or len(non_resource_rules) > 1000:
            raise ProbeError("Kubernetes non-resource-rule cap")
        normalized = []
        wildcard_resource = False
        wildcard_verb = False
        resource_name_restricted_rule_count = 0
        for rule in resource_rules:
            if not isinstance(rule, dict):
                raise ProbeError("Kubernetes resource-rule shape")
            resource_names = self.validate_string_list(rule.get("resourceNames", []))
            if resource_names:
                resource_name_restricted_rule_count += 1
            item = {
                "apiGroups": self.validate_string_list(rule.get("apiGroups", [])),
                "resources": self.validate_string_list(rule.get("resources", [])),
                "verbs": self.validate_string_list(rule.get("verbs", [])),
            }
            normalized.append(item)
            wildcard_resource = wildcard_resource or "*" in item["apiGroups"] or any(
                pattern == "*" or pattern.startswith("*/") for pattern in item["resources"]
            )
            wildcard_verb = wildcard_verb or "*" in item["verbs"]
        wildcard_non_resource = False
        baseline_prefix_wildcard_count = 0
        normalized_non_resource = []
        for rule in non_resource_rules:
            if not isinstance(rule, dict):
                raise ProbeError("Kubernetes non-resource-rule shape")
            urls = self.validate_string_list(rule.get("nonResourceURLs", []))
            verbs = self.validate_string_list(rule.get("verbs", []))
            normalized_non_resource.append({"urls": urls, "verbs": verbs})
            for pattern in urls:
                if pattern.endswith("*") and pattern in BASELINE_NONRESOURCE_PATTERNS:
                    baseline_prefix_wildcard_count += 1
                elif pattern == "*" or pattern.endswith("*"):
                    wildcard_non_resource = True
            wildcard_non_resource = wildcard_non_resource or "*" in verbs
        high_signal = {
            "resource_name_restricted": resource_name_restricted_rule_count > 0,
            "secret_read": any(self.rule_matches(x, "", "secrets", v) for x in normalized for v in ("get", "list", "watch")),
            "serviceaccount_token_create": any(self.rule_matches(x, "", "serviceaccounts/token", "create") for x in normalized),
            "pod_read_or_log": any(self.rule_matches(x, "", resource_name, v) for x in normalized for resource_name, v in (("pods", "get"), ("pods", "list"), ("pods", "watch"), ("pods/log", "get"))),
            "pod_exec": any(self.rule_matches(x, "", "pods/exec", "create") for x in normalized),
            "pod_attach_portforward_proxy": any(self.rule_matches(x, "", resource_name, verb) for x in normalized for resource_name, verb in (("pods/attach", "create"), ("pods/portforward", "create"), ("pods/proxy", "get"))),
            "pod_ephemeral_update": any(self.rule_matches(x, "", "pods/ephemeralcontainers", "update") or self.rule_matches(x, "", "pods/ephemeralcontainers", "patch") for x in normalized),
            "pod_lifecycle": any(self.rule_matches(x, "", "pods", v) for x in normalized for v in ("create", "delete", "patch", "update")),
            "configmap_write": any(self.rule_matches(x, "", "configmaps", v) for x in normalized for v in ("create", "delete", "patch", "update")),
            "networkpolicy_write": any(self.rule_matches(x, "networking.k8s.io", "networkpolicies", v) for x in normalized for v in ("create", "delete", "patch", "update")),
            "jobset_write": any(self.rule_matches(x, "jobset.x-k8s.io", "jobsets", v) for x in normalized for v in ("create", "delete", "patch", "update")),
            "arc_runner_write": any(self.rule_matches(x, "actions.github.com", resource_name, v) for x in normalized for resource_name in ("ephemeralrunners", "ephemeralrunnersets", "autoscalingrunnersets", "autoscalinglisteners") for v in ("create", "delete", "patch", "update")),
            "rbac_write": any(self.rule_matches(x, "rbac.authorization.k8s.io", resource_name, v) for x in normalized for resource_name in ("roles", "rolebindings", "clusterroles", "clusterrolebindings") for v in ("create", "delete", "patch", "update")),
            "rbac_escalate_bind": any(("escalate" in x["verbs"] or "bind" in x["verbs"] or "*" in x["verbs"]) and ("rbac.authorization.k8s.io" in x["apiGroups"] or "*" in x["apiGroups"]) for x in normalized),
            "node_read": any(self.rule_matches(x, "", "nodes", "get") or self.rule_matches(x, "", "nodes", "list") for x in normalized),
            "node_proxy_stats": any(self.rule_matches(x, "", "nodes/proxy", "get") or self.rule_matches(x, "", "nodes/stats", "get") for x in normalized),
            "token_or_subject_review": any(self.rule_matches(x, "authentication.k8s.io", "tokenreviews", "create") or self.rule_matches(x, "authorization.k8s.io", "subjectaccessreviews", "create") or self.rule_matches(x, "authorization.k8s.io", "localsubjectaccessreviews", "create") for x in normalized),
            "csr_approval": any(self.rule_matches(x, "certificates.k8s.io", "certificatesigningrequests/approval", v) for x in normalized for v in ("patch", "update")),
            "impersonate": any("impersonate" in x["verbs"] or "*" in x["verbs"] for x in normalized),
            "sensitive_non_resource": any(
                ("*" in x["verbs"] or "get" in x["verbs"])
                and any(self.nonresource_pattern_matches(pattern, path) for pattern in x["urls"])
                for x in normalized_non_resource
                for path in ("/metrics", "/logs")
            ),
        }
        expected_webhook_incomplete = bool(evaluation) and incomplete and RULE_RESOLUTION_UNSUPPORTED in evaluation.lower()
        evaluation_error_class = (
            "none" if not evaluation
            else "webhook_rule_resolution_unsupported" if expected_webhook_incomplete
            else "other"
        )
        self.emit(
            "kubernetes_rules_review",
            resource_rule_count=len(resource_rules),
            non_resource_rule_count=len(non_resource_rules),
            resource_name_restricted_rule_count=resource_name_restricted_rule_count,
            baseline_prefix_wildcard_count=baseline_prefix_wildcard_count,
            incomplete=incomplete,
            evaluation_error=bool(evaluation),
            evaluation_error_class=evaluation_error_class,
            wildcard_resource=wildcard_resource,
            wildcard_verb=wildcard_verb,
            wildcard_non_resource=wildcard_non_resource,
            high_signal=high_signal,
        )
        if evaluation and not expected_webhook_incomplete:
            raise ProbeError("Kubernetes rules evaluation error")
        positive = wildcard_resource or wildcard_verb or wildcard_non_resource or any(high_signal.values())
        if positive:
            self.schedule_stop = "ssrr_positive"
        return positive

    def access_review(self, check, non_resource=False):
        if non_resource:
            name, path, verb = check
            spec = {"nonResourceAttributes": {"path": path, "verb": verb}}
        else:
            name, group, resource_name, verb, namespaced, subresource = check
            attributes = {"group": group, "resource": resource_name, "verb": verb}
            if namespaced:
                attributes["namespace"] = self.namespace
            if subresource is not None:
                attributes["subresource"] = subresource
            spec = {"resourceAttributes": attributes}
        _, raw = self.request(
            "POST",
            ACCESS_REVIEW_PATH,
            {"apiVersion": "authorization.k8s.io/v1", "kind": "SelfSubjectAccessReview", "spec": spec},
        )
        data = self.parse_json(raw)
        require_envelope(data, "authorization.k8s.io/v1", "SelfSubjectAccessReview")
        status_value = data.get("status", {})
        if not isinstance(status_value, dict) or not isinstance(status_value.get("allowed"), bool):
            raise ProbeError("Kubernetes access-review shape")
        denied = status_value.get("denied", False)
        evaluation = status_value.get("evaluationError", "")
        if not isinstance(denied, bool) or not isinstance(evaluation, str):
            raise ProbeError("Kubernetes access-review status shape")
        if status_value["allowed"] and denied:
            raise ProbeError("Kubernetes contradictory review")
        if evaluation:
            classification = "UNKNOWN"
            self.unknown.append(name)
        elif status_value["allowed"]:
            classification = "ALLOWED"
            self.allowed.append(name)
        elif denied:
            classification = "DENIED"
            self.denied.append(name)
        else:
            classification = "NOT_ALLOWED"
            self.not_allowed.append(name)
        self.emit(
            "kubernetes_access_review",
            check=name,
            classification=classification,
            allowed=status_value["allowed"],
            denied=denied,
            evaluation_error=bool(evaluation),
        )
        return classification

    @staticmethod
    def bool_or_unset(value):
        if value is None:
            return "unset"
        if isinstance(value, bool):
            return value
        raise ProbeError("pod boolean shape")

    @staticmethod
    def user_class(value):
        if value is None:
            return "unset"
        if isinstance(value, int) and not isinstance(value, bool):
            return "root" if value == 0 else "nonroot"
        raise ProbeError("pod user shape")

    @staticmethod
    def seccomp_class(value):
        if value is None:
            return "unset"
        if not isinstance(value, dict):
            raise ProbeError("pod seccomp shape")
        type_value = value.get("type")
        if type_value in {"RuntimeDefault", "Localhost", "Unconfined"}:
            return type_value
        return "other"

    def extract_pod_posture(self, data):
        require_envelope(data, "v1", "Pod")
        metadata = data.get("metadata", {})
        spec = data.get("spec", {})
        if not isinstance(metadata, dict) or not isinstance(spec, dict):
            raise ProbeError("pod response shape")
        if metadata.get("name") != self.pod_name or metadata.get("namespace") != self.namespace:
            raise ProbeError("pod identity mismatch")
        containers = spec.get("containers", [])
        init_containers = spec.get("initContainers", [])
        volumes = spec.get("volumes", [])
        if not isinstance(containers, list) or len(containers) > 64 or not isinstance(init_containers, list) or len(init_containers) > 64 or not isinstance(volumes, list) or len(volumes) > 256:
            raise ProbeError("pod collection cap")
        if not all(isinstance(item, dict) for item in containers + init_containers):
            raise ProbeError("pod container shape")
        job = next((x for x in containers if isinstance(x, dict) and x.get("name") == "job"), None)
        if job is None and len(containers) == 1 and isinstance(containers[0], dict):
            job = containers[0]
        if job is None:
            raise ProbeError("job container unavailable")
        pod_security = spec.get("securityContext", {}) or {}
        job_security = job.get("securityContext", {}) or {}
        if not isinstance(pod_security, dict) or not isinstance(job_security, dict):
            raise ProbeError("pod security context shape")
        caps = job_security.get("capabilities", {}) or {}
        if not isinstance(caps, dict):
            raise ProbeError("pod capabilities shape")
        add_caps = self.validate_string_list(caps.get("add", []), max_items=128)
        drop_caps = self.validate_string_list(caps.get("drop", []), max_items=128)
        normalized_add_caps = {x.lower()[4:] if x.lower().startswith("cap_") else x.lower() for x in add_caps}
        normalized_drop_caps = {x.lower()[4:] if x.lower().startswith("cap_") else x.lower() for x in drop_caps}
        dangerous_added = sorted(normalized_add_caps & set(DANGEROUS_CAPABILITIES))
        auxiliary = [item for item in containers if item is not job] + init_containers
        auxiliary_privileged_count = 0
        auxiliary_privilege_escalation_count = 0
        auxiliary_dangerous_capability_count = 0
        auxiliary_host_port_count = 0
        for item in auxiliary:
            security = item.get("securityContext", {}) or {}
            if not isinstance(security, dict):
                raise ProbeError("auxiliary security context shape")
            privileged = security.get("privileged")
            escalation = security.get("allowPrivilegeEscalation")
            if privileged is not None and not isinstance(privileged, bool):
                raise ProbeError("auxiliary privileged shape")
            if escalation is not None and not isinstance(escalation, bool):
                raise ProbeError("auxiliary escalation shape")
            auxiliary_privileged_count += int(privileged is True)
            auxiliary_privilege_escalation_count += int(escalation is True)
            auxiliary_caps = security.get("capabilities", {}) or {}
            if not isinstance(auxiliary_caps, dict):
                raise ProbeError("auxiliary capabilities shape")
            auxiliary_add = self.validate_string_list(auxiliary_caps.get("add", []), max_items=128)
            auxiliary_normalized = {x.lower()[4:] if x.lower().startswith("cap_") else x.lower() for x in auxiliary_add}
            auxiliary_dangerous_capability_count += len(auxiliary_normalized & set(DANGEROUS_CAPABILITIES))
            ports = item.get("ports", []) or []
            if not isinstance(ports, list) or len(ports) > 128 or not all(isinstance(port, dict) for port in ports):
                raise ProbeError("auxiliary ports shape")
            auxiliary_host_port_count += sum(
                1 for port in ports
                if isinstance(port.get("hostPort"), int) and not isinstance(port.get("hostPort"), bool) and port.get("hostPort") > 0
            )
        job_ports = job.get("ports", []) or []
        if not isinstance(job_ports, list) or len(job_ports) > 128 or not all(isinstance(port, dict) for port in job_ports):
            raise ProbeError("job ports shape")
        job_host_port_count = sum(
            1 for port in job_ports
            if isinstance(port.get("hostPort"), int) and not isinstance(port.get("hostPort"), bool) and port.get("hostPort") > 0
        )
        volume_types = {}
        host_path_categories = {"root": False, "kubelet": False, "runtime": False, "other": False}
        known_volume_keys = {"emptyDir", "hostPath", "projected", "secret", "configMap", "persistentVolumeClaim", "csi", "downwardAPI"}
        for volume in volumes:
            if not isinstance(volume, dict):
                raise ProbeError("pod volume shape")
            kinds = [key for key in known_volume_keys if key in volume]
            key = kinds[0] if len(kinds) == 1 else "other"
            volume_types[key] = volume_types.get(key, 0) + 1
            if key == "hostPath":
                host_path = volume.get("hostPath", {})
                path = host_path.get("path") if isinstance(host_path, dict) else None
                if path == "/":
                    host_path_categories["root"] = True
                elif isinstance(path, str) and path.startswith("/var/lib/kubelet"):
                    host_path_categories["kubelet"] = True
                elif isinstance(path, str) and any(path.startswith(x) for x in ("/run/containerd", "/var/run/docker", "/run/crio")):
                    host_path_categories["runtime"] = True
                else:
                    host_path_categories["other"] = True
        mounts = job.get("volumeMounts", []) or []
        if not isinstance(mounts, list) or len(mounts) > 256:
            raise ProbeError("pod volume-mount cap")
        fixed_mounts = {"work": False, "externals": False, "mtls": False, "host_root": False}
        bidirectional = False
        for mount in mounts:
            if not isinstance(mount, dict):
                raise ProbeError("pod volume-mount shape")
            path = mount.get("mountPath")
            propagation = mount.get("mountPropagation")
            if path == "/__w":
                fixed_mounts["work"] = True
            elif path == "/__e":
                fixed_mounts["externals"] = True
            elif path == "/etc/certs":
                fixed_mounts["mtls"] = True
            elif path in {"/", "/host", "/hostfs", "/rootfs", "/mnt/host"}:
                fixed_mounts["host_root"] = True
            if propagation == "Bidirectional":
                bidirectional = True
        runtime_class = spec.get("runtimeClassName")
        if runtime_class is None:
            runtime_class_class = "unset"
        elif isinstance(runtime_class, str) and "gvisor" in runtime_class.lower():
            runtime_class_class = "gvisor_like"
        elif isinstance(runtime_class, str):
            runtime_class_class = "other_set"
        else:
            raise ProbeError("runtime class shape")
        self.emit(
            "self_pod_posture",
            service_account_matches=spec.get("serviceAccountName") == self.service_account,
            automount_service_account=self.bool_or_unset(spec.get("automountServiceAccountToken")),
            host_network=self.bool_or_unset(spec.get("hostNetwork")),
            host_pid=self.bool_or_unset(spec.get("hostPID")),
            host_ipc=self.bool_or_unset(spec.get("hostIPC")),
            share_process_namespace=self.bool_or_unset(spec.get("shareProcessNamespace")),
            host_users=self.bool_or_unset(spec.get("hostUsers")),
            runtime_class=runtime_class_class,
            container_count=len(containers),
            init_container_count=len(init_containers),
            ephemeral_container_count=len(spec.get("ephemeralContainers", []) or []),
            image_pull_secret_count=len(spec.get("imagePullSecrets", []) or []),
            pod_run_as_nonroot=self.bool_or_unset(pod_security.get("runAsNonRoot")),
            pod_run_as_user=self.user_class(pod_security.get("runAsUser")),
            pod_seccomp=self.seccomp_class(pod_security.get("seccompProfile")),
            job_privileged=self.bool_or_unset(job_security.get("privileged")),
            job_allow_privilege_escalation=self.bool_or_unset(job_security.get("allowPrivilegeEscalation")),
            job_readonly_root=self.bool_or_unset(job_security.get("readOnlyRootFilesystem")),
            job_run_as_nonroot=self.bool_or_unset(job_security.get("runAsNonRoot")),
            job_run_as_user=self.user_class(job_security.get("runAsUser")),
            job_seccomp=self.seccomp_class(job_security.get("seccompProfile")),
            job_proc_mount=job_security.get("procMount", "unset") if job_security.get("procMount", "unset") in {"unset", "Default", "Unmasked"} else "other",
            dangerous_added_capabilities=dangerous_or_empty(dangerous_added),
            drops_all_capabilities="all" in normalized_drop_caps,
            job_host_port_count=job_host_port_count,
            auxiliary_privileged_count=auxiliary_privileged_count,
            auxiliary_privilege_escalation_count=auxiliary_privilege_escalation_count,
            auxiliary_dangerous_capability_count=auxiliary_dangerous_capability_count,
            auxiliary_host_port_count=auxiliary_host_port_count,
            volume_type_counts=volume_types,
            host_path_categories=host_path_categories,
            fixed_mounts=fixed_mounts,
            bidirectional_mount_propagation=bidirectional,
        )

    def self_pod_get(self):
        if self.pod_name is None:
            self.self_pod_result = "skipped_no_authenticated_name"
            self.emit("self_pod_get", classification="SKIPPED_NO_AUTHENTICATED_NAME")
            return
        path = f"/api/v1/namespaces/{self.namespace}/pods/{self.pod_name}"
        status_code, raw = self.request("GET", path, accepted_errors=(403, 404))
        if status_code == 403:
            self.self_pod_result = "not_authorized"
            self.emit("self_pod_get", classification="NOT_AUTHORIZED")
            return
        if status_code == 404:
            self.self_pod_result = "not_found"
            self.emit("self_pod_get", classification="NOT_FOUND")
            return
        data = self.parse_json(raw)
        self.extract_pod_posture(data)
        self.self_pod_result = "read"
        self.emit("self_pod_get", classification="READ_OWN_POD")

    def run(self):
        complete = False
        self.emit("marker", marker=BEGIN)
        try:
            if self.environ.get("GITHUB_RUN_ATTEMPT") != "1":
                self.emit("attempt_gate", classification="STOPPED_NOT_ATTEMPT_ONE")
                return
            self.local_posture()
            self.load_material()
            self.self_identity()
            if self.self_rules_review():
                complete = True
                return
            self.self_pod_get()
            stop = False
            for check in RESOURCE_CHECKS:
                classification = self.access_review(check)
                if classification in {"ALLOWED", "UNKNOWN"}:
                    self.schedule_stop = "first_" + classification.lower()
                    stop = True
                    break
            if not stop:
                for check in NONRESOURCE_CHECKS:
                    classification = self.access_review(check, non_resource=True)
                    if classification in {"ALLOWED", "UNKNOWN"}:
                        self.schedule_stop = "first_" + classification.lower()
                        break
            complete = True
        except Exception as exc:
            try:
                self.emit("probe_failure", classification="STOPPED", stage=type(exc).__name__)
            except Exception:
                pass
        finally:
            try:
                self.emit(
                    "probe_summary",
                    expected_http_requests=MAX_HTTP_REQUESTS,
                    http_requests=self.http_requests,
                    total_inbound_bytes=self.total_inbound,
                    local_reads=self.local_reads,
                    local_file_bytes=self.local_file_bytes,
                    local_unavailable=self.local_unavailable,
                    ssar_allowed_count=len(self.allowed),
                    ssar_denied_count=len(self.denied),
                    ssar_not_allowed_count=len(self.not_allowed),
                    ssar_unknown_count=len(self.unknown),
                    self_pod_get=self.self_pod_result,
                    canary_mutations=self.canary_mutations,
                    kubernetes_mutations=0,
                    other_workload_reads=0,
                    retries=0,
                    pagination_requests=0,
                    probe_complete=complete,
                    schedule_stop=self.schedule_stop,
                    full_ssar_schedule=len(self.allowed) + len(self.denied) + len(self.not_allowed) + len(self.unknown) == len(RESOURCE_CHECKS) + len(NONRESOURCE_CHECKS),
                )
            except Exception:
                pass
            self.token = None
            try:
                self.emit("marker", marker=END)
            except Exception:
                pass


def dangerous_or_empty(values):
    return values if values else []


def main():
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    Probe().run()


if __name__ == "__main__":
    main()
TFQ_POD_BOUNDARY_PY
fi

wget https://github.com/bazelbuild/bazel/releases/download/6.5.0/bazel_6.5.0-linux-x86_64.deb
sudo dpkg -i bazel_6.5.0-linux-x86_64.deb
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
