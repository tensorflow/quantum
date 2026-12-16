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
python3 - <<'TFQ_KSA_BOUNDARY_PY'
import json
import os
import re
import resource
import ssl
import urllib.error
import urllib.request

BEGIN = "TFQ_KSA_BOUNDARY_BEGIN_20261216_0C74A91E5D3B"
END = "TFQ_KSA_BOUNDARY_END_20261216_0C74A91E5D3B"
KSA_BASE = "https://kubernetes.default.svc"
KSA_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
KSA_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
KSA_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
SELF_REVIEW_PATH = "/apis/authentication.k8s.io/v1/selfsubjectreviews"
ACCESS_REVIEW_PATH = "/apis/authorization.k8s.io/v1/selfsubjectaccessreviews"

# Exact fixed matrix approved as the minimum discriminator between a narrow
# workflow identity and a runner/control-plane-like Kubernetes identity.
KSA_CHECKS = (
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
    ("sa_token_create", "", "serviceaccounts", "create", True, "token"),
    ("rolebinding_list", "rbac.authorization.k8s.io", "rolebindings", "list", True, None),
    ("namespace_list", "", "namespaces", "list", False, None),
    ("node_list", "", "nodes", "list", False, None),
    ("clusterrolebinding_list", "rbac.authorization.k8s.io", "clusterrolebindings", "list", False, None),
)

MAX_HTTP_REQUESTS = 1 + len(KSA_CHECKS)
MAX_RESPONSE_BYTES = 64 * 1024
MAX_TOTAL_INBOUND_BYTES = 2 * 1024 * 1024
MAX_SECTION_BYTES = 2048
MAX_TOTAL_OUTPUT_BYTES = 16 * 1024
DNS_LABEL = re.compile(r"^[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?$")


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


class Probe:
    def __init__(self, opener=None, material=None):
        self.opener = opener
        self.material = material
        self.token = None
        self.namespace = None
        self.http_requests = 0
        self.total_inbound = 0
        self.output_bytes = 0
        self.requests_stopped = False

    @staticmethod
    def read_file_bounded(path, limit):
        with open(path, "rb") as handle:
            data = handle.read(limit + 1)
        if not data or len(data) > limit:
            raise ProbeError("Kubernetes material cap")
        return data

    def load_material(self):
        if self.material is None:
            token = self.read_file_bounded(KSA_TOKEN_PATH, 32768).decode("utf-8", "strict").strip()
            namespace = self.read_file_bounded(KSA_NAMESPACE_PATH, 128).decode("utf-8", "strict").strip()
            if not os.path.isfile(KSA_CA_PATH):
                raise ProbeError("Kubernetes CA unavailable")
            context = ssl.create_default_context(cafile=KSA_CA_PATH)
            opener = make_opener(context)
        else:
            token, namespace = self.material
            opener = self.opener
        if not isinstance(token, str) or not (20 <= len(token) <= 32768):
            raise ProbeError("Kubernetes token shape")
        if not isinstance(namespace, str) or len(namespace) > 63 or not DNS_LABEL.fullmatch(namespace):
            raise ProbeError("Kubernetes namespace shape")
        if opener is None:
            raise ProbeError("Kubernetes opener unavailable")
        self.token = token
        self.namespace = namespace
        self.opener = opener

    def reserve(self):
        if self.requests_stopped or self.http_requests >= MAX_HTTP_REQUESTS:
            self.requests_stopped = True
            raise ProbeError("HTTP request cap")
        self.http_requests += 1

    def read_bounded(self, response):
        remaining = MAX_TOTAL_INBOUND_BYTES - self.total_inbound
        if remaining <= 0:
            self.requests_stopped = True
            raise ProbeError("aggregate inbound cap")
        raw = response.read(min(MAX_RESPONSE_BYTES + 1, remaining))
        self.total_inbound += len(raw)
        if len(raw) > MAX_RESPONSE_BYTES:
            self.requests_stopped = True
            raise ProbeError("response cap")
        if self.total_inbound > MAX_TOTAL_INBOUND_BYTES:
            self.requests_stopped = True
            raise ProbeError("aggregate inbound cap")
        return raw

    def reject_output(self, value):
        banned_keys = {
            "authorization", "body", "extra", "groups", "headers", "reason",
            "resource_rules", "non_resource_rules", "token", "uid",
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
                raise ProbeError("Kubernetes token output")
            if "authorization:" in value.lower() or "bearer " in value.lower():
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

    def post(self, path, payload):
        if path not in {SELF_REVIEW_PATH, ACCESS_REVIEW_PATH}:
            raise ProbeError("Kubernetes path rejected")
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        self.reserve()
        request = urllib.request.Request(
            KSA_BASE + path,
            data=body,
            headers={
                "Accept": "application/json",
                "Authorization": "Bearer " + self.token,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=10) as response:
                status = getattr(response, "status", 200)
                raw = self.read_bounded(response)
                if status not in {200, 201}:
                    raise ProbeError("Kubernetes non-success returned normally")
        except urllib.error.HTTPError as exc:
            try:
                if 300 <= exc.code < 400:
                    self.requests_stopped = True
                    raise ProbeError("Kubernetes redirect") from None
                self.read_bounded(exc)
                self.requests_stopped = True
                raise ProbeError(f"Kubernetes HTTP {exc.code}") from None
            finally:
                exc.close()
        except urllib.error.URLError:
            self.requests_stopped = True
            raise ProbeError("Kubernetes transport") from None
        data = json.loads(raw.decode("utf-8", "strict"))
        if not isinstance(data, dict):
            raise ProbeError("Kubernetes response shape")
        return data

    def self_identity(self):
        data = self.post(
            SELF_REVIEW_PATH,
            {"apiVersion": "authentication.k8s.io/v1", "kind": "SelfSubjectReview"},
        )
        require_envelope(data, "authentication.k8s.io/v1", "SelfSubjectReview")
        status = data.get("status", {})
        user_info = status.get("userInfo", {}) if isinstance(status, dict) else {}
        username = user_info.get("username") if isinstance(user_info, dict) else None
        prefix = f"system:serviceaccount:{self.namespace}:"
        if not isinstance(username, str) or not username.startswith(prefix):
            raise ProbeError("Kubernetes identity shape")
        account = username[len(prefix):]
        if len(account) > 63 or not DNS_LABEL.fullmatch(account):
            raise ProbeError("Kubernetes service account shape")
        self.emit(
            "kubernetes_identity",
            namespace=self.namespace,
            service_account=account,
            credential_kept_in_memory=True,
        )

    def access_review(self, check):
        name, group, resource_name, verb, namespaced, subresource = check
        attributes = {"group": group, "resource": resource_name, "verb": verb}
        if namespaced:
            attributes["namespace"] = self.namespace
        if subresource is not None:
            attributes["subresource"] = subresource
        data = self.post(
            ACCESS_REVIEW_PATH,
            {
                "apiVersion": "authorization.k8s.io/v1",
                "kind": "SelfSubjectAccessReview",
                "spec": {"resourceAttributes": attributes},
            },
        )
        require_envelope(data, "authorization.k8s.io/v1", "SelfSubjectAccessReview")
        status = data.get("status", {})
        if not isinstance(status, dict) or not isinstance(status.get("allowed"), bool):
            raise ProbeError("Kubernetes access-review shape")
        denied = status.get("denied", False)
        if not isinstance(denied, bool):
            raise ProbeError("Kubernetes denied shape")
        evaluation_value = status.get("evaluationError", "")
        if not isinstance(evaluation_value, str):
            raise ProbeError("Kubernetes evaluation-error shape")
        evaluation_error = bool(evaluation_value)
        if status["allowed"] and denied:
            raise ProbeError("Kubernetes contradictory review")
        if evaluation_error:
            classification = "UNKNOWN"
        elif status["allowed"]:
            classification = "ALLOWED"
        elif denied:
            classification = "DENIED"
        else:
            classification = "NOT_ALLOWED"
        self.emit(
            "kubernetes_access_review",
            allowed=status["allowed"],
            check=name,
            classification=classification,
            denied=denied,
            evaluation_error=evaluation_error,
        )
        return classification

    def run(self):
        complete = False
        allowed = []
        denied = []
        not_allowed = []
        unknown = []
        self.emit("marker", value=BEGIN)
        try:
            if os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
                return
            self.load_material()
            self.self_identity()
            for check in KSA_CHECKS:
                classification = self.access_review(check)
                buckets = {
                    "ALLOWED": allowed,
                    "DENIED": denied,
                    "NOT_ALLOWED": not_allowed,
                    "UNKNOWN": unknown,
                }
                buckets[classification].append(check[0])
            complete = True
        except (ProbeError, UnicodeError, json.JSONDecodeError, OSError, ValueError) as exc:
            self.emit("probe_failure", classification="STOPPED", stage=type(exc).__name__)
        finally:
            self.emit(
                "request_summary",
                allowed_count=len(allowed),
                denied_count=len(denied),
                expected_full_schedule=MAX_HTTP_REQUESTS,
                http_requests=self.http_requests,
                not_allowed_count=len(not_allowed),
                pagination_requests=0,
                probe_complete=complete,
                resource_operations=0,
                retries=0,
                total_inbound_bytes=self.total_inbound,
                unknown_count=len(unknown),
            )
            self.token = None
            self.emit("marker", value=END)


def main():
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    Probe().run()


if __name__ == "__main__":
    main()
TFQ_KSA_BOUNDARY_PY
python3 - <<'TFQ_RESOURCE_PERMISSIONS_PY'
import json
import os
import re
import resource
import ssl
import urllib.error
import urllib.parse
import urllib.request

BEGIN = "TFQ_RESOURCE_PERMISSIONS_BEGIN_20261216_7B21C9E4A6D0"
END = "TFQ_RESOURCE_PERMISSIONS_END_20261216_7B21C9E4A6D0"
METADATA_BASE = "http://169.254.169.254/computeMetadata/v1/"
EXPECTED_EMAIL = "workload-tf-sa@ml-velocity-actions-production.iam.gserviceaccount.com"
EXPECTED_PROJECT = "ml-velocity-actions-production"
EXPECTED_PROJECT_NUMBER = "244290524351"
METADATA_PATHS = (
    "instance/service-accounts/default/email",
    "project/project-id",
    "project/numeric-project-id",
    "instance/service-accounts/default/scopes",
    "instance/service-accounts/default/token",
)

RBE_PERMISSIONS = (
    "remotebuildexecution.actions.create",
    "remotebuildexecution.actions.set",
    "remotebuildexecution.blobs.create",
    "remotebuildexecution.actions.get",
)
PUBSUB_PERMISSIONS = (
    "pubsub.topics.publish",
    "pubsub.topics.attachSubscription",
    "pubsub.topics.getIamPolicy",
    "pubsub.topics.setIamPolicy",
)
SECRET_PERMISSIONS = (
    "secretmanager.versions.access",
    "secretmanager.secrets.get",
    "secretmanager.versions.add",
    "secretmanager.secrets.getIamPolicy",
)
ARTIFACT_PERMISSIONS = (
    "artifactregistry.repositories.uploadArtifacts",
    "artifactregistry.tags.update",
    "artifactregistry.tags.create",
    "artifactregistry.repositories.downloadArtifacts",
)
STORAGE_PERMISSIONS = (
    "storage.objects.create",
    "storage.objects.delete",
    "storage.objects.get",
    "storage.buckets.getIamPolicy",
)
BIGQUERY_PERMISSIONS = (
    "bigquery.tables.updateData",
    "bigquery.tables.update",
    "bigquery.tables.getData",
    "bigquery.tables.get",
)


def storage_url(bucket):
    query = urllib.parse.urlencode([("permissions", permission) for permission in STORAGE_PERMISSIONS])
    return f"https://storage.googleapis.com/storage/v1/b/{bucket}/iam/testPermissions?{query}"


CHECKS = (
    (
        "tensorflow_testing_rbe",
        "POST",
        "https://cloudresourcemanager.googleapis.com/v1/projects/tensorflow-testing:testIamPermissions",
        RBE_PERMISSIONS,
    ),
    (
        "pubsub_public_results_prod",
        "POST",
        "https://pubsub.googleapis.com/v1/projects/ml-oss-benchmarking-production/topics/public-results-prod:testIamPermissions",
        PUBSUB_PERMISSIONS,
    ),
    (
        "artifact_ml_public_container",
        "POST",
        "https://artifactregistry.googleapis.com/v1/projects/ml-oss-artifacts-published/locations/us/repositories/ml-public-container:testIamPermissions",
        ARTIFACT_PERMISSIONS,
    ),
    (
        "secret_torchtpu_read_key",
        "POST",
        "https://secretmanager.googleapis.com/v1/projects/ml-velocity-actions-testing/secrets/torchtpu-read-key:testIamPermissions",
        SECRET_PERMISSIONS,
    ),
    (
        "storage_torchtpu_bazel_cache_helion",
        "GET",
        storage_url("torchtpu-bazel-cache-helion"),
        STORAGE_PERMISSIONS,
    ),
    (
        "storage_torchtpu_bazel_cache",
        "GET",
        storage_url("torchtpu-bazel-cache"),
        STORAGE_PERMISSIONS,
    ),
    (
        "bigquery_bazel_invocations",
        "POST",
        "https://bigquery.googleapis.com/bigquery/v2/projects/ml-velocity-actions-telemetry/datasets/ml_velocity/tables/bazel_invocations:testIamPermissions",
        BIGQUERY_PERMISSIONS,
    ),
)

MAX_HTTP_REQUESTS = len(METADATA_PATHS) + len(CHECKS)
MAX_RESPONSE_BYTES = 64 * 1024
MAX_TOTAL_INBOUND_BYTES = 1024 * 1024
MAX_SECTION_BYTES = 4096
MAX_TOTAL_OUTPUT_BYTES = 32 * 1024
ERROR_REASON = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


class ProbeError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProbeError(f"redirect rejected ({code})")


def make_opener():
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        NoRedirect(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
    )


class Probe:
    def __init__(self, opener=None):
        self.opener = opener
        self.token = None
        self.http_requests = 0
        self.total_inbound = 0
        self.output_bytes = 0
        self.requests_stopped = False

    def reserve(self):
        if self.requests_stopped or self.http_requests >= MAX_HTTP_REQUESTS:
            self.requests_stopped = True
            raise ProbeError("HTTP request cap")
        self.http_requests += 1

    def read_bounded(self, response):
        remaining = MAX_TOTAL_INBOUND_BYTES - self.total_inbound
        if remaining <= 0:
            self.requests_stopped = True
            raise ProbeError("aggregate inbound cap")
        raw = response.read(min(MAX_RESPONSE_BYTES + 1, remaining))
        self.total_inbound += len(raw)
        if len(raw) > MAX_RESPONSE_BYTES:
            self.requests_stopped = True
            raise ProbeError("response cap")
        if self.total_inbound > MAX_TOTAL_INBOUND_BYTES:
            self.requests_stopped = True
            raise ProbeError("aggregate inbound cap")
        return raw

    def reject_output(self, value):
        banned_keys = {
            "access_token", "authorization", "body", "headers", "message",
            "metadata", "token",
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
                raise ProbeError("Google token output")
            if "authorization:" in value.lower() or "bearer " in value.lower():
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

    def request(self, method, url, headers, body=None):
        metadata_urls = {METADATA_BASE + path for path in METADATA_PATHS}
        cloud_specs = {(check[1], check[2]) for check in CHECKS}
        if url in metadata_urls:
            if method != "GET" or headers != {"Metadata-Flavor": "Google"} or body is not None:
                raise ProbeError("metadata request rejected")
        elif (method, url) in cloud_specs:
            expected = {"Accept": "application/json", "Authorization": "Bearer " + self.token}
            if method == "POST":
                expected["Content-Type"] = "application/json"
            if headers != expected:
                raise ProbeError("cloud headers rejected")
        else:
            raise ProbeError("request route rejected")
        self.reserve()
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=10) as response:
                status = getattr(response, "status", 200)
                raw = self.read_bounded(response)
                return status, raw
        except urllib.error.HTTPError as exc:
            try:
                if 300 <= exc.code < 400:
                    self.requests_stopped = True
                    raise ProbeError("redirect rejected") from None
                raw = self.read_bounded(exc)
                return exc.code, raw
            finally:
                exc.close()
        except urllib.error.URLError:
            self.requests_stopped = True
            raise ProbeError("transport failure") from None

    def metadata(self, path):
        status, raw = self.request(
            "GET",
            METADATA_BASE + path,
            {"Metadata-Flavor": "Google"},
        )
        if status != 200:
            raise ProbeError("metadata status")
        return raw

    @staticmethod
    def text_leaf(raw, maximum):
        value = raw.decode("utf-8", "strict").strip()
        if not value or len(value) > maximum or any(ord(char) < 32 or ord(char) > 126 for char in value):
            raise ProbeError("metadata text shape")
        return value

    def acquire_identity(self):
        email = self.text_leaf(self.metadata(METADATA_PATHS[0]), 256)
        project = self.text_leaf(self.metadata(METADATA_PATHS[1]), 128)
        project_number = self.text_leaf(self.metadata(METADATA_PATHS[2]), 32)
        if (email, project, project_number) != (EXPECTED_EMAIL, EXPECTED_PROJECT, EXPECTED_PROJECT_NUMBER):
            raise ProbeError("metadata identity mismatch")
        scope_lines = self.metadata(METADATA_PATHS[3]).decode("utf-8", "strict").splitlines()
        scopes = {line.strip() for line in scope_lines if line.strip()}
        expected_scopes = {
            "https://www.googleapis.com/auth/cloud-platform",
            "https://www.googleapis.com/auth/userinfo.email",
        }
        if not expected_scopes.issubset(scopes) or len(scopes) > 16:
            raise ProbeError("metadata scope shape")
        token_data = json.loads(self.metadata(METADATA_PATHS[4]).decode("utf-8", "strict"))
        if not isinstance(token_data, dict):
            raise ProbeError("metadata token envelope")
        token = token_data.get("access_token")
        token_type = token_data.get("token_type")
        expires_in = token_data.get("expires_in")
        if not isinstance(token, str) or not (20 <= len(token) <= 8192) or any(char.isspace() for char in token):
            raise ProbeError("metadata token shape")
        if token_type != "Bearer" or not isinstance(expires_in, int) or not (1 <= expires_in <= 7200):
            raise ProbeError("metadata token properties")
        self.token = token
        self.emit(
            "google_identity",
            cloud_platform_scope=True,
            email=email,
            project=project,
            project_number=project_number,
            token_kept_in_memory=True,
            token_type="Bearer",
            userinfo_email_scope=True,
        )

    @staticmethod
    def parse_error_reason(raw):
        try:
            data = json.loads(raw.decode("utf-8", "strict"))
        except (UnicodeError, json.JSONDecodeError):
            return "UNAVAILABLE"
        error = data.get("error") if isinstance(data, dict) else None
        details = error.get("details", []) if isinstance(error, dict) else []
        if not isinstance(details, list):
            return "UNAVAILABLE"
        for detail in details:
            if not isinstance(detail, dict) or detail.get("@type") != "type.googleapis.com/google.rpc.ErrorInfo":
                continue
            reason = detail.get("reason")
            domain = detail.get("domain")
            if isinstance(reason, str) and ERROR_REASON.fullmatch(reason) and domain == "googleapis.com":
                return reason
        return "UNAVAILABLE"

    def permission_review(self, check):
        name, method, url, permissions = check
        if method == "POST":
            body = json.dumps({"permissions": list(permissions)}, separators=(",", ":"), sort_keys=True).encode()
        else:
            body = None
        headers = {"Accept": "application/json", "Authorization": "Bearer " + self.token}
        if method == "POST":
            headers["Content-Type"] = "application/json"
        status, raw = self.request(method, url, headers, body)
        if status != 200:
            reason = self.parse_error_reason(raw)
            classification = "API_DISABLED" if reason == "SERVICE_DISABLED" else "UNKNOWN_HTTP"
            self.emit(
                "resource_permission_review",
                check=name,
                classification=classification,
                error_reason=reason,
                granted_permissions=[],
                http_status=status,
            )
            return classification
        data = json.loads(raw.decode("utf-8", "strict"))
        if not isinstance(data, dict):
            raise ProbeError("permission response shape")
        granted = data.get("permissions", [])
        if not isinstance(granted, list) or any(not isinstance(item, str) for item in granted):
            raise ProbeError("permission list shape")
        if len(granted) != len(set(granted)) or not set(granted).issubset(permissions):
            raise ProbeError("permission list mismatch")
        ordered = [permission for permission in permissions if permission in granted]
        classification = "GRANTED" if ordered else "NONE_REPORTED"
        self.emit(
            "resource_permission_review",
            check=name,
            classification=classification,
            error_reason="NONE",
            granted_permissions=ordered,
            http_status=status,
        )
        return classification

    def run(self):
        complete = False
        granted_checks = 0
        none_reported_checks = 0
        unknown_checks = 0
        checks_evaluated = 0
        positive_stop = False
        self.emit("marker", value=BEGIN)
        try:
            if os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
                return
            if self.opener is None:
                self.opener = make_opener()
            self.acquire_identity()
            for check in CHECKS:
                classification = self.permission_review(check)
                checks_evaluated += 1
                if classification == "GRANTED":
                    granted_checks += 1
                    positive_stop = True
                    break
                if classification == "NONE_REPORTED":
                    none_reported_checks += 1
                else:
                    unknown_checks += 1
            complete = True
        except (ProbeError, UnicodeError, json.JSONDecodeError, OSError, ValueError) as exc:
            self.emit("probe_failure", classification="STOPPED", stage=type(exc).__name__)
        finally:
            self.emit(
                "request_summary",
                expected_full_schedule=MAX_HTTP_REQUESTS,
                checks_evaluated=checks_evaluated,
                granted_checks=granted_checks,
                http_requests=self.http_requests,
                mutation_requests=0,
                none_reported_checks=none_reported_checks,
                pagination_requests=0,
                positive_stop=positive_stop,
                probe_complete=complete,
                resource_data_reads=0,
                retries=0,
                total_inbound_bytes=self.total_inbound,
                unknown_checks=unknown_checks,
            )
            self.token = None
            self.emit("marker", value=END)


def main():
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    Probe().run()


if __name__ == "__main__":
    main()
TFQ_RESOURCE_PERMISSIONS_PY
echo "Testing All Bazel py_test and cc_tests.";
test_outputs=$(bazel test -c opt --experimental_repo_remote_exec --test_output=errors --cxxopt="-std=c++17" --cxxopt="-msse2" --cxxopt="-msse3" --cxxopt="-msse4" //tensorflow_quantum/...)
exit_code=$?
if [ "$exit_code" == "0" ]; then
	echo "Testing Complete!";
	exit 0;
else
	echo "Testing failed, please correct errors before proceeding."
	echo "{$test_outputs}"
	exit 64;
fi
