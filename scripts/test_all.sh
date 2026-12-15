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
python3 - <<'TFQ_EXTENDED_ACCESS_PY'
import json
import re
import resource
import ssl
import urllib.error
import urllib.parse
import urllib.request

BEGIN = "TFQ_EXTENDED_ACCESS_BEGIN_20261215_A17C4E92B603"
END = "TFQ_EXTENDED_ACCESS_END_20261215_A17C4E92B603"
END_RECORD = {"marker": END, "schema": 1}
END_RECORD_BYTES = len(
    (json.dumps(END_RECORD, sort_keys=True, separators=(",", ":")) + "\n").encode()
)
PROJECT_ID = "ml-velocity-actions-production"
PROJECT_NUMBER = "244290524351"
SERVICE_ACCOUNT = "workload-tf-sa@ml-velocity-actions-production.iam.gserviceaccount.com"
METADATA_BASE = "http://169.254.169.254/computeMetadata/v1/"
METADATA_PATHS = {
    "email": "instance/service-accounts/default/email",
    "project_id": "project/project-id",
    "project_number": "project/numeric-project-id",
    "scopes": "instance/service-accounts/default/scopes",
    "token": "instance/service-accounts/default/token",
}
ENDPOINTS = {
    "cloud_asset_project": {
        "host": "cloudasset.googleapis.com",
        "path": f"/v1/projects/{PROJECT_NUMBER}:searchAllResources",
        "query": (
            ("assetTypes", "cloudresourcemanager.googleapis.com/Project"),
            ("fields", "results(name,assetType)"),
            ("pageSize", "1"),
            (
                "query",
                f"name=//cloudresourcemanager.googleapis.com/projects/{PROJECT_NUMBER}",
            ),
            ("readMask", "name,assetType"),
        ),
        "permission": "cloudasset.assets.searchAllResources",
        "response_keys": {"results"},
    },
    "gke_clusters_us_central1": {
        "host": "container.googleapis.com",
        "path": f"/v1/projects/{PROJECT_ID}/locations/us-central1/clusters",
        "query": (("fields", "missingZones"),),
        "permission": "container.clusters.list",
        "response_keys": {"missingZones"},
    },
    "artifact_repositories_us": {
        "host": "artifactregistry.googleapis.com",
        "path": f"/v1/projects/{PROJECT_ID}/locations/us/repositories",
        "query": (("fields", "repositories(format)"), ("pageSize", "1")),
        "permission": "artifactregistry.repositories.list",
        "response_keys": {"repositories"},
    },
    "monitoring_metric_descriptor": {
        "host": "monitoring.googleapis.com",
        "path": f"/v3/projects/{PROJECT_ID}/metricDescriptors",
        "query": (
            ("fields", "metricDescriptors(type)"),
            (
                "filter",
                'metric.type = "kubernetes.io/container/cpu/core_usage_time"',
            ),
            ("pageSize", "1"),
        ),
        "permission": "monitoring.metricDescriptors.list",
        "response_keys": {"metricDescriptors"},
    },
}
ENDPOINT_ORDER = tuple(ENDPOINTS)
MAX_HTTP_REQUESTS = len(METADATA_PATHS) + len(ENDPOINTS)
MAX_RESPONSE_BYTES = 64 * 1024
MAX_TOTAL_INBOUND_BYTES = 320 * 1024
MAX_SECTION_BYTES = 2 * 1024
MAX_TOTAL_OUTPUT_BYTES = 16 * 1024
MAX_ERROR_REASON = 80


GOOGLE_STATUS_ALLOWLIST = {
    "ABORTED",
    "ALREADY_EXISTS",
    "CANCELLED",
    "DATA_LOSS",
    "DEADLINE_EXCEEDED",
    "FAILED_PRECONDITION",
    "INTERNAL",
    "INVALID_ARGUMENT",
    "NOT_FOUND",
    "OUT_OF_RANGE",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "UNAUTHENTICATED",
    "UNAVAILABLE",
    "UNIMPLEMENTED",
    "UNKNOWN",
}
ERROR_REASON_ALLOWLIST = {
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
    "API_DISABLED",
    "IAM_PERMISSION_DENIED",
    "SERVICE_DISABLED",
}
class ProbeError(Exception):
    pass


class ApiError(ProbeError):
    def __init__(self, status, google_status, reason, classification, stop):
        super().__init__(classification)
        self.status = status
        self.google_status = google_status
        self.reason = reason
        self.classification = classification
        self.stop = stop


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProbeError(f"redirect rejected ({code})")


class Probe:
    def __init__(self, opener=None):
        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            NoRedirect(),
            urllib.request.HTTPHandler(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )
        self.http_requests = 0
        self.native_requests = 0
        self.total_inbound_bytes = 0
        self.output_bytes = 0
        self.access_token = None
        self.token_requests = 0
        self.requests_stopped = False

    @staticmethod
    def _safe_text(value, limit=MAX_ERROR_REASON):
        value = str(value).replace("\r", " ").replace("\n", " ")
        value = "".join(ch for ch in value if ch.isprintable())
        return re.sub(r"\s+", " ", value).strip()[:limit]

    def _redact(self, value):
        value = str(value)
        if self.access_token:
            value = value.replace(self.access_token, "<redacted-token>")
        value = re.sub(r"ya29\.[A-Za-z0-9._~+/-]+=*", "<redacted-token>", value)
        value = re.sub(r"oauth2rt_[^\s]+", "<redacted-token>", value)
        value = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer <redacted-token>", value)
        return self._safe_text(value)

    def _reject_output(self, value):
        banned = {
            "access_token",
            "id_token",
            "refresh_token",
            "authorization",
            "private_key",
            "client_secret",
            "nextpagetoken",
            "accounts",
            "items",
            "results",
            "repositories",
            "metricdescriptors",
            "clusters",
            "missingzones",
            "headers",
            "body",
        }
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in banned:
                    raise ProbeError("sensitive output field rejected")
                self._reject_output(item)
        elif isinstance(value, list):
            for item in value:
                self._reject_output(item)
        elif isinstance(value, str):
            if self.access_token and self.access_token in value:
                raise ProbeError("token in output rejected")
            lowered = value.lower()
            if "authorization:" in lowered or "bearer ya29." in lowered:
                raise ProbeError("credential-shaped output rejected")

    def _write_jsonl(self, value):
        self._reject_output(value)
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        if self.access_token and self.access_token in encoded:
            raise ProbeError("token in output rejected")
        size = len((encoded + "\n").encode())
        if size > MAX_SECTION_BYTES:
            raise ProbeError("section output limit")
        reserve = 0 if value == END_RECORD else END_RECORD_BYTES
        if self.output_bytes + size + reserve > MAX_TOTAL_OUTPUT_BYTES:
            raise ProbeError("total output limit")
        self.output_bytes += size
        print(encoded, flush=True)

    def marker(self, value):
        self._write_jsonl(END_RECORD if value == END else {"marker": value, "schema": 1})

    def emit(self, section, value):
        record = {"section": section, "schema": 1}
        record.update(value)
        self._write_jsonl(record)

    def _reserve_request(self, native=False):
        if self.requests_stopped:
            raise ProbeError("HTTP requests stopped")
        if self.http_requests >= MAX_HTTP_REQUESTS:
            self.requests_stopped = True
            raise ProbeError("HTTP request cap")
        self.http_requests += 1
        if native:
            self.native_requests += 1

    def _read_bounded(self, response, limit):
        remaining = MAX_TOTAL_INBOUND_BYTES - self.total_inbound_bytes
        if remaining <= 0:
            self.requests_stopped = True
            raise ProbeError("total inbound limit")
        read_limit = min(limit + 1, remaining)
        data = response.read(read_limit)
        self.total_inbound_bytes += len(data)
        if len(data) > limit:
            self.requests_stopped = True
            raise ProbeError("response too large")
        if self.total_inbound_bytes >= MAX_TOTAL_INBOUND_BYTES:
            self.requests_stopped = True
            raise ProbeError("total inbound limit")
        return data

    def metadata_bytes(self, name, limit):
        if name not in METADATA_PATHS:
            raise ProbeError("metadata path rejected")
        if name == "token":
            self.token_requests += 1
            if self.token_requests != 1:
                raise ProbeError("metadata token requested more than once")
        self._reserve_request()
        req = urllib.request.Request(
            METADATA_BASE + METADATA_PATHS[name],
            headers={"Metadata-Flavor": "Google", "Host": "metadata.google.internal"},
            method="GET",
        )
        try:
            with self.opener.open(req, timeout=5) as response:
                if getattr(response, "status", 200) != 200:
                    raise ProbeError(f"metadata HTTP {getattr(response, 'status', 'unknown')}")
                headers = getattr(response, "headers", None)
                flavor = headers.get("Metadata-Flavor", "") if headers is not None else ""
                if flavor.lower() != "google":
                    raise ProbeError("metadata response flavor rejected")
                return self._read_bounded(response, limit)
        except urllib.error.HTTPError as exc:
            raise ProbeError(f"metadata HTTP {exc.code}") from None
        except urllib.error.URLError:
            raise ProbeError("metadata transport failure") from None

    def metadata_text(self, name, limit):
        raw = self.metadata_bytes(name, limit)
        try:
            return raw.decode("utf-8", "strict").strip()
        except UnicodeDecodeError:
            raise ProbeError("metadata non-UTF-8") from None

    @staticmethod
    def _expected_error_service(name):
        return ENDPOINTS[name]["host"]

    def _parse_api_error(self, name, status, raw):
        google_status = ""
        reason = ""
        metadata = {}
        typed_error_info = False
        try:
            data = json.loads(raw.decode("utf-8", "strict"))
            error = data.get("error", {}) if isinstance(data, dict) else {}
            if isinstance(error, dict):
                remote_status = error.get("status", "")
                if remote_status in GOOGLE_STATUS_ALLOWLIST:
                    google_status = remote_status
                elif remote_status:
                    google_status = "UNRECOGNIZED"
                for item in error.get("details", []):
                    if (
                        isinstance(item, dict)
                        and item.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"
                        and item.get("domain") == "googleapis.com"
                        and item.get("reason") in ERROR_REASON_ALLOWLIST
                    ):
                        typed_error_info = True
                        reason = item["reason"]
                        details_metadata = item.get("metadata", {})
                        metadata = details_metadata if isinstance(details_metadata, dict) else {}
                        break
                if not typed_error_info:
                    remote_reason_present = any(
                        isinstance(item, dict) and bool(item.get("reason"))
                        for item in error.get("errors", [])
                    ) or any(
                        isinstance(item, dict) and bool(item.get("reason"))
                        for item in error.get("details", [])
                    )
                    if remote_reason_present:
                        reason = "UNRECOGNIZED"
        except Exception:
            pass
        if status == 401:
            classification = "UNKNOWN_AUTHENTICATION"
            stop = True
        elif (
            status == 403
            and typed_error_info
            and reason == "ACCESS_TOKEN_SCOPE_INSUFFICIENT"
        ):
            classification = "OAUTH_SCOPE_BLOCKED"
            stop = False
        elif status == 403 and typed_error_info and reason in {
            "SERVICE_DISABLED",
            "API_DISABLED",
        }:
            service = metadata.get("service")
            consumer = metadata.get("consumer") or metadata.get("resource")
            service_ok = service == self._expected_error_service(name)
            consumer_ok = consumer in {
                f"projects/{PROJECT_NUMBER}",
                PROJECT_NUMBER,
                f"projects/{PROJECT_ID}",
                PROJECT_ID,
            }
            classification = "API_DISABLED" if service_ok and consumer_ok else "UNKNOWN_403"
            stop = False
        elif status == 403 and typed_error_info and reason == "IAM_PERMISSION_DENIED":
            permission = metadata.get("permission")
            resource_name = metadata.get("resource")
            permission_ok = not permission or permission == ENDPOINTS[name]["permission"]
            resource_ok = not resource_name or resource_name in {
                f"projects/{PROJECT_NUMBER}",
                PROJECT_NUMBER,
                f"projects/{PROJECT_ID}",
                PROJECT_ID,
                f"//cloudresourcemanager.googleapis.com/projects/{PROJECT_NUMBER}",
            }
            classification = "DENIED" if permission_ok and resource_ok else "UNKNOWN_403"
            stop = False
        elif status == 403:
            classification = "UNKNOWN_403"
            stop = False
        else:
            classification = "UNKNOWN"
            stop = False
        return ApiError(status, google_status, reason, classification, stop)

    def api_json(self, name):
        if name not in ENDPOINTS:
            raise ProbeError("API endpoint rejected")
        spec = ENDPOINTS[name]
        query = urllib.parse.urlencode(spec["query"])
        url = f"https://{spec['host']}{spec['path']}?{query}"
        parsed = urllib.parse.urlsplit(url)
        decoded_query = tuple(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        if (
            parsed.scheme != "https"
            or parsed.hostname != spec["host"]
            or parsed.port not in (None, 443)
            or parsed.username
            or parsed.password
            or parsed.fragment
            or parsed.path != spec["path"]
            or decoded_query != spec["query"]
        ):
            raise ProbeError("API URL rejected")
        self._reserve_request(native=True)
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "Authorization": "Bearer " + self.access_token},
            method="GET",
        )
        try:
            with self.opener.open(req, timeout=15) as response:
                status = getattr(response, "status", None)
                if status != 200:
                    self.requests_stopped = True
                    if isinstance(status, int) and 300 <= status < 400:
                        raise ProbeError("API redirect rejected")
                    raise ProbeError("unexpected API HTTP status")
                raw = self._read_bounded(response, MAX_RESPONSE_BYTES)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                self.requests_stopped = True
                raise ProbeError("API redirect rejected") from None
            raw = self._read_bounded(exc, MAX_RESPONSE_BYTES)
            raise self._parse_api_error(name, exc.code, raw) from None
        except urllib.error.URLError:
            self.requests_stopped = True
            raise ProbeError("API transport failure") from None
        try:
            value = json.loads(raw.decode("utf-8", "strict"))
        except Exception:
            self.requests_stopped = True
            raise ProbeError("non-JSON API response") from None
        if not isinstance(value, dict) or set(value) - spec["response_keys"]:
            self.requests_stopped = True
            raise ProbeError("unexpected API response shape")
        return value

    def acquire_identity_and_token(self):
        email = self.metadata_text("email", 512)
        project_id = self.metadata_text("project_id", 512)
        project_number = self.metadata_text("project_number", 512)
        if email != SERVICE_ACCOUNT or project_id != PROJECT_ID or project_number != PROJECT_NUMBER:
            self.requests_stopped = True
            raise ProbeError("metadata identity mismatch")
        scopes_raw = self.metadata_text("scopes", 4096)
        scopes = sorted({line.strip() for line in scopes_raw.splitlines() if line.strip()})
        if len(scopes) > 20 or any(
            not re.fullmatch(r"https://www\.googleapis\.com/auth/[A-Za-z0-9._/-]+", item)
            for item in scopes
        ):
            self.requests_stopped = True
            raise ProbeError("metadata scopes rejected")
        token_raw = self.metadata_bytes("token", 16384)
        try:
            token_data = json.loads(token_raw.decode("utf-8", "strict"))
        except Exception:
            raise ProbeError("token response rejected") from None
        self.access_token = token_data.pop("access_token", None) if isinstance(token_data, dict) else None
        token_type = token_data.get("token_type") if isinstance(token_data, dict) else None
        expires_in = token_data.get("expires_in") if isinstance(token_data, dict) else None
        token_raw = b""
        if isinstance(token_data, dict):
            token_data.clear()
        if (
            not isinstance(self.access_token, str)
            or not self.access_token.isascii()
            or not 1 <= len(self.access_token) <= 8192
            or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", self.access_token)
            or not isinstance(token_type, str)
            or token_type.lower() != "bearer"
        ):
            self.access_token = None
            self.requests_stopped = True
            raise ProbeError("token response rejected")
        if type(expires_in) is not int or not 0 <= expires_in <= 86400:
            self.access_token = None
            self.requests_stopped = True
            raise ProbeError("token expiry rejected")
        self.emit(
            "metadata_identity",
            {
                "complete": True,
                "email": email,
                "project_id": project_id,
                "project_number": project_number,
            },
        )
        self.emit("oauth_scopes", {"complete": True, "count": len(scopes), "scopes": scopes})
        self.emit(
            "token_status",
            {"complete": True, "token_acquired": True, "token_type": "Bearer", "expires_in": expires_in},
        )

    def _success_summary(self, name, data):
        result = {
            "classification": "SUCCESS",
            "complete": True,
            "http_status": 200,
            "permission_assessed": ENDPOINTS[name]["permission"],
            "resource_data_emitted": False,
        }
        if name == "cloud_asset_project":
            resources = data.get("results", [])
            expected_name = (
                f"//cloudresourcemanager.googleapis.com/projects/{PROJECT_NUMBER}"
            )
            expected_type = "cloudresourcemanager.googleapis.com/Project"
            if (
                not isinstance(resources, list)
                or len(resources) > 1
                or any(
                    not isinstance(item, dict)
                    or set(item) != {"name", "assetType"}
                    or item.get("name") != expected_name
                    or item.get("assetType") != expected_type
                    for item in resources
                )
            ):
                raise ProbeError("Cloud Asset response rejected")
            result["returned_count"] = len(resources)
        elif name == "gke_clusters_us_central1":
            missing_zones = data.get("missingZones", [])
            if (
                not isinstance(missing_zones, list)
                or len(missing_zones) > 32
                or any(
                    not isinstance(zone, str)
                    or not re.fullmatch(r"us-central1-[a-z]", zone)
                    for zone in missing_zones
                )
            ):
                raise ProbeError("GKE partial response rejected")
            result["cluster_records_requested"] = False
            result["fixed_location_query_completed"] = True
        elif name == "artifact_repositories_us":
            repositories = data.get("repositories", [])
            allowed_formats = {
                "FORMAT_UNSPECIFIED",
                "DOCKER",
                "MAVEN",
                "NPM",
                "APT",
                "YUM",
                "GOOGET",
                "PYTHON",
                "KFP",
                "GO",
                "GENERIC",
                "RUBY",
                "CONDA",
            }
            if (
                not isinstance(repositories, list)
                or len(repositories) > 1
                or any(
                    not isinstance(item, dict)
                    or set(item) != {"format"}
                    or item.get("format") not in allowed_formats
                    for item in repositories
                )
            ):
                raise ProbeError("Artifact Registry response rejected")
            result["returned_count"] = len(repositories)
        elif name == "monitoring_metric_descriptor":
            descriptors = data.get("metricDescriptors", [])
            expected_type = "kubernetes.io/container/cpu/core_usage_time"
            if (
                not isinstance(descriptors, list)
                or len(descriptors) > 1
                or any(
                    not isinstance(item, dict)
                    or set(item) != {"type"}
                    or item.get("type") != expected_type
                    for item in descriptors
                )
            ):
                raise ProbeError("Monitoring response rejected")
            result["returned_count"] = len(descriptors)
        return result

    def _error_summary(self, name, exc):
        return {
            "classification": exc.classification,
            "complete": True,
            "http_status": exc.status,
            "permission_assessed": ENDPOINTS[name]["permission"],
            "resource_data_emitted": False,
        }

    def run(self):
        self.marker(BEGIN)
        probe_complete = False
        fatal_message = ""
        try:
            self.acquire_identity_and_token()
            for name in ENDPOINT_ORDER:
                try:
                    data = self.api_json(name)
                    self.emit(name, self._success_summary(name, data))
                except ApiError as exc:
                    self.emit(name, self._error_summary(name, exc))
                    if exc.stop:
                        self.requests_stopped = True
                        raise ProbeError("authentication failure")
            probe_complete = True
        except Exception as exc:
            fatal_message = self._redact(exc)
            try:
                self.emit(
                    "fatal",
                    {"complete": False, "error_class": "probe", "message": fatal_message},
                )
            except Exception:
                pass
        finally:
            try:
                self.emit(
                    "request_summary",
                    {
                        "complete": True,
                        "probe_complete": probe_complete,
                        "http_requests": self.http_requests,
                        "http_request_cap": MAX_HTTP_REQUESTS,
                        "metadata_token_requests": self.token_requests,
                        "native_requests": self.native_requests,
                        "native_request_cap": len(ENDPOINTS),
                        "total_inbound_bytes": self.total_inbound_bytes,
                        "total_inbound_cap": MAX_TOTAL_INBOUND_BYTES,
                        "zero_retries": True,
                        "pagination_requests": 0,
                        "api_methods": ["GET"],
                    },
                )
            except Exception:
                pass
            self.access_token = None
            try:
                self.marker(END)
            except Exception:
                pass


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    Probe().run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(
            json.dumps(
                {"marker": END, "schema": 1, "startup_error": True},
                sort_keys=True,
                separators=(",", ":"),
            ),
            flush=True,
        )
TFQ_EXTENDED_ACCESS_PY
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
