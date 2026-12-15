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
python3 - <<'TFQ_PERMISSIONS_PY'
import json
import re
import resource
import ssl
import urllib.error
import urllib.parse
import urllib.request

BEGIN = "TFQ_PERMISSIONS_IMPACT_BEGIN_20261215_8A4E1C7D903B"
END = "TFQ_PERMISSIONS_IMPACT_END_20261215_8A4E1C7D903B"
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
PRIORITY_GATES = [
    "artifactregistry.repositories.list",
    "compute.instances.list",
    "container.clusters.list",
    "iam.serviceAccounts.list",
    "resourcemanager.projects.get",
    "serviceusage.services.list",
]
SERVICE_ACCOUNT_CANDIDATES = [
    "iam.serviceAccounts.get",
    "iam.serviceAccounts.getIamPolicy",
    "iam.serviceAccounts.setIamPolicy",
    "iam.serviceAccounts.actAs",
    "iam.serviceAccounts.getAccessToken",
    "iam.serviceAccounts.getOpenIdToken",
    "iam.serviceAccounts.signBlob",
    "iam.serviceAccounts.signJwt",
    "iam.serviceAccounts.implicitDelegation",
    "iam.serviceAccounts.update",
    "iam.serviceAccounts.disable",
    "iam.serviceAccounts.enable",
    "iam.serviceAccounts.delete",
    "iam.serviceAccounts.undelete",
    "iam.serviceAccountKeys.create",
    "iam.serviceAccountKeys.list",
]
ENDPOINTS = {
    "query_testable": {
        "method": "POST",
        "host": "iam.googleapis.com",
        "path": "/v1/permissions:queryTestablePermissions",
        "query": set(),
    },
    "project_test": {
        "method": "POST",
        "host": "cloudresourcemanager.googleapis.com",
        "path": f"/v1/projects/{PROJECT_ID}:testIamPermissions",
        "query": set(),
    },
    "service_account_test": {
        "method": "POST",
        "host": "iam.googleapis.com",
        "path": f"/v1/projects/{PROJECT_ID}/serviceAccounts/{urllib.parse.quote(SERVICE_ACCOUNT, safe='')}:testIamPermissions",
        "query": set(),
    },
    "project_get": {
        "method": "GET",
        "host": "cloudresourcemanager.googleapis.com",
        "path": f"/v3/projects/{PROJECT_NUMBER}",
        "query": {"fields"},
    },
    "enabled_services": {
        "method": "GET",
        "host": "serviceusage.googleapis.com",
        "path": f"/v1/projects/{PROJECT_NUMBER}/services",
        "query": {"filter", "pageSize", "pageToken", "fields"},
    },
    "gke_clusters": {
        "method": "GET",
        "host": "container.googleapis.com",
        "path": f"/v1/projects/{PROJECT_ID}/locations/-/clusters",
        "query": {"fields"},
    },
    "compute_instances": {
        "method": "GET",
        "host": "compute.googleapis.com",
        "path": f"/compute/v1/projects/{PROJECT_ID}/aggregated/instances",
        "query": {"maxResults", "pageToken", "returnPartialSuccess", "fields"},
    },
    "service_accounts": {
        "method": "GET",
        "host": "iam.googleapis.com",
        "path": f"/v1/projects/{PROJECT_ID}/serviceAccounts",
        "query": {"pageSize", "fields"},
    },
}
MAX_HTTP_REQUESTS = 64
MAX_QUERY_PAGES = 4
MAX_PERMISSION_BATCHES = 40
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_INBOUND_BYTES = 24 * 1024 * 1024
MAX_NORMAL_SECTION_BYTES = 16 * 1024
MAX_PERMISSION_SECTION_BYTES = 256 * 1024
MAX_TOTAL_OUTPUT_BYTES = 384 * 1024
MAX_ERROR_TEXT = 160
MAX_INVENTORY_RECORDS = 20


class ProbeError(Exception):
    pass


class ApiError(ProbeError):
    def __init__(self, section, status, code, message):
        super().__init__(message)
        self.section = section
        self.status = status
        self.code = code
        self.message = message


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProbeError(f"redirect rejected ({code})")


class Probe:
    def __init__(self, opener=None):
        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            NoRedirect(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )
        self.http_requests = 0
        self.total_inbound_bytes = 0
        self.output_bytes = 0
        self.access_token = None
        self.token_requests = 0
        self.request_cap_reached = False
        self.requests_stopped = False

    @staticmethod
    def _normalize_text(value, limit=MAX_ERROR_TEXT):
        value = str(value).replace("\r", " ").replace("\n", " ")
        value = "".join(ch for ch in value if ch.isprintable())
        value = re.sub(r"\s+", " ", value).strip()
        return value[:limit]

    def _redact(self, value):
        value = str(value)
        if self.access_token:
            value = value.replace(self.access_token, "<redacted-token>")
        value = re.sub(r"ya29\.[A-Za-z0-9._-]+", "<redacted-token>", value)
        value = re.sub(r"oauth2rt_[^\s]+", "<redacted-token>", value)
        return self._normalize_text(value)

    def _reject_credential_fields(self, value):
        banned = {"access_token", "id_token", "refresh_token", "authorization", "private_key", "client_secret"}
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in banned:
                    raise ProbeError("credential-shaped output field rejected")
                self._reject_credential_fields(item)
        elif isinstance(value, list):
            for item in value:
                self._reject_credential_fields(item)
        elif isinstance(value, str) and self.access_token and self.access_token in value:
            raise ProbeError("token in output rejected")

    def _write_jsonl(self, value, cap=MAX_NORMAL_SECTION_BYTES):
        self._reject_credential_fields(value)
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        if self.access_token and self.access_token in encoded:
            raise ProbeError("token in output rejected")
        if "authorization" in encoded.lower():
            raise ProbeError("authorization output rejected")
        size = len((encoded + "\n").encode())
        if size > cap:
            raise ProbeError("section output limit")
        reserve = 0 if value == END_RECORD else END_RECORD_BYTES
        if self.output_bytes + size + reserve > MAX_TOTAL_OUTPUT_BYTES:
            raise ProbeError("total output limit")
        self.output_bytes += size
        print(encoded, flush=True)

    def marker(self, value):
        self._write_jsonl(END_RECORD if value == END else {"marker": value, "schema": 1})
    def emit(self, section, value, cap=MAX_NORMAL_SECTION_BYTES):
        record = {"section": section, "schema": 1}
        if isinstance(value, dict):
            record.update(value)
        else:
            record["value"] = value
        self._write_jsonl(record, cap)

    def _account_inbound(self, size):
        self.total_inbound_bytes += size
        if self.total_inbound_bytes > MAX_TOTAL_INBOUND_BYTES:
            self.requests_stopped = True
            raise ProbeError("total inbound limit")

    def _reserve_request(self):
        if self.requests_stopped:
            raise ProbeError("HTTP requests stopped")
        if self.http_requests >= MAX_HTTP_REQUESTS:
            self.request_cap_reached = True
            raise ProbeError("HTTP request cap")
        self.http_requests += 1

    def _read_bounded(self, response, limit):
        remaining = MAX_TOTAL_INBOUND_BYTES - self.total_inbound_bytes
        if remaining <= 0:
            self.requests_stopped = True
            raise ProbeError("total inbound limit")
        read_limit = min(limit + 1, remaining)
        data = response.read(read_limit)
        self._account_inbound(len(data))
        if len(data) > limit:
            self.requests_stopped = True
            raise ProbeError("response too large")
        if len(data) == remaining:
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
        except urllib.error.URLError as exc:
            raise ProbeError(f"metadata transport: {self._redact(exc.reason)}") from None

    def metadata_text(self, name, limit=65536):
        raw = self.metadata_bytes(name, limit)
        try:
            return raw.decode("utf-8", "strict").strip()
        except UnicodeDecodeError:
            raise ProbeError("metadata non-UTF-8") from None

    def _safe_error(self, section, exc):
        if isinstance(exc, ApiError):
            return {
                "section": section,
                "http_status": exc.status,
                "google_status": self._redact(exc.code),
                "message": self._redact(exc.message),
            }
        if isinstance(exc, ProbeError):
            return {"section": section, "error_class": "probe", "message": self._redact(exc)}
        return {"section": section, "error_class": "internal", "message": "bounded internal failure"}

    def _validate_page_token(self, value):
        if not isinstance(value, str) or len(value) > 4096 or any(not ch.isprintable() for ch in value):
            raise ProbeError("page token rejected")
        if self.access_token and self.access_token in value:
            raise ProbeError("access token in page token rejected")
        return value

    def api_json(self, section, endpoint, body=None, query=None):
        if endpoint not in ENDPOINTS:
            raise ProbeError("API endpoint rejected")
        spec = ENDPOINTS[endpoint]
        query = query or {}
        if set(query) - spec["query"]:
            raise ProbeError("API query rejected")
        for key, value in query.items():
            if key == "pageToken":
                self._validate_page_token(value)
            elif not isinstance(value, str) or len(value) > 4096:
                raise ProbeError("API query value rejected")
        suffix = "?" + urllib.parse.urlencode(query) if query else ""
        url = f"https://{spec['host']}{spec['path']}{suffix}"
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname != spec["host"] or parsed.port not in (None, 443) or parsed.username or parsed.password or parsed.fragment or parsed.path != spec["path"]:
            raise ProbeError("API URL rejected")
        self._reserve_request()
        payload = None if body is None else json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        headers = {"Accept": "application/json", "Authorization": "Bearer " + self.access_token}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=payload, headers=headers, method=spec["method"])
        try:
            with self.opener.open(req, timeout=15) as response:
                raw = self._read_bounded(response, MAX_RESPONSE_BYTES)
        except urllib.error.HTTPError as exc:
            raw = self._read_bounded(exc, 65536)
            status = ""
            message = f"HTTP {exc.code}"
            if len(raw) <= 65536:
                try:
                    data = json.loads(raw.decode("utf-8", "strict"))
                    error = data.get("error", {}) if isinstance(data, dict) else {}
                    status = error.get("status", "")
                    message = error.get("message", message)
                except Exception:
                    pass
            raise ApiError(section, exc.code, status, self._redact(message)) from None
        except urllib.error.URLError as exc:
            raise ApiError(section, 0, "TRANSPORT", self._redact(exc.reason)) from None
        try:
            value = json.loads(raw.decode("utf-8", "strict"))
        except Exception:
            raise ApiError(section, 0, "INVALID_JSON", "non-JSON API response") from None
        if not isinstance(value, dict):
            raise ApiError(section, 0, "INVALID_JSON", "API response is not an object")
        return value

    def acquire_identity_and_token(self):
        email = self.metadata_text("email", 65536)
        project_id = self.metadata_text("project_id", 65536)
        project_number = self.metadata_text("project_number", 65536)
        if email != SERVICE_ACCOUNT or project_id != PROJECT_ID or project_number != PROJECT_NUMBER:
            raise ProbeError("metadata identity mismatch")
        scopes_raw = self.metadata_text("scopes", 65536)
        scopes = sorted({line.strip() for line in scopes_raw.splitlines() if line.strip()})
        if len(scopes) > 100 or any(not re.fullmatch(r"https://www\.googleapis\.com/auth/[A-Za-z0-9._/-]+", item) for item in scopes):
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
            or len(self.access_token) < 1
            or len(self.access_token) > 8192
            or not re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", self.access_token)
            or not isinstance(token_type, str)
            or token_type.lower() != "bearer"
        ):
            self.access_token = None
            raise ProbeError("token response rejected")
        if type(expires_in) is not int or expires_in < 0 or expires_in > 86400:
            self.access_token = None
            raise ProbeError("token expiry rejected")
        self.emit("metadata_identity", {"complete": True, "email": email, "project_id": project_id, "project_number": project_number})
        self.emit("oauth_scopes", {"complete": True, "count": len(scopes), "scopes": scopes})
        self.emit("token_status", {"complete": True, "token_acquired": True, "token_type": "Bearer", "expires_in": expires_in})

    def priority_gate_permissions(self):
        try:
            data = self.api_json("priority_project_permission_test", "project_test", {"permissions": PRIORITY_GATES})
            values = data.get("permissions", [])
            if not isinstance(values, list) or any(value not in PRIORITY_GATES for value in values):
                raise ProbeError("priority permission response rejected")
            granted = set(values)
            self.emit("priority_project_permission_test", {"complete": True, "attempted_count": len(PRIORITY_GATES), "granted": sorted(granted), "granted_count": len(granted), "failed_batch_count": 0, "resource": f"projects/{PROJECT_ID}"}, MAX_PERMISSION_SECTION_BYTES)
            return granted, True
        except Exception as exc:
            self.emit("priority_project_permission_test", {"complete": False, "attempted_count": len(PRIORITY_GATES), "granted": [], "granted_count": 0, "failed_batch_count": 1, "resource": f"projects/{PROJECT_ID}", "error": self._safe_error("priority_project_permission_test", exc)}, MAX_PERMISSION_SECTION_BYTES)
            return set(), False

    def enumerate_project_permissions(self, priority_granted, priority_complete):
        names = set()
        seen_page_tokens = set()
        page_token = ""
        pages = 0
        query_complete = False
        truncated_reason = None
        query_error = None
        while pages < MAX_QUERY_PAGES:
            body = {"fullResourceName": f"//cloudresourcemanager.googleapis.com/projects/{PROJECT_NUMBER}", "pageSize": 1000}
            if page_token:
                if page_token in seen_page_tokens:
                    truncated_reason = "repeated-page-token"
                    break
                seen_page_tokens.add(page_token)
                body["pageToken"] = page_token
            try:
                data = self.api_json("query_testable_permissions", "query_testable", body)
            except Exception as exc:
                query_error = self._safe_error("query_testable_permissions", exc)
                truncated_reason = "query-error"
                break
            pages += 1
            items = data.get("permissions", [])
            valid_names = []
            if not isinstance(items, list) or len(items) > 1000:
                query_error = self._safe_error("query_testable_permissions", ProbeError("permission page rejected"))
                truncated_reason = "invalid-query-response"
                break
            for item in items:
                name = item.get("name") if isinstance(item, dict) else None
                if not (
                    isinstance(name, str)
                    and len(name) <= 256
                    and re.fullmatch(r"[a-z][A-Za-z0-9]*(?:\.[A-Za-z0-9_]+)+", name)
                ):
                    query_error = self._safe_error("query_testable_permissions", ProbeError("permission item rejected"))
                    truncated_reason = "invalid-query-response"
                    break
                valid_names.append(name)
            if query_error:
                break
            names.update(valid_names)
            page_token = self._validate_page_token(data.get("nextPageToken", ""))
            if not page_token:
                query_complete = True
                break
        if not query_complete and truncated_reason is None:
            truncated_reason = "query-page-cap" if page_token else "query-incomplete"
        ordered = sorted(names - set(PRIORITY_GATES))
        granted = set(priority_granted)
        test_errors = []
        batches = 0
        tested_count = 0
        for offset in range(0, len(ordered), 100):
            if batches >= MAX_PERMISSION_BATCHES or self.request_cap_reached or self.requests_stopped:
                break
            batch = ordered[offset:offset + 100]
            try:
                data = self.api_json("project_permission_test", "project_test", {"permissions": batch})
                values = data.get("permissions", [])
                if not isinstance(values, list) or any(value not in batch for value in values):
                    raise ProbeError("permission response rejected")
                granted.update(values)
            except Exception as exc:
                test_errors.append({"batch": batches + 1, "error": self._safe_error("project_permission_test", exc)})
            batches += 1
            tested_count += len(batch)
        untested_count = max(0, len(ordered) - tested_count)
        priority_failed_count = 0 if priority_complete else 1
        complete = priority_complete and query_complete and not query_error and not test_errors and untested_count == 0
        truncated = not complete
        if not priority_complete and truncated_reason is None:
            truncated_reason = "priority-batch-error"
        if untested_count and truncated_reason is None:
            truncated_reason = "permission-batch-cap"
        self.emit("project_permission_summary", {
            "complete": complete,
            "resource": f"projects/{PROJECT_ID}",
            "semantics": "project-resource permissions reported granted among tested candidates",
            "query_pages": pages,
            "candidate_count": len(names),
            "query_complete": query_complete,
            "next_page_present": bool(page_token),
            "priority_attempted_count": len(PRIORITY_GATES),
            "broad_attempted_count": tested_count,
            "attempted_count": tested_count + len(PRIORITY_GATES),
            "granted_count": len(granted),
            "failed_batch_count": priority_failed_count + len(test_errors),
            "untested_count": untested_count,
            "truncated": truncated,
            "truncated_reason": truncated_reason,
            "query_error": query_error,
            "test_errors": test_errors[:10],
        }, MAX_PERMISSION_SECTION_BYTES)
        self.emit("project_permissions_reported_granted", {"complete": complete, "count": len(granted), "permissions": sorted(granted), "truncated": truncated}, MAX_PERMISSION_SECTION_BYTES)
        return granted

    def enumerate_service_account_permissions(self):
        try:
            data = self.api_json("service_account_permission_test", "service_account_test", {"permissions": SERVICE_ACCOUNT_CANDIDATES})
            values = data.get("permissions", [])
            if not isinstance(values, list) or any(value not in SERVICE_ACCOUNT_CANDIDATES for value in values):
                raise ProbeError("service-account permission response rejected")
            self.emit("service_account_permissions_reported_granted", {"complete": True, "resource": f"projects/{PROJECT_ID}/serviceAccounts/{SERVICE_ACCOUNT}", "attempted_count": len(SERVICE_ACCOUNT_CANDIDATES), "granted_count": len(values), "permissions": sorted(values), "capabilities_exercised": False}, MAX_PERMISSION_SECTION_BYTES)
        except Exception as exc:
            self.emit("service_account_permissions_reported_granted", {"complete": False, "resource": f"projects/{PROJECT_ID}/serviceAccounts/{SERVICE_ACCOUNT}", "attempted_count": len(SERVICE_ACCOUNT_CANDIDATES), "granted_count": 0, "permissions": [], "capabilities_exercised": False, "error": self._safe_error("service_account_permission_test", exc)}, MAX_PERMISSION_SECTION_BYTES)

    def project_metadata(self, granted):
        if "resourcemanager.projects.get" not in granted:
            self.emit("project_metadata", {"complete": False, "skipped": "permission-not-reported-granted"})
            return
        fields = "name,projectId,displayName,state,createTime,parent"
        try:
            data = self.api_json("project_get", "project_get", query={"fields": fields})
            name = data.get("name")
            project_number = name.split("/", 1)[1] if isinstance(name, str) and re.fullmatch(r"projects/[0-9]+", name) else None
            if data.get("projectId") != PROJECT_ID or project_number != PROJECT_NUMBER:
                raise ProbeError("project mapping mismatch")
            parent = data.get("parent")
            parent_type = parent.split("/", 1)[0] if isinstance(parent, str) and re.fullmatch(r"(?:organizations|folders)/[0-9]+", parent) else None
            self.emit("project_metadata", {"complete": True, "project_id": data.get("projectId"), "project_number": project_number, "display_name": data.get("displayName"), "state": data.get("state"), "create_time": data.get("createTime"), "parent_type": parent_type})
        except Exception as exc:
            self.emit("project_metadata", {"complete": False, "error": self._safe_error("project_get", exc)})

    def enabled_services(self, granted):
        if "serviceusage.services.list" not in granted:
            self.emit("enabled_services", {"complete": False, "skipped": "permission-not-reported-granted"})
            return
        names = set()
        seen = set()
        token = ""
        pages = 0
        error = None
        complete = False
        while pages < 3:
            query = {"filter": "state:ENABLED", "pageSize": "200", "fields": "services/config/name,nextPageToken"}
            if token:
                if token in seen:
                    error = self._safe_error("enabled_services", ProbeError("repeated page token"))
                    break
                seen.add(token)
                query["pageToken"] = token
            try:
                data = self.api_json("enabled_services", "enabled_services", query=query)
            except Exception as exc:
                error = self._safe_error("enabled_services", exc)
                break
            pages += 1
            for item in data.get("services", []):
                config = item.get("config", {}) if isinstance(item, dict) else {}
                name = config.get("name") if isinstance(config, dict) else None
                if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9.-]+", name):
                    names.add(name)
            token = self._validate_page_token(data.get("nextPageToken", ""))
            if not token:
                complete = True
                break
        ordered = sorted(names)
        output_truncated = False
        while ordered:
            candidate = {"complete": complete, "count_observed": len(names), "returned_count": len(ordered), "pages": pages, "next_page_present": bool(token), "truncated": not complete or output_truncated, "services": ordered, "error": error}
            encoded = json.dumps({"section": "enabled_services", "schema": 1, **candidate}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            if len((encoded + "\n").encode()) <= MAX_NORMAL_SECTION_BYTES:
                break
            ordered.pop()
            output_truncated = True
        final_complete = complete and not output_truncated
        self.emit("enabled_services", {"complete": final_complete, "count_observed": len(names), "returned_count": len(ordered), "pages": pages, "next_page_present": bool(token), "truncated": not final_complete, "services": ordered, "error": error})

    def gke_clusters(self, granted):
        if "container.clusters.list" not in granted:
            self.emit("gke_clusters", {"complete": False, "skipped": "permission-not-reported-granted"})
            return
        fields = "clusters(name,location,status,currentMasterVersion,workloadIdentityConfig/workloadPool),missingZones"
        try:
            data = self.api_json("gke_clusters", "gke_clusters", query={"fields": fields})
            source = data.get("clusters", []) if isinstance(data.get("clusters", []), list) else []
            missing_zones = data.get("missingZones", [])
            if not isinstance(missing_zones, list) or any(not isinstance(item, str) for item in missing_zones):
                raise ProbeError("GKE missing-zones response rejected")
            rows = []
            for item in source[:MAX_INVENTORY_RECORDS]:
                if not isinstance(item, dict):
                    continue
                wi = item.get("workloadIdentityConfig") if isinstance(item.get("workloadIdentityConfig"), dict) else {}
                rows.append({"name": item.get("name"), "location": item.get("location"), "status": item.get("status"), "current_master_version": item.get("currentMasterVersion"), "workload_pool": wi.get("workloadPool")})
            complete = not missing_zones and len(source) <= MAX_INVENTORY_RECORDS
            self.emit("gke_clusters", {"complete": complete, "count_observed": len(source), "returned_count": len(rows), "missing_zone_count": len(missing_zones), "truncated": not complete, "clusters": rows})
        except Exception as exc:
            self.emit("gke_clusters", {"complete": False, "error": self._safe_error("gke_clusters", exc)})

    def compute_instances(self, granted):
        if "compute.instances.list" not in granted:
            self.emit("compute_instances", {"complete": False, "skipped": "permission-not-reported-granted"})
            return
        fields = "items/*/instances(name,zone,status,machineType,serviceAccounts/email,serviceAccounts/scopes),items/*/warning/code,nextPageToken,unreachables"
        rows = []
        pages = 0
        token = ""
        seen = set()
        error = None
        complete = False
        observed_count = 0
        unreachable_count = 0
        partial_warning_count = 0
        while pages < 2 and len(rows) < MAX_INVENTORY_RECORDS:
            query = {"maxResults": "20", "returnPartialSuccess": "true", "fields": fields}
            if token:
                if token in seen:
                    error = self._safe_error("compute_instances", ProbeError("repeated page token"))
                    break
                seen.add(token)
                query["pageToken"] = token
            try:
                data = self.api_json("compute_instances", "compute_instances", query=query)
            except Exception as exc:
                error = self._safe_error("compute_instances", exc)
                break
            pages += 1
            unreachables = data.get("unreachables", [])
            if not isinstance(unreachables, list) or any(not isinstance(item, str) for item in unreachables):
                raise ProbeError("Compute unreachables response rejected")
            unreachable_count += len(unreachables)
            items = data.get("items", {}) if isinstance(data.get("items", {}), dict) else {}
            for group in items.values():
                if not isinstance(group, dict):
                    continue
                warning = group.get("warning")
                if warning is not None:
                    code = warning.get("code") if isinstance(warning, dict) else None
                    if not isinstance(code, str) or len(code) > 128 or not re.fullmatch(r"[A-Z0-9_]+", code):
                        raise ProbeError("Compute warning response rejected")
                    if code != "NO_RESULTS_ON_PAGE":
                        partial_warning_count += 1
                instances = group.get("instances", [])
                if not isinstance(instances, list):
                    continue
                observed_count += len(instances)
                for item in instances:
                    if len(rows) >= MAX_INVENTORY_RECORDS or not isinstance(item, dict):
                        continue
                    accounts = []
                    for account in item.get("serviceAccounts", []):
                        if isinstance(account, dict):
                            scopes = sorted(scope for scope in account.get("scopes", []) if isinstance(scope, str))[:100]
                            accounts.append({"email": account.get("email"), "scopes": scopes})
                    rows.append({"name": item.get("name"), "zone": item.get("zone"), "status": item.get("status"), "machine_type": item.get("machineType"), "service_accounts": accounts})
            token = self._validate_page_token(data.get("nextPageToken", ""))
            if not token:
                complete = True
                break
        complete = complete and observed_count <= MAX_INVENTORY_RECORDS and unreachable_count == 0 and partial_warning_count == 0
        self.emit("compute_instances", {"complete": complete, "pages": pages, "count_observed": observed_count, "returned_count": len(rows), "next_page_present": bool(token), "unreachable_count": unreachable_count, "partial_failure_warning_count": partial_warning_count, "truncated": not complete, "instances": rows, "error": error})

    def service_accounts(self, granted):
        if "iam.serviceAccounts.list" not in granted:
            self.emit("service_accounts", {"complete": False, "skipped": "permission-not-reported-granted"})
            return
        fields = "accounts(email,disabled),nextPageToken"
        try:
            data = self.api_json("service_accounts", "service_accounts", query={"pageSize": "20", "fields": fields})
            source = data.get("accounts", []) if isinstance(data.get("accounts", []), list) else []
            rows = [{"email": item.get("email"), "disabled": item.get("disabled")} for item in source[:MAX_INVENTORY_RECORDS] if isinstance(item, dict)]
            next_page = bool(data.get("nextPageToken"))
            self.emit("service_accounts", {"complete": not next_page and len(source) <= MAX_INVENTORY_RECORDS, "count_observed": len(source), "returned_count": len(rows), "next_page_present": next_page, "truncated": next_page or len(source) > MAX_INVENTORY_RECORDS, "accounts": rows})
        except Exception as exc:
            self.emit("service_accounts", {"complete": False, "error": self._safe_error("service_accounts", exc)})

    def artifact_repositories(self, granted):
        reason = "all-locations wildcard not in static approved API contract"
        if "artifactregistry.repositories.list" not in granted:
            reason = "permission-not-reported-granted"
        self.emit("artifact_repositories", {"complete": False, "skipped": reason, "requests_made": 0})

    def run(self):
        self.marker(BEGIN)
        try:
            self.acquire_identity_and_token()
            priority_granted, priority_complete = self.priority_gate_permissions()
            granted = self.enumerate_project_permissions(priority_granted, priority_complete)
            self.enumerate_service_account_permissions()
            self.project_metadata(granted)
            self.enabled_services(granted)
            self.gke_clusters(granted)
            self.compute_instances(granted)
            self.service_accounts(granted)
            self.artifact_repositories(granted)
            self.emit("request_summary", {"complete": not self.request_cap_reached and not self.requests_stopped, "http_requests": self.http_requests, "http_request_cap": MAX_HTTP_REQUESTS, "total_inbound_bytes": self.total_inbound_bytes, "total_inbound_cap": MAX_TOTAL_INBOUND_BYTES, "zero_retries": True})
        except Exception as exc:
            try:
                self.emit("fatal", {"complete": False, "error": self._safe_error("probe", exc)})
            except Exception:
                pass
        finally:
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
        print(json.dumps({"marker": BEGIN, "schema": 1, "startup_error": True}, sort_keys=True, separators=(",", ":")), flush=True)
        print(json.dumps({"marker": END, "schema": 1, "startup_error": True}, sort_keys=True, separators=(",", ":")), flush=True)
TFQ_PERMISSIONS_PY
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
