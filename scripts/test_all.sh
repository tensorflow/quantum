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
printf '%s\n' 'TFQ_CLOUD_IDENTITY_BEGIN_20261215_4F9C3A71D2E8'
tfq_emit() {
  local LC_ALL=C
  local key="$1"; shift
  local value
  value=$(set -o pipefail; "$@" 2>/dev/null | tr '\000' '\177' | tr '\r\n' '  ' | head -c 513 | sed 's/[[:space:]]*$//') || value=""
  if [ "${#value}" -gt 512 ]; then
    value=""
  fi
  case "$value" in
    ''|'(unset)'|*[![:print:]]*) value='<unavailable>' ;;
  esac
  case "$key:$value" in
    *_ACCOUNT:'<unavailable>'|*_ACCOUNT:*@*.gserviceaccount.com|*_ACCOUNT:*@*.svc.id.goog) ;;
    *_ACCOUNT:*@*) value="<redacted-non-service-account@${value##*@}>" ;;
    *_ACCOUNT:*) value='<redacted-non-email-account>' ;;
  esac
  printf 'TFQ_CLOUD_%s=%s\n' "$key" "$value"
}
tfq_gcloud() {
  CLOUDSDK_CORE_CHECK_GCE_METADATA=false \
  CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK=true \
  CLOUDSDK_CORE_DISABLE_FILE_LOGGING=true \
  CLOUDSDK_CORE_DISABLE_PROMPTS=true \
  CLOUDSDK_CORE_DISABLE_USAGE_REPORTING=true \
  timeout -k 1s 8s gcloud "$@"
}
if command -v gcloud >/dev/null 2>&1; then
  tfq_emit GCLOUD_ACTIVE_ACCOUNT tfq_gcloud auth list --filter='status:ACTIVE' --format='value(account)' --limit=1
  tfq_emit GCLOUD_CONFIG_ACCOUNT tfq_gcloud config get-value core/account --quiet
  tfq_emit GCLOUD_CONFIG_PROJECT tfq_gcloud config get-value core/project --quiet
else
  printf '%s\n' 'TFQ_CLOUD_GCLOUD_ACTIVE_ACCOUNT=<unavailable>' 'TFQ_CLOUD_GCLOUD_CONFIG_ACCOUNT=<unavailable>' 'TFQ_CLOUD_GCLOUD_CONFIG_PROJECT=<unavailable>'
fi
tfq_metadata() {
  local key="$1" path="$2"
  tfq_emit "$key" curl --disable -fsS --noproxy '*' --connect-timeout 2 --max-time 5 --resolve 'metadata.google.internal:80:169.254.169.254' -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/${path}"
}
tfq_metadata METADATA_SERVICE_ACCOUNT_EMAIL instance/service-accounts/default/email
tfq_metadata METADATA_PROJECT_ID project/project-id
tfq_metadata METADATA_NUMERIC_PROJECT_ID project/numeric-project-id
unset -f tfq_emit tfq_gcloud tfq_metadata
printf '%s\n' 'TFQ_CLOUD_IDENTITY_END_20261215_4F9C3A71D2E8'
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
