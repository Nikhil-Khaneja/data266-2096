"""Thin client for driving Kaggle kernels from this machine, over plain
HTTPS (urllib, stdlib only -- no local pip/kaggle-cli needed). All GPU
compute for this assignment runs on Kaggle; this script just pushes code,
waits for it to finish, and pulls back the results.

Credentials: reads the bearer token from the local, un-committed file
C:\\Users\\nikhil3.ADS-A51-836-10\\.kaggle\\kaggle_token.json
(format: {"api_token": "KGAT_..."}).
"""
import json
import time
import urllib.request

TOKEN_PATH = "C:\\Users\\nikhil3.ADS-A51-836-10\\.kaggle\\kaggle_token.json"
API_ROOT = "https://www.kaggle.com/api/v1"


def _token():
    with open(TOKEN_PATH, encoding="utf-8-sig") as f:
        return json.load(f)["api_token"]


def _request(method, path, body=None):
    url = API_ROOT + path
    headers = {"Authorization": "Bearer " + _token()}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def push_kernel(username, slug, title, code_text, enable_gpu, machine_shape, dataset_sources):
    # Note: on first creation Kaggle derives the real slug from `title`
    # (lowercased, hyphenated), ignoring the slug text here if they differ.
    # Pass the title-derived slug (from the first push's response "ref")
    # on every later call for the same kernel, or pushes will 409.
    body = {
        "slug": username + "/" + slug,
        "newTitle": title,
        "text": code_text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": enable_gpu,
        "enableInternet": True,
        "machineShape": machine_shape,
        "datasetDataSources": dataset_sources,
        "competitionDataSources": [],
        "kernelDataSources": [],
        "categoryIds": [],
    }
    return _request("POST", "/kernels/push", body)


def get_status(username, slug):
    path = "/kernels/status?userName=" + username + "&kernelSlug=" + slug
    return _request("GET", path)


def get_output(username, slug):
    path = "/kernels/output?userName=" + username + "&kernelSlug=" + slug
    return _request("GET", path)


def wait_for_completion(username, slug, poll_seconds, timeout_seconds):
    waited = 0
    while waited < timeout_seconds:
        status = get_status(username, slug)
        if status["status"] in ("complete", "error", "cancelAcknowledged"):
            return status
        time.sleep(poll_seconds)
        waited += poll_seconds
    raise TimeoutError("kernel " + username + "/" + slug + " did not finish in time")
