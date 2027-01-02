#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o /tmp/vectorforge-db -pthread
SERVER_HOST=127.0.0.1 OLLAMA_HOST=127.0.0.1 /tmp/vectorforge-db > /tmp/vectorforge-test.log 2>&1 &
PID=$!
cleanup() {
  kill "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  rm -f /tmp/vectorforge-db /tmp/vectorforge-test.log /tmp/vectorforge-status.json /tmp/vectorforge-invalid.json /tmp/vectorforge-origin.json /tmp/vectorforge-oversize.txt
}
trap cleanup EXIT

wait_for_server() {
  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:8080/status >/tmp/vectorforge-status.json; then return 0; fi
    sleep 1
  done
  cat /tmp/vectorforge-test.log
  return 1
}
wait_for_server
grep -q '"demoDims":16' /tmp/vectorforge-status.json
grep -q '"readOnly":false' /tmp/vectorforge-status.json
curl -fsS http://127.0.0.1:8080/metrics | grep -q '^vectorforge_demo_vectors '
curl -fsS http://127.0.0.1:8080/metrics | grep -q '^vectorforge_read_only 0'

Q='0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1'
curl -fsS "http://127.0.0.1:8080/search?v=$Q&k=5&metric=euclidean&algo=bruteforce" | grep -q '"results":'
curl -fsS "http://127.0.0.1:8080/search?v=$Q&k=5&metric=cosine&algo=kdtree" | grep -q '"results":'

CODE="$(curl -sS -o /tmp/vectorforge-invalid.json -w '%{http_code}' -X POST http://127.0.0.1:8080/insert -H 'Content-Type: application/json' --data '{"metadata":"bad","category":"test","embedding":[1,2]}')"
test "$CODE" = "400"
! curl -fsS http://127.0.0.1:8080/items | grep -q '"metadata":"bad"'

# Reject oversized request bodies before JSON parsing or expensive processing.
head -c 1048577 /dev/zero | tr '\\0' 'x' >/tmp/vectorforge-oversize.txt
CODE="$(curl -sS -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8080/insert -H 'Content-Type: application/json' --data-binary @/tmp/vectorforge-oversize.txt)"
test "$CODE" = "413"

CODE="$(curl -sS -o /tmp/vectorforge-origin.json -w '%{http_code}' -H 'Origin: https://attacker.example' http://127.0.0.1:8080/status)"
test "$CODE" = "403"

# Insert a valid vector, restart, and confirm the persisted record is restored.
curl -fsS -X POST http://127.0.0.1:8080/insert -H 'Content-Type: application/json' --data '{"metadata":"persistence-smoke-test","category":"test","embedding":[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]}' >/dev/null
kill "$PID"
wait "$PID" 2>/dev/null || true
SERVER_HOST=127.0.0.1 OLLAMA_HOST=127.0.0.1 /tmp/vectorforge-db >> /tmp/vectorforge-test.log 2>&1 &
PID=$!
wait_for_server
curl -fsS http://127.0.0.1:8080/items | grep -q 'persistence-smoke-test'

# A valid backup must be used when the primary snapshot exists but is corrupt.
kill "$PID"
wait "$PID" 2>/dev/null || true
cp data/demo_vectors.bin data/demo_vectors.bin.bak
printf 'corrupt snapshot' > data/demo_vectors.bin
SERVER_HOST=127.0.0.1 OLLAMA_HOST=127.0.0.1 /tmp/vectorforge-db >> /tmp/vectorforge-test.log 2>&1 &
PID=$!
wait_for_server
curl -fsS http://127.0.0.1:8080/items | grep -q 'persistence-smoke-test'

# Quotes, backslashes, control characters and Unicode must round-trip as valid JSON.
python3 - <<'PY'
import json
import urllib.request

base = "http://127.0.0.1:8080"
metadata = 'quoted "text" \\ path\nline\tcontrol\x01 emoji 😀'
payload = {"metadata": metadata, "category": "test",
           "embedding": [0.2] * 16}
request = urllib.request.Request(
    base + "/insert", data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(request, timeout=10) as response:
    json.loads(response.read().decode())
with urllib.request.urlopen(base + "/items", timeout=10) as response:
    items = json.loads(response.read().decode())
assert any(item["metadata"] == metadata for item in items)
print("JSON string escaping round-trip passed.")
PY

# The public image must reject all state-changing requests server-side.
kill "$PID"
wait "$PID" 2>/dev/null || true
PUBLIC_DEMO=true SERVER_HOST=127.0.0.1 OLLAMA_HOST=127.0.0.1 /tmp/vectorforge-db >> /tmp/vectorforge-test.log 2>&1 &
PID=$!
wait_for_server
grep -q '"readOnly":true' /tmp/vectorforge-status.json
curl -fsS http://127.0.0.1:8080/metrics | grep -q '^vectorforge_read_only 1'

# Read-only retrieval endpoints must remain usable on the public demo.
# Ollama is absent in this smoke test, so they may return an availability error,
# but the server must not reject these query-only POST routes as writes.
CODE="$(curl -sS -o /tmp/vectorforge-public-search.json -w '%{http_code}' -X POST http://127.0.0.1:8080/doc/search -H 'Content-Type: application/json' --data '{"question":"read-only query","k":3}')"
test "$CODE" != "403"
CODE="$(curl -sS -o /tmp/vectorforge-public-inspect.json -w '%{http_code}' -X POST http://127.0.0.1:8080/doc/inspect -H 'Content-Type: application/json' --data '{"question":"read-only inspector query","k":3}')"
test "$CODE" != "403"

# All state-changing routes remain blocked.
CODE="$(curl -sS -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8080/insert -H 'Content-Type: application/json' --data '{"metadata":"must-not-write","category":"test","embedding":[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]}')"
test "$CODE" = "403"
CODE="$(curl -sS -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8080/doc/insert -H 'Content-Type: application/json' --data '{"title":"blocked","text":"must not be stored"}')"
test "$CODE" = "403"
CODE="$(curl -sS -o /dev/null -w '%{http_code}' -X DELETE http://127.0.0.1:8080/doc/delete/1)"
test "$CODE" = "403"
! curl -fsS http://127.0.0.1:8080/items | grep -q 'must-not-write'

echo "VectorForge-RAG build and API smoke tests passed."
