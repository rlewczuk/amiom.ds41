#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Zero-HIP / zero-libamiom / zero-Python linkage and runtime audit (host_server_runtime_audit, LABEL host).

set -euo pipefail

if [[ $# -lt 5 ]]; then
    echo "usage: $0 <amiom-server> <test_server> <amiom> <amiom_server_link_libs> <source_dir>" >&2
    exit 2
fi

SERVER_BIN="$1"
TEST_SERVER_BIN="$2"
ENGINE_BIN="$3"
SERVER_LINK_LIBS="$4"
SOURCE_DIR="$5"

# 1. CMake LINK_LIBRARIES audit on amiom_server.
if printf '%s\n' "$SERVER_LINK_LIBS" | grep -E '(^|;)(lib)?amiom($|;)|amiom_engine|hip|rocm|python' >/dev/null 2>&1; then
    echo "FAIL: amiom_server LINK_LIBRARIES contains forbidden target: $SERVER_LINK_LIBS" >&2
    exit 1
fi

# 2. ldd shared-library audit on build/amiom-server and build/test/server/test_server.
FORBIDDEN_SO='libamdhip64|libhipblaslt|librocblas|libhsa-runtime64|libamiom|libtt_metal|libttnn|libpython'
for bin in "$SERVER_BIN" "$TEST_SERVER_BIN"; do
    if [[ ! -x "$bin" ]]; then
        echo "FAIL: missing executable $bin" >&2
        exit 1
    fi
    LDD_OUT=$(ldd "$bin")
    if printf '%s\n' "$LDD_OUT" | grep -Ei "$FORBIDDEN_SO" >/dev/null 2>&1; then
        echo "FAIL: $bin links forbidden shared library:" >&2
        printf '%s\n' "$LDD_OUT" | grep -Ei "$FORBIDDEN_SO" >&2
        exit 1
    fi
done

# 3. Validate reference production configs via --print-config.
shopt -s nullglob
CFG_COUNT=0
for cfg in "$SOURCE_DIR"/configs/amiom-server.*.json; do
    CFG_COUNT=$((CFG_COUNT + 1))
    if ! "$SERVER_BIN" --config "$cfg" --print-config >/dev/null; then
        echo "FAIL: --print-config rejected $cfg" >&2
        exit 1
    fi
done
shopt -u nullglob
if [[ "$CFG_COUNT" -eq 0 ]]; then
    echo "FAIL: no reference configs matched $SOURCE_DIR/configs/amiom-server.*.json" >&2
    exit 1
fi

# 4. PATH-stripped zero-Python runtime serving check against build/amiom --fake-backend.
WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/amiom-runtime-audit.XXXXXX")
EMPTY_PATH="$WORK_DIR/empty-bin"
mkdir -p "$EMPTY_PATH"
LOG_FILE="$WORK_DIR/server.log"
SERVER_PID=""

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

env PATH="$EMPTY_PATH" "$SERVER_BIN" \
    --set "listen.http=127.0.0.1:0" \
    --set "engine.command=[\"$ENGINE_BIN\",\"--fake-backend\"]" \
    --set "engine.stop_timeout_s=5" \
    >"$LOG_FILE" 2>&1 &
SERVER_PID=$!

# Wait for listening port.
PORT=""
for _ in $(seq 1 100); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "FAIL: amiom-server exited early:" >&2
        cat "$LOG_FILE" >&2
        exit 1
    fi
    PORT=$(sed -n 's/.*"type":"listening".*"address":"127\.0\.0\.1:\([0-9]*\)".*/\1/p' "$LOG_FILE" | head -n 1 || true)
    if [[ -n "$PORT" ]]; then
        break
    fi
    sleep 0.1
done
if [[ -z "$PORT" ]]; then
    echo "FAIL: amiom-server never logged listening port:" >&2
    cat "$LOG_FILE" >&2
    exit 1
fi

# Wait for /health == 200.
HEALTH_OK=0
for _ in $(seq 1 150); do
    CODE=$(curl -sS -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || echo "000")
    if [[ "$CODE" == "200" ]]; then
        HEALTH_OK=1
        break
    fi
    sleep 0.1
done
if [[ "$HEALTH_OK" -ne 1 ]]; then
    echo "FAIL: /health never reached 200:" >&2
    cat "$LOG_FILE" >&2
    exit 1
fi

# GET /v1/models -> 200 OK.
MODELS_BODY="$WORK_DIR/models.json"
MODELS_CODE=$(curl -sS -o "$MODELS_BODY" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models")
if [[ "$MODELS_CODE" != "200" ]]; then
    echo "FAIL: GET /v1/models returned $MODELS_CODE" >&2
    cat "$MODELS_BODY" >&2
    exit 1
fi

# POST /v1/chat/completions -> 200 OK.
CHAT_BODY="$WORK_DIR/chat.json"
CHAT_CODE=$(curl -sS -o "$CHAT_BODY" -w '%{http_code}' \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hello"}],"max_tokens":8}')
if [[ "$CHAT_CODE" != "200" ]]; then
    echo "FAIL: POST /v1/chat/completions returned $CHAT_CODE" >&2
    cat "$CHAT_BODY" >&2
    exit 1
fi

# Clean SIGTERM shutdown -> exit 0.
kill -TERM "$SERVER_PID"
set +e
wait "$SERVER_PID"
STATUS=$?
set -e
SERVER_PID=""
if [[ "$STATUS" -ne 0 ]]; then
    echo "FAIL: amiom-server exited $STATUS on SIGTERM (expected 0):" >&2
    cat "$LOG_FILE" >&2
    exit 1
fi

echo "PASS: host_server_runtime_audit (zero HIP/libamiom/Python linkage, PATH-stripped serving, SIGTERM exit 0)"
