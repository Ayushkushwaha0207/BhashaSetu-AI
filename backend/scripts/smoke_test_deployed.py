"""Live deployment smoke test suite (compatible with HTTPS URLs and ASGI transport)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

import httpx

OFFLINE_BUDGET_BYTES = 2 * 1024 * 1024  # 2,097,152 bytes


def run_smoke_suite(
    client: httpx.Client,
    frontend_origin: str = "http://localhost:3000",
    run_live_tutor: bool = False,
) -> dict[str, Any]:
    """Run all deployment verification checks against a live or ASGI FastAPI server."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. Health & Security Headers
    try:
        r = client.get("/health", timeout=15.0)
        data = r.json()
        sec_ok = (
            r.headers.get("x-content-type-options") == "nosniff"
            and r.headers.get("referrer-policy") == "no-referrer"
            and r.headers.get("x-frame-options") == "DENY"
        )
        req_id_ok = bool(r.headers.get("x-request-id"))
        ok = (
            r.status_code == 200
            and data.get("status") == "ok"
            and sec_ok
            and req_id_ok
        )
        checks["health"] = {
            "passed": ok,
            "status": "PASS" if ok else "FAIL",
            "detail": f"http={r.status_code}, status={data.get('status')}, sec_headers={sec_ok}",
        }
    except Exception as exc:
        checks["health"] = {
            "passed": False,
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
        }

    # 2. CORS Preflight
    try:
        r = client.options(
            "/api/chapters/presets",
            headers={
                "Origin": frontend_origin,
                "Access-Control-Request-Method": "GET",
            },
            timeout=15.0,
        )
        allow_origin = r.headers.get("access-control-allow-origin")
        ok = r.status_code == 200 and allow_origin == frontend_origin
        checks["cors_preflight"] = {
            "passed": ok,
            "status": "PASS" if ok else "FAIL",
            "detail": f"http={r.status_code}, allow_origin={allow_origin}",
        }
    except Exception as exc:
        checks["cors_preflight"] = {
            "passed": False,
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
        }

    # 3. Presets List & <2 MB Budget
    presets: list[dict[str, Any]] = []
    try:
        r = client.get("/api/chapters/presets", timeout=20.0)
        payload = r.json()
        is_list = isinstance(payload, list)
        if is_list:
            presets = payload
        budget_ok = is_list and all(
            int(item.get("totalBundleBytes", OFFLINE_BUDGET_BYTES))
            < OFFLINE_BUDGET_BYTES
            for item in presets
        )
        ok = r.status_code == 200 and is_list and budget_ok
        checks["presets_list"] = {
            "passed": ok,
            "status": "PASS" if ok else "FAIL",
            "detail": f"http={r.status_code}, count={len(presets)}, under_2mb={budget_ok}",
        }
    except Exception as exc:
        checks["presets_list"] = {
            "passed": False,
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
        }

    # 4. Opus Audio Streaming
    if presets:
        try:
            audio_meta = presets[0]["audioMeta"]
            audio_url = audio_meta["audioUrl"]
            expected_size = int(audio_meta["sizeBytes"])
            r = client.get(audio_url, timeout=30.0)
            ct = r.headers.get("content-type", "")
            ok = (
                r.status_code == 200
                and "audio/ogg" in ct
                and r.content.startswith(b"OggS")
                and len(r.content) == expected_size
            )
            checks["audio_stream"] = {
                "passed": ok,
                "status": "PASS" if ok else "FAIL",
                "detail": (
                    f"http={r.status_code}, bytes={len(r.content)}/{expected_size}, "
                    f"ogg_header={r.content.startswith(b'OggS')}"
                ),
            }
        except Exception as exc:
            checks["audio_stream"] = {
                "passed": False,
                "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}",
            }
    else:
        checks["audio_stream"] = {
            "passed": True,
            "status": "SKIP",
            "detail": "No presets present to stream audio from.",
        }

    # 5. Zero-PII Error Envelopes (404 + 422)
    try:
        r_404 = client.get("/api/chapters/nonexistent-smoke-id/audio.opus", timeout=15.0)
        d_404 = r_404.json()
        ok_404 = (
            r_404.status_code == 404
            and bool(d_404.get("errorCode"))
            and bool(d_404.get("message"))
            and bool(d_404.get("requestId"))
        )

        r_422 = client.post(
            "/api/tutor/chat",
            json={"invalid": "payload"},
            timeout=15.0,
        )
        d_422 = r_422.json()
        ok_422 = (
            r_422.status_code == 422
            and d_422.get("errorCode") == "VALIDATION_ERROR"
            and bool(d_422.get("requestId"))
        )

        ok = ok_404 and ok_422
        checks["error_envelopes"] = {
            "passed": ok,
            "status": "PASS" if ok else "FAIL",
            "detail": (
                f"404={r_404.status_code}({d_404.get('errorCode')}), "
                f"422={r_422.status_code}({d_422.get('errorCode')})"
            ),
        }
    except Exception as exc:
        checks["error_envelopes"] = {
            "passed": False,
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
        }

    # 6. Optional Live Out-of-Syllabus Tutor Guardrail Check
    if run_live_tutor and presets:
        try:
            r = client.post(
                "/api/tutor/chat",
                json={
                    "chapterId": presets[0]["chapterId"],
                    "mode": "socratic",
                    "message": "Shakespeare Macbeth sonnet analysis",
                },
                timeout=30.0,
            )
            data = r.json()
            ok = (
                r.status_code == 200
                and data.get("lowConfidence") is True
                and bool(data.get("teacherNotice"))
            )
            checks["tutor_live_check"] = {
                "passed": ok,
                "status": "PASS" if ok else "FAIL",
                "detail": f"http={r.status_code}, lowConfidence={data.get('lowConfidence')}",
            }
        except Exception as exc:
            checks["tutor_live_check"] = {
                "passed": False,
                "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}",
            }
    else:
        reason = (
            "Flag --run-live-tutor not set"
            if not run_live_tutor
            else "No presets available"
        )
        checks["tutor_live_check"] = {
            "passed": True,
            "status": "SKIP",
            "detail": reason,
        }

    all_passed = all(item["passed"] for item in checks.values())
    return {"allPassed": all_passed, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify deployed BhashaSetu AI HTTPS backend endpoints, CORS, Opus audio & guardrails."
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="Deployed backend base URL (e.g. https://bhashasetu-ai-api.onrender.com).",
    )
    parser.add_argument(
        "--origin",
        default="http://localhost:3000",
        help="Frontend Origin header to verify CORS preflight (default: http://localhost:3000).",
    )
    parser.add_argument(
        "--run-live-tutor",
        action="store_true",
        help="Execute live /api/tutor/chat out-of-syllabus guardrail check.",
    )
    args = parser.parse_args(argv)

    base_url = args.base_url.rstrip("/")
    with httpx.Client(base_url=base_url) as client:
        report = run_smoke_suite(
            client=client,
            frontend_origin=args.origin,
            run_live_tutor=args.run_live_tutor,
        )

    print(f"=== BhashaSetu AI Deployment Smoke Test ({base_url}) ===")
    print(f"{'Check':<20} | {'Status':<6} | Detail")
    print("-" * 78)
    for name, info in report["checks"].items():
        print(f"{name:<20} | {info['status']:<6} | {info['detail']}")

    return 0 if report["allPassed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
