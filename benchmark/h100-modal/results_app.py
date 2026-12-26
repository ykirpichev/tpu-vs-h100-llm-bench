"""Read-only HTTPS access to the llm-bench-results volume, so suite results can be fetched without the Modal CLI.

BENCH_RESULTS_KEY=<random string> modal deploy results_app.py
curl -H "x-bench-key: <key>" <printed URL>                 # list files
curl -H "x-bench-key: <key>" "<printed URL>?path=<file>"   # one file
modal app stop llm-bench-results                           # remove it when done
"""

import os

import modal

vol = modal.Volume.from_name("llm-bench-results", create_if_missing=True)
app = modal.App("llm-bench-results")
image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
key = modal.Secret.from_dict({"BENCH_RESULTS_KEY": os.environ.get("BENCH_RESULTS_KEY", "")})


@app.function(image=image, volumes={"/results": vol.read_only()}, secrets=[key], max_containers=1)
@modal.asgi_app()
def files():
    import hmac
    from pathlib import Path

    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import FileResponse

    web = FastAPI(docs_url=None, openapi_url=None)
    root = Path("/results").resolve()
    expected = os.environ["BENCH_RESULTS_KEY"]

    @web.get("/")
    def get(path: str = "", x_bench_key: str = Header(default="")):
        if not expected or not hmac.compare_digest(x_bench_key.encode(), expected.encode()):
            raise HTTPException(403)
        vol.reload()
        if not path:
            return {str(f.relative_to(root)): f.stat().st_size for f in root.rglob("*") if f.is_file()}
        f = (root / path).resolve()
        if not f.is_relative_to(root) or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f)

    return web
