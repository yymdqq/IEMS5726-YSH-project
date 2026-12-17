"""Build a static, browser-executed Streamlit deployment and a weights-free source ZIP."""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stlite-version", default="0.85.1")
    args = parser.parse_args()
    dist = ROOT / "dist"
    if dist.exists():
        shutil.rmtree(dist)
    dist.mkdir()
    shutil.copytree(ROOT / "application", dist / "application", ignore=shutil.ignore_patterns("__pycache__"))
    mounted = sorted(path for path in (dist / "application").rglob("*") if path.is_file())
    files = {str(path.relative_to(dist)).replace("\\", "/"): {"url": "./" + str(path.relative_to(dist)).replace("\\", "/")}
             for path in mounted}
    configuration = {
        "entrypoint": "application/streamlit_app.py", "files": files,
        "requirements": ["numpy", "pandas"],
        "streamlitConfig": {"theme.base": "light", "theme.primaryColor": "#0b8f87",
                            "theme.backgroundColor": "#ffffff", "theme.secondaryBackgroundColor": "#f3f6fa",
                            "theme.textColor": "#172b43", "client.toolbarMode": "viewer",
                            "browser.gatherUsageStats": False, "server.maxUploadSize": 5},
    }
    index = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SMS Shield</title><meta name="description" content="English SMS spam detection, false-positive control and traceable experiments.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='16' fill='%230b8f87'/%3E%3Cpath d='M32 10 51 18v14c0 10-12 18-19 22-7-4-19-12-19-22V18Z' fill='none' stroke='white' stroke-width='3'/%3E%3Cpath d='m23 31 7 7 12-14' fill='none' stroke='white' stroke-width='3'/%3E%3C/svg%3E">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@VERSION/build/stlite.css">
<style>html,body{margin:0;background:#fff;font-family:Inter,"Microsoft YaHei",sans-serif;color:#172b43}#boot{max-width:700px;margin:15vh auto;padding:32px}#boot .brand{color:#0b8f87;font-size:14px;letter-spacing:3px;font-weight:700}#boot h1{font-size:40px;letter-spacing:-1.5px}#boot p{color:#65758a;font-size:16px;line-height:1.8}.loader{margin-top:24px;height:4px;width:160px;background:#e4f0ed;border-radius:5px;overflow:hidden}.loader:after{content:"";display:block;width:60px;height:4px;background:#0b8f87;animation:slide 1.4s infinite}@keyframes slide{from{transform:translateX(-60px)}to{transform:translateX(160px)}}#error{display:none;background:#fff5ef;padding:20px;border-radius:12px;margin-top:24px}</style>
</head><body><div id="boot"><div class="brand">SMS SHIELD</div><h1>Preparing your analysis workspace.</h1><p>Loading the interactive components. You can enter an English SMS as soon as the workspace is ready.</p><div class="loader"></div><div id="error"></div></div><div id="root"></div>
<noscript>Enable JavaScript to use interactive SMS detection.</noscript>
<script type="module">
const root=document.getElementById('root');
const observer=new MutationObserver(()=>{if(root.querySelector('[data-testid="stAppViewContainer"]')){document.getElementById('boot')?.remove();observer.disconnect();}});
observer.observe(root,{childList:true,subtree:true});
try{
 const {mount}=await import('https://cdn.jsdelivr.net/npm/@stlite/browser@VERSION/build/stlite.js');
 window.smsApp=mount(CONFIGURATION,root);
}catch(error){const box=document.getElementById('error');box.style.display='block';box.textContent='The interactive components could not load. Refresh the page, or download the source and run Streamlit locally.';console.error(error);}
</script></body></html>'''
    index = index.replace("VERSION", args.stlite_version).replace("CONFIGURATION", json.dumps(configuration, ensure_ascii=False))
    (dist / "index.html").write_text(index, encoding="utf-8")
    download = dist / "downloads"
    download.mkdir()
    excluded = {"dist", ".git", ".openai", ".venv", "outputs", "__pycache__"}
    # Source submission excludes learned weights, fitted vocabulary and idf/coefficients.
    weight_files = {"baseline.json", "cnn.json", "cnn_weights.npz", "dashboard.json"}
    with zipfile.ZipFile(download / "SMS_Spam_Website_Source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if relative.parts[0] not in {"application", "source_code"} or not path.is_file() or any(part in excluded for part in relative.parts):
                continue
            if path.name in weight_files or path.suffix in {".pt", ".joblib", ".npz", ".pyc"}:
                continue
            archive.write(path, relative)
    print(f"Built {dist}, mounted {len(files)} files, source ZIP excludes trained models.")


if __name__ == "__main__":
    main()
