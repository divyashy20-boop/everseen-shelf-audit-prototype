"""Record nonce-bound browser test evidence from the local-only server log."""
import hashlib,json,re
from pathlib import Path
root=Path('runs/visibility-dense-review'); nonce=(root/'ui-smoke-nonce.txt').read_text().strip()
if not re.fullmatch('[a-f0-9]{32}',nonce): raise ValueError('Invalid test nonce')
log=(root/'server.stderr.log').read_text(); matches=re.findall(r'/__dense_ui_smoke__\?nonce='+nonce+r'&state=(passed|failed)&checks=(\d+)',log)
passed=bool(matches) and all(state=='passed' and count=='13' for state,count in matches)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
report={'passed':passed,'checks':13 if passed else 0,'nonce':nonce,'browser_callback_matches':len(matches),
    'review_html_sha256':sha(root/'review.html'),'smoke_html_sha256':sha(root/'review_smoke.html'),
    'smoke_screenshot_sha256':sha(root/'ui-smoke.png'),'capture_source_sha256':sha(__file__),
    'scope':'Isolated synthetic browser navigation/bounds/export checks, not actual human labels. HTTP callback endpoint is log-only; its 404 status is expected.'}
(root/'ui-smoke-verification.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
raise SystemExit(0 if passed else 1)
