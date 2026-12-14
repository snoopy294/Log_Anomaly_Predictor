"""D2: the documented WSGI launch must load the detector; readiness must say so."""
import json
import os
import subprocess
import sys
from pathlib import Path

from tests.test_runtime_artifacts import _tiny_bundle

ROOT = Path(__file__).resolve().parents[1]

PROBE = """
import json, sys
module = __import__(sys.argv[1])
client = module.app.test_client()
ready = client.get('/api/ready')
statuses = []
for i in range(5):
    r = client.post('/api/events/ingest', json={
        'entity_id': 'h', 'event_type': 'TCP_WELL_KNOWN', 'dst_id': 'p', 'bytes': 7,
        'timestamp': f'2017-07-05T09:00:{i:02d}Z'})
    statuses.append([r.status_code, (r.get_json() or {}).get('status')])
print(json.dumps({'ready': ready.status_code, 'health': client.get('/api/health').status_code,
                  'ingest': statuses}))
"""


def _run(module, bundle):
    env = {**os.environ, "DETECTOR_BUNDLE_PATH": str(bundle), "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", PROBE, module], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_wsgi_module_loads_bundle_and_scores_in_a_fresh_process(tmp_path):
    result = _run("wsgi", _tiny_bundle(tmp_path))
    assert result["ready"] == 200 and result["health"] == 200
    assert [s for s, _ in result["ingest"]] == [200] * 5
    assert result["ingest"][-1][1] == "scored"     # seq_len 4: the fifth event is scored


def test_bare_backend_import_is_live_but_not_ready(tmp_path):
    result = _run("backend", _tiny_bundle(tmp_path))
    assert result["health"] == 200
    assert result["ready"] == 503
    assert {s for s, _ in result["ingest"]} == {503}
