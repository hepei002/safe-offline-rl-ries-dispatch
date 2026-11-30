"""Record the complete local suite against a stable Python-source snapshot."""
from pathlib import Path
import datetime
import hashlib
import io
import json
import platform
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    files=sorted(p for folder in ['src','scripts','tests'] for p in (ROOT/folder).rglob('*.py'))
    before={str(p.relative_to(ROOT)):sha(p) for p in files};stream=io.StringIO()
    start=datetime.datetime.now(datetime.timezone.utc)
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    result=unittest.TextTestRunner(stream=stream,verbosity=1).run(suite)
    after={str(p.relative_to(ROOT)):sha(p) for p in files}
    if before!=after:raise RuntimeError('source changed while the suite was running')
    out=ROOT/'analysis/credible_v2_expanded';out.mkdir(parents=True,exist_ok=True)
    tag='test_suite_'+start.strftime('%Y%m%dT%H%M%SZ');log=out/(tag+'.log');log.write_text(stream.getvalue(),encoding='utf-8')
    summary=dict(started_utc=start.isoformat(),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        python=platform.python_version(),tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),successful=result.wasSuccessful(),source_sha256=before,log_sha256=sha(log),
        notice='Complete local regression suite, not evidence of policy adequacy, scientific novelty or journal acceptance.')
    (out/(tag+'.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(stream.getvalue());print('TEST REPORT',out/(tag+'.json'),flush=True)
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
