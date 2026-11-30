"""Sequential noise chunks per case; preserve failures and verify completed work."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_completed(folder):
    p=json.loads((folder/'protocol.json').read_text(encoding='utf-8'));done=json.loads((folder/'COMPLETE.json').read_text(encoding='utf-8'))
    if sha(folder/'protocol.json')!=done['protocol_sha256']:raise ValueError('changed completed protocol')
    for section in ['source_sha256','checkpoint_sha256']:
        for name,value in p[section].items():
            if sha(ROOT/name)!=value:raise ValueError('changed frozen dependency '+name)
    for name,value in done['output_sha256'].items():
        if sha(folder/name)!=value:raise ValueError('changed completed artifact '+name)
    c=p['configuration'];variants=len(c['baseline_modes'])+(len(c['actor_seeds'])+1)*len(c['proposal_modes'])
    expected=len(p['starts'])*len(p['scenarios'])*len(p['mismatch_specs'])*variants
    if done['episodes']!=expected or done['hours']!=24*expected:raise ValueError('incorrect completed size')
    return done['protocol_sha256']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);a=parser.parse_args()
    cfgpath=ROOT/'configs/credible_v21_expanded.yaml';cfg=yaml.safe_load(cfgpath.read_text(encoding='utf-8'))
    if a.case not in cfg['cases']:raise ValueError('undeclared case')
    root=ROOT/cfg['results_dir'];root.mkdir(parents=True,exist_ok=True);statepath=root/f'worker_{a.case}.json'
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),cfgpath,ROOT/'scripts/evaluate_credible_v21.py']}
    state=dict(case=a.case,pid=__import__('os').getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=sources,events=[])
    for noise in cfg['noise_seeds']:
        folder=root/f'{a.case}_noise{noise:02d}';event=dict(noise_seed=noise,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        state['events'].append(event);state['status']='running';statepath.write_text(json.dumps(state,indent=2),encoding='utf-8')
        if (folder/'COMPLETE.json').exists():event.update(status='verified existing complete chunk',protocol_sha256=verify_completed(folder))
        else:
            command=[sys.executable,'-u',str(ROOT/'scripts/evaluate_credible_v21.py'),'--case',a.case,'--noise',str(noise)]
            if (folder/'episodes.csv').exists():command.append('--resume')
            event['command']=command;code=subprocess.run(command,cwd=ROOT).returncode;event['exit_code']=code
            if code:
                event['status']='FAILED preserved chunk';state['status']='failed';statepath.write_text(json.dumps(state,indent=2),encoding='utf-8');raise SystemExit(code)
            event.update(status='verified newly completed chunk',protocol_sha256=verify_completed(folder))
        event['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();statepath.write_text(json.dumps(state,indent=2),encoding='utf-8')
    for name,value in sources.items():
        if sha(ROOT/name)!=value:raise ValueError('worker source changed while running')
    state['status']='COMPLETE both noise chunks; independent analysis still required';state['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();statepath.write_text(json.dumps(state,indent=2),encoding='utf-8')
    print(state['status'],a.case,flush=True)


if __name__=='__main__':main()
