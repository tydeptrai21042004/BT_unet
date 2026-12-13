"""Acquire and lock original upstream model source for the normal registry."""
import argparse, json
from src.models.official.source417 import install
if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['afdseg','transunet'],required=True);p.add_argument('--root',default='third_party/auto417');p.add_argument('--commit',default='');a=p.parse_args()
    path,commit=install(a.model,a.root,a.commit);print(json.dumps({'source_dir':str(path),'source_commit':commit}))
