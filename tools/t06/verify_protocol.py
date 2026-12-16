"""Independently reconstruct expected output digests from audited originals, read-only."""
import argparse
import json
from .common import REPO, inside
from .audit_provenance import audit_all
from .prepare_legacy_dataset import expected_files, verify_output


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    p,root,data,report,overlap,samples,hashes=audit_all()
    _,expected,sums=expected_files(REPO,p,report,overlap,samples,hashes)
    out=inside(root,p['output_rel'])
    verify_output(out,expected,sums)
    print(json.dumps({'status':'PASS','output':str(out),'files_verified':len(expected),
                      'audit':report},indent=2,sort_keys=True))

if __name__=='__main__': main()
