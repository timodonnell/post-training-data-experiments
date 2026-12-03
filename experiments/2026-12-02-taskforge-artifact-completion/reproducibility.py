"""Recompute every accepted fixture without the step cache and compare with the saved task inputs."""
import asyncio
import hashlib
import json
from taskforge.stage30_author.loader import load_program_source
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskforge.llm.policy import LLMPolicy
from support import ROOT

async def main():
    results=[]
    for path in sorted((ROOT/'cases').glob('*.json')):
        saved=json.loads(path.read_text())
        workpiece=ROOT/'taskforge/workpieces'/saved['id']
        candidates=sorted(workpiece.glob('rounds/*/authored/*/program.py'),key=lambda p:(int(p.parents[2].name),int(p.parent.name)))
        program=load_program_source(candidates[-1].read_text())
        proposal={key:saved[key] for key in ['family','seed','split']}
        fixtures=await program.steps['fixtures'].fn(RLEnvBuildContext(saved['id'],None,LLMPolicy()),proposal)
        value=fixtures.model_dump()
        expected={key:saved[key] for key in value}
        assert value==expected,saved['id']
        results.append({'id':saved['id'],'fixtures_sha256':hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()})
    print(json.dumps(results,indent=2))

if __name__=='__main__':asyncio.run(main())
