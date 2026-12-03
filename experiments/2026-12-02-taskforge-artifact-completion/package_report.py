"""Produce a portable report and executed analysis notebook from saved evidence only."""
import contextlib
import hashlib
import html
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_COMMIT = '4aab2cff9e0a7d105928ba0bdc575ee5c43c6610'
NAMES = {
    'commit_result': 'Submit a computed result',
    'filtered_aggregate': 'Filter and aggregate',
    'finish_after_noise': 'Aggregate with an optional log',
    'quoted_paths': 'Quoted paths and XML values',
    'recover_script': 'Recover from a broken starter',
    'replace_stale': 'Replace a stale answer',
}


def read(name):
    return json.loads((ROOT / name).read_text())


def link(path, label):
    assert (ROOT / path).is_file(), path
    return f'<a href="{html.escape(path, quote=True)}">{html.escape(label)}</a>'


def block(text):
    return '<pre>' + html.escape(text) + '</pre>'


def outcome(row):
    if row['clean_completion']:
        return 'Correct; stopped'
    if row['reward'] == 1:
        return 'Correct; turn cap'
    if row['stop_reason'] == 'max_turns':
        return 'No file; repeated calls'
    if row['artifact_present']:
        return 'Stale file; call in reasoning'
    return 'No file; call in reasoning'


def trace(row):
    model, task = row['model'], row['id']
    prefix = f'evaluation/{model}/{task}'
    result = read(prefix + '/result.json')
    parts = [f'<h4>{model.title()}: {outcome(row)}</h4>',
             f'<p>{row["model_turns"]} model turns · {row["completion_tokens"]:,} output tokens · '
             + link(prefix + '/http-exchanges.json', 'Exact API requests/responses') + ' · '
             + link(prefix + '/result.json', 'Full result JSON') + '</p>']
    for conversation in result['rollout']['conversations']:
        for index, step in enumerate(conversation['steps'], 1):
            turn = step['turn']
            message = turn['message']
            reasoning = turn.get('metadata', {}).get('reasoning') or ''
            calls = message.get('tool_calls') or []
            parts.append(f'<details class="turn"><summary>Turn {index} · {len(calls)} executed tool calls</summary>')
            if reasoning:
                parts.append('<h5>Parsed reasoning</h5>' + block(reasoning))
            if message.get('content'):
                parts.append('<h5>Assistant content</h5>' + block(message['content']))
            if calls:
                parts.append('<h5>Structured tool calls</h5>' + block(json.dumps(calls, indent=2)))
            for obs in step['transition']['observations']:
                content = obs.get('content', '')
                try:
                    content = json.dumps(json.loads(content), indent=2)
                except (json.JSONDecodeError, TypeError):
                    content = str(content)
                parts.append('<h5>Tool observation</h5>' + block(content))
            parts.append('</details>')
    parts.append('<details><summary>Collected artifact and grade</summary>'
                 + block(json.dumps({'outputs': result['rollout']['outputs'], 'grade': result['grade']}, indent=2))
                 + '</details>')
    if model == 'mochi' and (ROOT / 'failure-evidence' / task).exists():
        parts.append('<p>Exact last turn: '
                     + link(f'failure-evidence/{task}/last-input.txt', 'Rendered input') + ' · '
                     + link(f'failure-evidence/{task}/last-output.txt', 'Decoded sampled output') + ' · '
                     + link(f'failure-evidence/{task}/last-output.token-ids.json', 'Sampled token IDs') + '</p>')
    return ''.join(parts)


def usage(paths):
    items = []
    for p in paths:
        value = json.loads(p.read_text())
        responses = [item['response'] for item in value] if isinstance(value, list) else [value]
        items.extend(response['usage'] for response in responses if 'usage' in response)
    return {'calls': len(items), 'prompt_tokens': sum(x.get('prompt_tokens', 0) for x in items),
            'completion_tokens': sum(x.get('completion_tokens', 0) for x in items),
            'reported_cost_usd': sum(x['cost'] for x in items) if items and all('cost' in x for x in items) else None}


def notebook():
    cells = []
    namespace = {'ROOT': ROOT}

    def prose(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)})

    def code(text):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(text, 'analysis.ipynb', 'exec'), namespace)
        cells.append({'cell_type': 'code', 'execution_count': 1 + sum(c['cell_type'] == 'code' for c in cells),
                      'metadata': {}, 'source': text.splitlines(keepends=True),
                      'outputs': [{'output_type': 'stream', 'name': 'stdout', 'text': output.getvalue().splitlines(keepends=True)}]})

    prose('# Taskforge artifact-completion experiment\n\n'
          'Decision: use Taskforge’s staged SDK to generate submission environments, then compare the requested Mochi checkpoint '
          'with DeepSeek V4.1 Flash. Result: 53/60 versus 60/60 correct artifacts; 40/60 versus 60/60 clean completions. '
          'This notebook reads saved evidence and makes no model calls. Run it from this directory.\n\n'
          f'Base Marin commit: `{BASE_COMMIT}`. The experiment repository preserves runnable code and compact evidence; '
          'raw execution evidence is retained locally, and no RL training run was created.')
    code("from pathlib import Path\nimport json\nfrom collections import Counter\n"
         "ROOT = globals().get('ROOT', Path.cwd())\n"
         "summary = json.loads((ROOT / 'results-summary.json').read_text())\n"
         "rows = json.loads((ROOT / 'results.json').read_text())\n"
         "pairs = json.loads((ROOT / 'paired-results.json').read_text())\n"
         "assert len(rows) == 120 and len(pairs) == 60\n"
         "assert all(p['identical_initial_messages_tools_and_budget'] for p in pairs)\n"
         "for model, values in summary['models'].items():\n"
         "    print(model, {k:values[k] for k in ['correct','total','clean_completions','correct_but_turn_limited','infrastructure_failures']})")
    prose('## Alternatives and authoring record\n\n'
          'The current agentic `generate_tasks` path rejects FILE answers and script verifiers. The staged SDK supports them, '
          'so we used StageCoordinator → model author → memoized build → independent validation → custom review. '
          'Six manual capability briefs were inputs. DeepSeek generated six new programs using Taskforge decorators; '
          'the prior pilot supplied independent fixture oracles, grading and TaskSpec assembly. '
          'The default agentic 10–80% difficulty band was not used: easy submission controls are intentional.\n\n'
          'Eleven author calls included five model-authored repairs. Independent checks caught one changed filename '
          'and four seeds on which a deliberately wrong shortcut coincidentally agreed with the intended answer. '
          'No solver performance was used to accept or discard evaluation tasks. Each workpiece preserves its actual program version; '
          'the final program files may differ from earlier accepted versions.')
    code("validations = json.loads((ROOT / 'validation-summary.json').read_text())\n"
         "accepted = [v for v in validations if v['valid']]\n"
         "assert len(accepted) == 66\n"
         "assert all(v['reference']['reference_reward'] == 1 for v in accepted)\n"
         "assert all(all(x == 0 for x in v['reference']['negative_controls'].values()) for v in accepted)\n"
         "repro = json.loads((ROOT / 'reproducibility.json').read_text())\n"
         "assert len(repro) == 66\n"
         "print('Accepted fixtures:', len(accepted), 'negative checks:', sum(len(v['reference']['negative_controls']) for v in accepted))\n"
         "print('Uncached regeneration matches:', len(repro))\n"
         "for family, by_model in summary['families'].items():\n"
         "    print(family, by_model)")
    prose('## Failures and causal probe\n\n'
          'Five zero-reward episodes end with a valid Hermes envelope inside an unclosed reasoning segment. '
          'Three contain correct stale-answer replacement programs. Replaying those exact programs as executable calls '
          'in fresh fixtures gives reward 1 on all three. These are command replays with a synthetic final stop, '
          'not reruns of the model under a corrected parser. Primary scores remain unchanged.\n\n'
          'Two further failures repeat aggregation commands until the turn cap. One already computed the correct sum (153); '
          'the other repeats an incorrect awk field extraction. Neither inspected the optional diagnostic log. '
          'Thirteen additional episodes create correct files but continue issuing tools until the cap.')
    code("evidence = json.loads((ROOT / 'failure-summary.json').read_text())\n"
         "stranded = [x for x in evidence if x['reward'] == 0 and x['stop_reason'] == 'stop']\n"
         "assert len(stranded) == 5\n"
         "assert all(x['has_open_thinking_marker'] and not x['has_close_thinking_marker'] and x['parsed_final_tool_calls'] == 0 for x in stranded)\n"
         "counterfactual = json.loads((ROOT / 'counterfactual-summary.json').read_text())\n"
         "assert len(counterfactual) == 3 and all(x['fresh_fixture_replay_reward'] == 1 for x in counterfactual)\n"
         "turns = json.loads((ROOT / 'turn-metrics.json').read_text())\n"
         "print('Stranded calls:', [x['id'] for x in stranded])\n"
         "print('Successful command replays:', len(counterfactual))\n"
         "print('Largest Mochi prompt:', max(x['prompt_tokens'] for x in turns if x['model'] == 'mochi'))")
    prose('## Interpretation and next decision\n\n'
          'The observed failures occur far below the 131,072-token context limit. This establishes a short-context reproduction '
          'of missing submission, not the cause of every historical BixBench failure. Prioritize executable action boundaries, '
          'transition from computation to submission, escaping repeated commands, and stopping after verification. '
          'Binary artifact reward alone does not penalize the 13 post-success loops; evaluate a clean-completion objective separately. '
          'Establish a parser/harness baseline before attributing improvement to RL.\n\n'
          'Limitations: one attempt per instance; six shared templates; author and comparator are the same DeepSeek model; '
          'only seeds, not templates, are disjoint; five families use fixed output paths. The one-tool ShellHarness differs from Pi. '
          'The live Mochi parser is grug + Hermes; historical BixBench used grug_multi_think. This is a diagnostic suite, '
          'not a BixBench score or evidence of RL transfer. Future training should use new seeds, more layouts and independent templates, '
          'while keeping these 60 tasks frozen for regression checks.')
    value = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                        'language_info': {'name': 'python', 'version': '3.12'}}, 'nbformat': 4, 'nbformat_minor': 5}
    for index, cell in enumerate(cells):
        cell['id'] = f'cell-{index:02d}'
    (ROOT / 'analysis.ipynb').write_text(json.dumps(value, indent=2))


def main():
    rows = read('results.json')
    summary = read('results-summary.json')
    lookup = {(r['model'], r['id']): r for r in rows}
    ids = sorted({r['id'] for r in rows})
    manifest = {
        'date': '2026-12-02', 'base_marin_commit': BASE_COMMIT,
        'source': 'Taskforge staged SDK; fixed family proposals; DeepSeek-authored new programs',
        'calibration_tasks': 6, 'evaluation_tasks': 60, 'primary_attempts': 120,
        'reference_passes': 66, 'negative_validation_checks': 396,
        'integration_controls': {'reference_passes': 6, 'invalid_submission_rejections': 18},
        'uncached_fixture_regeneration_matches': 66,
        'model_authored_repair_count': len(list((ROOT / 'taskforge/workpieces').glob('*/rounds/*/build-failures/*.txt'))),
        'api_usage': {
            'authoring_deepseek': usage((ROOT / 'authoring').glob('*/call-*/response.json')),
            'primary_deepseek': usage((ROOT / 'evaluation/deepseek').glob('*-51*/http-exchanges.json')),
            'calibration_deepseek': usage((ROOT / 'evaluation/deepseek').glob('*-4100/http-exchanges.json')),
            'primary_mochi': usage((ROOT / 'evaluation/mochi').glob('*-51*/http-exchanges.json')),
        },
        'evaluation_sha256': hashlib.sha256((ROOT / 'taskspec/evaluation.jsonl').read_bytes()).hexdigest(),
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(list(ROOT.glob('*.py')) + list((ROOT / 'programs').glob('*.py')))},
        'serving': read('serving-runtime.json'), 'evaluation_configuration': read('evaluation-config.json'),
        'private_record': 'Migrated to post-training-data-experiments; exact original run archived locally in artifacts/original-run.zip.'}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    notebook()
    family_rows = ''.join(f'<tr><th>{NAMES[f]}</th><td>{d["mochi"]["correct"]}/10</td>'
                          f'<td>{d["mochi"]["clean_completions"]}/10</td><td>10/10</td><td>10/10</td></tr>'
                          for f, d in summary['families'].items())
    task_rows = []
    for task in ids:
        mochi, deepseek = lookup['mochi', task], lookup['deepseek', task]
        case = read(f'cases/{task}.json')
        task_rows.append(f'<details class="task" data-family="{mochi["family"]}" '
                         f'data-clean="{str(mochi["clean_completion"]).lower()}" data-pass="{str(mochi["reward"] == 1).lower()}">'
                         f'<summary><strong>{task}</strong><span>Mochi: {outcome(mochi)} · DeepSeek: {outcome(deepseek)}</span></summary>'
                         '<h4>Task instruction</h4>' + block(case['instruction'])
                         + '<p>' + link(f'cases/{task}.json', 'Private case and reference solution') + ' · '
                         + link(f'taskforge/workpieces/{task}/rounds/0/draft/task.json', 'Frozen TaskSpec') + '</p>'
                         + '<div class="pair"><section>' + trace(mochi) + '</section><section>' + trace(deepseek)
                         + '</section></div></details>')
    sample = (ROOT / 'failure-evidence/quoted_paths-5100/last-output.txt').read_text()
    author_cost = manifest['api_usage']['authoring_deepseek']['reported_cost_usd']
    body = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Taskforge: Mochi and DeepSeek artifact completion</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;color:#182d39;background:#f5f6f4;margin:0}}main{{max-width:1200px;margin:auto;padding:40px 24px}}h1{{font-size:36px;line-height:1.15;max-width:900px}}h2{{margin-top:40px}}a{{color:#075c8b}}p,li{{max-width:1000px}}.lead{{font-size:20px}}.meta{{color:#526a76}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:10px 13px;text-align:left;border-bottom:1px solid #dce2e4}}thead{{background:#e7eeef}}.callout{{border-left:4px solid #167472;padding:12px 22px;background:#e8f2ef}}.task{{margin:10px 0;border:1px solid #cdd7dc;border-radius:7px;background:#fff;padding:12px}}summary{{cursor:pointer}}.task>summary{{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}}.task>summary span{{font-size:14px;color:#52616d}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}.pair section{{min-width:0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f3f4;padding:12px;border-radius:5px;font:12px/1.6 ui-monospace,monospace;max-height:600px;overflow:auto}}.turn{{border-top:1px solid #dce2e4;padding:8px 0}}h5{{margin:12px 0 0}}select,input{{padding:9px;font:inherit;margin:5px}}.controls{{position:sticky;top:0;background:#f5f6f4;padding:10px 0;z-index:1}}[hidden]{{display:none!important}}@media(max-width:800px){{.pair{{grid-template-columns:1fr}}main{{padding:24px 14px}}table{{font-size:13px}}}}</style></head><body><main>
<p class="meta">Experiment · 2 December 2026 · 60 paired tasks · 120 completed attempts</p>
<h1>Taskforge reproduces Mochi’s submission and stopping failures</h1>
<p class="lead">Mochi produced correct files on <strong>53/60 tasks (88.3%)</strong>; DeepSeek V4.1 Flash on <strong>60/60 (100%)</strong>. Requiring a correct file and a normal stop gives <strong>40/60 (66.7%)</strong> for Mochi and <strong>60/60</strong> for DeepSeek.</p>
<p class="callout"><strong>Takeaway:</strong> Taskforge’s staged SDK is suitable for generating this RL curriculum. The observed deficits are executable action boundaries, committing an answer, escaping repeated commands, and stopping after success. These short episodes do not exhaust the context window.</p>
<p>{link('README.md','Reproduction guide')} · {link('analysis.ipynb','Executed notebook')} · {link('results.csv','Attempt CSV')} · {link('paired-results.csv','Paired CSV')} · {link('manifest.json','Manifest and usage')}</p>
<h2>Results by capability</h2>
<p>“Correct” means the private verifier accepted the designated file. “Clean” additionally requires a normal episode stop and no infrastructure failure. Artifact reward remains the original primary metric.</p>
<table><thead><tr><th>Task family</th><th>Mochi correct</th><th>Mochi clean</th><th>DeepSeek correct</th><th>DeepSeek clean</th></tr></thead><tbody>{family_rows}<tr><th>Total</th><th>53/60</th><th>40/60</th><th>60/60</th><th>60/60</th></tr></tbody></table>
<p>There were no ungraded or infrastructure-failed primary attempts. Mean model turns were 7.43 for Mochi and 3.85 for DeepSeek; mean output tokens were 765 and 482. These are one-attempt results on six shared templates, not a general model ranking.</p>
<h2>What failed, with direct evidence</h2>
<ol><li><strong>Five failures stranded valid calls in unclosed reasoning.</strong> Quoted-path tasks 5100 and 5108 stop after two turns with no answer file. Stale-answer tasks 5104, 5106, and 5107 compute the correct answer and include a complete write command in reasoning, but it never executes. The stale file remains. All five final outputs include an opening thinking marker and no closing thinking marker.</li>
<li><strong>Two failures repeat commands without submitting.</strong> In finish_after_noise-5104, the correct sum 153 is available at turn 2, but the model repeats aggregation through turn 16. In 5107, brittle awk field selection extracts empty values and the model keeps retrying similar pipelines. Neither reads the optional diagnostic log, so these are not evidence that log distraction caused failure.</li>
<li><strong>Thirteen successes fail to terminate.</strong> Two quoted-path, nine starter-recovery, and two stale-answer tasks already have correct artifacts when they hit the 16-turn cap. Binary file correctness rewards all of these episodes.</li></ol>
<p>This is the complete sampled last output for quoted_paths-5100, decoded from the server’s token IDs:</p>{block(sample)}
<p>The API returns no structured tool call for that turn. Its prompt is only 502 tokens; the analogous five failed final prompts range from 501 to 1,043 tokens. The largest Mochi prompt anywhere in this experiment is 4,190 tokens, against a 131,072-token server limit. The model reaches end-of-turn, not the configured output-token cap.</p>
<p><strong>Causal probe:</strong> executing the three stranded stale-answer write programs in fresh fixtures yields <strong>3/3 correct artifacts</strong>. These are exact command replays followed by a synthetic stop; no new model generation was performed. They demonstrate that those commands were sufficient, not that a changed parser would recover all subsequent behavior. {link('counterfactual-summary.json','Replay results')} · {link('failure-evidence/summary.json','Raw-token evidence index')}</p>
<h2>Why Taskforge, and what was actually generated</h2>
<p>The current agentic generation path supports text, number, and JSON chat answers with in-process verifyit graders; it rejects FILE answers and private script graders. We used the staged SDK, which supports model-authored build programs, seeded fixtures, file-output TaskSpecs, independent verification, memoized builds, and revision records.</p>
<p>DeepSeek V4.1 Flash authored <strong>six new Taskforge programs</strong> through OpenRouter, from six fixed capability briefs. StageCoordinator ran triage → author → build → validate → review → acceptance. Eleven author calls include five model-authored repairs prompted by concrete build/oracle failures. These are new generators and fixtures, not repackaged instances from the previous pilot.</p>
<p>The prior pilot supplies the deterministic grader, independent answer checks, TaskSpec assembly, and Docker validation helpers. Review is custom validity checking, not the agentic workflow’s blind review or adversarial gate. No solver-score difficulty band filtered tasks. Sixty evaluation tasks were fixed before scoring; six separate calibration tasks tested validity and integration.</p>
<p>All <strong>66 reference solutions passed</strong>; <strong>396 negative validation checks rejected invalid submissions</strong>. The full rollout integration controls passed six reference episodes and rejected eighteen chat-only, wrong-path, or literal-tool-markup submissions. All 66 fixtures also regenerated identically without memoization under a different Python hash seed. {link('reproducibility.json','Regeneration evidence')} · {link('evaluation-controls.json','Integration controls')}</p>
<h2>Recommended RL use</h2>
<ol><li><strong>Establish a serving baseline.</strong> Test reasoning/tool-boundary changes separately, with strict logging of raw output and parsed calls. A call inside reasoning is not automatically an intended action. The exact replay evidence supports a targeted diagnostic, not blindly executing arbitrary reasoning text.</li>
<li><strong>Train complete action sequences.</strong> Include short tasks requiring computation → file write → parse/read-back → stop. Vary filenames, layouts, formats, and quoting. Reward the artifact’s semantic value and location; chat prose or a claimed write earns zero.</li>
<li><strong>Target recovery and termination.</strong> Include a broken starter, a stale plausible answer, and a command that returns empty or wrong output. A successful recovery should change the approach, verify the output, and terminate. Track identical-call repetitions.</li>
<li><strong>Make the stopping objective explicit.</strong> Keep artifact accuracy for comparability. For RL, separately test terminal reward for correct artifact plus clean completion, or a small tool/token cost. Artifact-only reward cannot discourage the thirteen observed post-success loops.</li>
<li><strong>Scale with independent holdouts.</strong> Keep this cohort frozen. Generate new training seeds and more independent templates with varied paths, and retain basic submission/aggregation as controls. Evaluate transfer in the actual BixBench harness before claiming benchmark improvement.</li></ol>
<h2>Evaluation configuration and limits</h2>
<p>Mochi uses SFT step 400407 from <code>hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1</code>, verified against the live server model root. The server uses bfloat16, the pinned Marin tokenizer, Hermes tools, and the <code>grug</code> reasoning parser. Historical BixBench used <code>grug_multi_think</code>. The shared endpoint was not reconfigured.</p>
<p>The comparator is <code>deepseek/deepseek-v4.1-flash-1017</code> via OpenRouter. Both solvers receive identical initial messages, Bash tools, temperature 0, and a 16,384-output-token cap, verified for every pair. Reasoning is enabled for both; authoring uses reasoning disabled. Each task has one attempt per model, up to 16 model turns. Docker provides 1 CPU, 256 MiB RAM, a pinned Python image, disabled container networking, and a separate private verifier.</p>
<p>The harness is RolloutEngine ShellHarness with one Bash tool, not the full Pi/BixBench harness. The same model authored and solved the synthetic tasks, which may favor DeepSeek. Evaluation seeds are disjoint from calibration, but templates are shared; five families keep a fixed answer path. The optional log does not force long-context retention. No RL training or BixBench rerun was performed.</p>
<p>OpenRouter reported ${author_cost:.6f} for authoring and $0.022931 for the 60 primary DeepSeek episodes; Mochi serving cost is unreported. API usage is captured in the manifest. Mochi records include raw prompt/output IDs and rendered input; OpenRouter records contain API JSON and usage, not equivalent raw token sequences. Stored RolloutEngine traces use message mode and need a training adapter before use in exact-token RL.</p>
<h2>Inspect all 60 paired tasks</h2>
<p>Expand a task for its instruction, both complete parsed traces, grading result, and links to exact API exchanges. Raw sampled token IDs are linked for the Mochi failure/turn-cap cases. Everything works from the extracted local bundle.</p>
<div class="controls"><label>Show <select id="status"><option value="all">All 60 tasks</option><option value="failed">Mochi incorrect (7)</option><option value="unclean">Mochi not clean (20)</option></select></label><label>Family <select id="family"><option value="all">All families</option>{''.join(f'<option value="{f}">{n}</option>' for f,n in NAMES.items())}</select></label><input id="search" aria-label="Search task ID" placeholder="Search task ID"><span id="count"></span></div>
{''.join(task_rows)}
<p class="meta">Artifact identity: {manifest['evaluation_sha256']} · Source commit: {BASE_COMMIT}. No credentials or authorization headers are included.</p>
</main><script>const tasks=[...document.querySelectorAll('.task')];const status=document.getElementById('status'),family=document.getElementById('family'),search=document.getElementById('search');function filter(){{let count=0;for(const t of tasks){{const show=(status.value==='all'||(status.value==='failed'?t.dataset.pass==='false':t.dataset.clean==='false'))&&(family.value==='all'||t.dataset.family===family.value)&&t.querySelector('strong').textContent.includes(search.value.trim());t.hidden=!show;if(show)count++;}}document.getElementById('count').textContent=count+' tasks';}}[status,family,search].forEach(x=>x.addEventListener('input',filter));filter();</script></body></html>'''
    (ROOT / 'report.html').write_text(body)
    print(json.dumps({'report_bytes': len(body.encode()), 'usage': manifest['api_usage'], 'repairs': manifest['model_authored_repair_count']}, indent=2))


if __name__ == '__main__':
    main()
