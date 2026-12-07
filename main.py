import os, json, csv, logging, time, shutil, argparse
from pathlib import Path

MODELS = ['openai/gpt-oss-20b', 'openai/gpt-oss-120b']
STRATEGIES = ['zero_shot', 'structured', 'few_shot', 'definition_guided']
PAIRS = ['pair1', 'pair2', 'pair3']
BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
COMPARE = RESULTS / 'comparison'
FIELDS = {'conflicting_claim', 'conflict_type', 'explanation'}
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', datefmt='%H:%M:%S')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding='utf-8')


def validate(data):
    if not isinstance(data, dict) or set(data) != FIELDS:
        raise ValueError('Incorrect JSON fields')
    if any(not isinstance(v, str) or not v.strip() for v in data.values()):
        raise ValueError('Empty or non-string field')
    return data


def folder(model, strategy):
    return RESULTS / model.split('/')[-1] / strategy


def prepare_prompt(pair, strategy):
    template = (BASE / 'prompts' / f'{strategy}.txt').read_text(encoding='utf-8-sig')
    data = read_json(BASE / 'inputs' / f'{pair}.json')
    for key in ('paper_a', 'paper_b'):
        marker = '{' + key + '}'
        if marker not in template:
            raise ValueError(f'Missing {marker} in {strategy}')
        paper = data[key]
        if not paper['abstract'].strip():
            raise ValueError(f'Empty abstract: {pair}/{key}')
        template = template.replace(marker, f"Title: {paper['title']}\nAbstract: {paper['abstract']}")
    return template


def migrate_previous():
    # Copy old results without deleting or overwriting them.
    old_times = {}
    summary = RESULTS / 'experiment_summary.json'
    if summary.exists():
        for entry in read_json(summary).get('experiments', []):
            old_times[(entry.get('model'), entry.get('pair'), entry.get('strategy'))] = entry.get('response_time_seconds')
    for model in MODELS:
        name = model.split('/')[-1]
        for strategy in STRATEGIES:
            dest = folder(model, strategy)
            dest.mkdir(parents=True, exist_ok=True)
            for pair in PAIRS:
                sources = [RESULTS / name]
                if name == 'gpt-oss-20b' and strategy in ('zero_shot', 'structured'):
                    sources.append(RESULTS)
                for source in sources:
                    for old_suffix, new_suffix in [('.json', '_result.json'), ('_raw.txt', '_raw.txt')]:
                        old = source / f'{pair}_{strategy}{old_suffix}'
                        new = dest / f'{pair}{new_suffix}'
                        if old.exists() and not new.exists():
                            shutil.copy2(old, new)
                            logging.info('Preserved %s', new.relative_to(BASE))
                meta = dest / f'{pair}_metadata.json'
                if (dest / f'{pair}_result.json').exists() and not meta.exists():
                    write_json(meta, {'model': model, 'pair': pair, 'strategy': strategy,
                        'response_time_seconds': old_times.get((model, pair, strategy)), 'source': 'previous_run'})


def run_experiments():
    from groq import Groq
    prepared = {(p,s): prepare_prompt(p,s) for p in PAIRS for s in STRATEGIES}
    key = os.getenv('GROQ_API_KEY')
    if not key:
        raise ValueError('GROQ_API_KEY not found')
    client = Groq(api_key=key, timeout=60.0, max_retries=1)
    completed = skipped = failed = number = 0
    total = len(MODELS)*len(STRATEGIES)*len(PAIRS)
    for model in MODELS:
        for strategy in STRATEGIES:
            dest = folder(model, strategy)
            for pair in PAIRS:
                number += 1
                path = dest / f'{pair}_result.json'
                logging.info('Experiment %s/%s | %s | %s | %s', number,total,model,strategy,pair)
                if path.exists():
                    try:
                        validate(read_json(path))
                        skipped += 1
                        logging.info('Existing valid result; skipping API call')
                        continue
                    except (ValueError, OSError):
                        logging.warning('Invalid old result; rerunning')
                try:
                    prompt = prepared[pair,strategy]
                    (dest / f'{pair}_prompt.txt').write_text(prompt, encoding='utf-8')
                    start = time.perf_counter()
                    response = client.chat.completions.create(model=model, temperature=0,
                        max_completion_tokens=2048, response_format={'type':'json_object'},
                        messages=[{'role':'user','content':prompt}])
                    elapsed = round(time.perf_counter()-start,2)
                    raw = response.choices[0].message.content or ''
                    (dest / f'{pair}_raw.txt').write_text(raw, encoding='utf-8')
                    write_json(dest / f'{pair}_metadata.json', {'model':model,'pair':pair,'strategy':strategy,
                        'response_time_seconds':elapsed,'returned_model':response.model,'temperature':0,'source':'new_run'})
                    write_json(path, validate(json.loads(raw)))
                    completed += 1
                    logging.info('Saved %s (%.2fs)',path.relative_to(BASE),elapsed)
                except Exception as error:
                    failed += 1
                    logging.error('%s: %s',type(error).__name__,error)
                time.sleep(3)
    write_json(COMPARE / 'experiment_summary.json', {'total_experiments':total,'newly_completed':completed,
        'previously_completed':skipped,'total_successful':completed+skipped,'failed':failed})
    logging.info('Total: %s | New: %s | Reused: %s | Failed: %s',total,completed,skipped,failed)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for key, group in groups.items():
        valid = [r for r in group if r['status']=='valid']
        claims = [r['claim_correct_manual'].lower().strip() for r in valid if r['claim_correct_manual'].lower().strip() in ('yes','no')]
        scores = [int(r['explanation_score_manual']) for r in valid if r['explanation_score_manual'].strip() in ('1','2','3','4','5')]
        correct = sum(r['type_correct']=='yes' for r in valid)
        times = [float(r['response_time_seconds']) for r in valid if r['response_time_seconds']!='']
        output.append(dict(zip(keys,key), planned=len(group), valid=len(valid), type_correct=correct,
            type_accuracy_pct=round(100*correct/len(valid),2) if valid else '',
            claim_reviewed=len(claims), claim_correct=claims.count('yes'),
            claim_accuracy_pct=round(100*claims.count('yes')/len(claims),2) if claims else '',
            explanations_reviewed=len(scores), average_quality=round(sum(scores)/len(scores),2) if scores else '',
            timed_runs=len(times), average_seconds=round(sum(times)/len(times),2) if times else ''))
    return output


def evaluate():
    # Gold labels are only used locally, never sent to Groq.
    master = COMPARE / 'all_results.csv'
    previous = {}
    if master.exists():
        with master.open(encoding='utf-8-sig',newline='') as f:
            previous = {(r['model'],r['strategy'],r['pair']):r for r in csv.DictReader(f)}
    gold = {p:read_json(BASE/'gold_labels'/f'{p}.json') for p in PAIRS}
    rows = []
    for model in MODELS:
        for strategy in STRATEGIES:
            for pair in PAIRS:
                dest = folder(model,strategy)
                path = dest/f'{pair}_result.json'
                old = previous.get((model,strategy,pair),{})
                row = dict(model=model,strategy=strategy,pair=pair,status='missing',gold_type=gold[pair]['conflict_type'],
                    predicted_type='',type_correct='',gold_claim=gold[pair]['conflicting_claim'],predicted_claim='',
                    gold_explanation=gold[pair]['explanation'],predicted_explanation='',claim_correct_manual='',
                    explanation_score_manual='',notes_manual='',response_time_seconds='')
                if path.exists():
                    try:
                        result = validate(read_json(path))
                        row.update(status='valid',predicted_type=result['conflict_type'],
                            type_correct='yes' if result['conflict_type']==row['gold_type'] else 'no',
                            predicted_claim=result['conflicting_claim'],predicted_explanation=result['explanation'])
                        # Keep manual scores only if prediction and reference are unchanged.
                        if all(old.get(k)==row[k] for k in ('gold_type','gold_claim','gold_explanation','predicted_type','predicted_claim','predicted_explanation')):
                            for k in ('claim_correct_manual','explanation_score_manual','notes_manual'):
                                row[k]=old.get(k,'')
                    except (ValueError,OSError):
                        row['status']='invalid'
                meta=dest/f'{pair}_metadata.json'
                if meta.exists():
                    t=read_json(meta).get('response_time_seconds')
                    row['response_time_seconds']=t if t is not None else ''
                rows.append(row)
    write_csv(master,rows)
    for model in MODELS:
        write_csv(RESULTS/model.split('/')[-1]/'evaluation.csv',[r for r in rows if r['model']==model])
    for name,keys in [('model_comparison.csv',['model']),('prompt_comparison.csv',['strategy']),('model_prompt_comparison.csv',['model','strategy'])]:
        write_csv(COMPARE/name,summarize(rows,keys))
    logging.info('Evaluation tables saved in %s',COMPARE)
    logging.info('Edit manual scores ONLY in all_results.csv, then run python main.py --evaluate-only')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate-only',action='store_true',help='Refresh evaluation without API calls')
    args=parser.parse_args()
    migrate_previous()
    for pair in PAIRS:
        read_json(BASE/'gold_labels'/f'{pair}.json')
    if not args.evaluate_only:
        run_experiments()
    evaluate()
