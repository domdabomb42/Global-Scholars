import argparse
import json

import pandas as pd

from shared.core import LABELS, MODELS, ROOT
from shared.predict import predict


def run(args):
    binary = MODELS[args.model][1] == 2
    base = ROOT / args.model / ('robustness' if args.robustness else 'standard')
    threshold_file = base / 'threshold.json'
    threshold = json.loads(threshold_file.read_text(encoding='utf-8'))['threshold'] if threshold_file.exists() else .5
    if args.text is not None:
        frame = pd.DataFrame({'text': [args.text], 'label4': [0]})
    elif args.input:
        frame = pd.read_excel(args.input) if args.input.lower().endswith('.xlsx') else pd.read_csv(args.input)
        if args.text_column not in frame: raise ValueError(f'Column {args.text_column!r} missing')
        if frame[args.text_column].isna().any(): raise ValueError('Input contains missing text')
        frame = frame.copy()
        frame['text'] = frame[args.text_column]
        frame['label4'] = 0
    else:
        while True:
            try: line = input('Tweet (blank to exit)> ')
            except EOFError: break
            if not line: break
            one = argparse.Namespace(**{**vars(args), 'text': line, 'input': None})
            run(one)
        return
    if not frame.text.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Input contains invalid text')
    probs, _ = predict(frame, base / 'best', binary, batch_size=args.batch_size, device=args.device)
    result = frame.drop(columns=['label4']).copy()
    result['predicted_label'] = [LABELS[i] if not binary else ('Russian-prompted' if i else 'original') for i in probs.argmax(axis=1)]
    result['prob_russian_prompted'] = probs[:, 1] if binary else probs[:, 1:].sum(axis=1)
    result['predicted_binary'] = (result.prob_russian_prompted >= threshold).map({True: 'Russian-prompted', False: 'original'})
    for i in range(probs.shape[1]): result[f'prob_{LABELS[i] if not binary else ("original" if i == 0 else "russian_prompted")}'] = probs[:, i]
    if args.input:
        target = args.output or str(base / 'batch_predictions.csv')
        if target.lower().endswith('.xlsx'): result.to_excel(target, index=False)
        else: result.to_csv(target, index=False, encoding='utf-8-sig')
        print(target)
    else: print(result.to_json(orient='records', force_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--robustness', action='store_true')
    p.add_argument('--text')
    p.add_argument('--input')
    p.add_argument('--output')
    p.add_argument('--text-column', default='text')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', choices=['cpu', 'cuda'])
    run(p.parse_args())
