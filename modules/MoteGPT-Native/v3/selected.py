"""Read-only loading of a separately verified day candidate."""
import json
from pathlib import Path
from checkpoint_contract import BASE_SHA,DELTA_SHA,checked_load,validate_tensors
from v2.tokenizer_v2 import TOKENIZER_SHA256

def apply_best(m):
    folder=Path(__file__).resolve().parents[1]/'runs/motegpt_sft/dec19_v2_full'
    if folder.resolve()!=folder or not (folder/'decision.json').is_file():
        raise ValueError('Нет повторно проверенного дневного кандидата.')
    def read(name):return json.loads((folder/name).read_text(encoding='utf8'))
    decision=read('decision.json')
    if not decision.get('accepted'):raise ValueError('Кандидат не прошёл отбор.')
    receipt=read('best.json')
    if receipt['slot'] not in (0,1) or decision['accepted']!=receipt['progress']['step']:
        raise ValueError('Шаг проверки не совпадает с кандидатом.')
    state=checked_load(folder/('best-%d.pt'%receipt['slot']),root=folder,sha256=receipt['sha256'])
    meta=state['meta']
    if (meta['base'],meta['delta'],meta['tokenizer'])!=(BASE_SHA,DELTA_SHA,TOKENIZER_SHA256) or state['progress']!=receipt['progress']:
        raise ValueError('Неподходящий набор весов.')
    validate_tensors(state['model'],m.state_dict())
    m.load_state_dict(state['model'],strict=True)
    return m
