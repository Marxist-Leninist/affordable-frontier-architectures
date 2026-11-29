"""Convert the full induction result to the inference checkpoint."""
import json
from pathlib import Path
x=json.loads(Path('distribution.json').read_text())
y={'threshold':x['threshold'],'calib':[x[k] for k in ('calib_correct','calib_wrong','calib_total')], 'lookup':{k:[v['frequency'],v['match'][1] if v['match'] else None] for k,v in x['cells'].items()}}
Path('lexical-checkpoint.json').write_text(json.dumps(y,separators=(',',':'))+'\n')
