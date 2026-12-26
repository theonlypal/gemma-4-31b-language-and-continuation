"""Offline non-inference checks of array indexing, decision logic and token handling."""
import sys
from pathlib import Path
from schedules import ROOT,read,sha
import runner
def check():
    if not __debug__:raise RuntimeError('Assertions required')
    import torch,transformers
    from transformers.models.gemma4 import modeling_gemma4
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'model',local_files_only=True,trust_remote_code=False)
    assert sha(Path(modeling_gemma4.__file__).read_bytes())=='9485fcd93164ece7ec077e39c608459ad7cd02227922459f4c0516dca426f53f'
    assert transformers.__version__=='5.27.1' and torch.__version__.split('+')[0]=='2.10.0'
    for ids,name in [([106],'immediate_turn'),([1],'document_end'),([50],'tool_boundary'),([107,106],'whitespace'),([107],'limit'),([100,45518,107,101,106],'post_thought_turn'),([100,106],'ambiguous_control')]:
        assert runner.decode_answer(ids,tok)['outcome']==name
    assert runner.decode_answer([236977,240194,243088,237224,241366,237743,106],tok)['answer_hex']=='d8b4d6b8d781d7a8d6b0d798'
    from analysis_rules import fisher100
    assert fisher100(0,0)==1 and fisher100(0,100)==fisher100(100,0)<1e-50 and fisher100(50,50)==1
    data=read('causal_schedule.jsonl')
    for layer,head,width in [(0,0,8192),(0,31,8192),(59,31,16384),(5,1,16384),(59,None,5376)]:
        kind='head' if head is not None else 'residual'
        j=data[7920]
        bank={j['donor']:{(layer,kind):torch.ones((2,width))},j['same']:{(layer,kind):-torch.ones((2,width))}}
        x=torch.zeros((6,4,width))
        y=runner.alter(x,j,bank,layer,head)
        span=width if head is None else width//32
        start=0 if head is None else head*span
        assert not x.any() and not y[:2].any()
        assert not y[:,:,:start].any() and not y[:,:,start+span:].any()
        assert not y[2:5,:-1].any() and not y[5,-1].any() and not y[5,:-2].any()
        assert y[2].sum()==y[5].sum()==span and y[3].sum()==-span
        assert torch.isclose(y[2].norm(),y[4].norm(),rtol=1e-5)
    settings={(j['layer'],j['head']):{'B.en.E':-1,'B.en.G':1} for j in data[:1980]}
    settings[59,None]['B.en.E']=100
    sites=runner.nominate(settings)
    assert sites['selected_residual']['layer']==0 and sites['selected_head']['head']==0 and sites['control_head']['head']==16
    assert sites['selected_residual']['discovery_gain']==-1
    assert 0<runner.uniform('12'*32,0)<1 and runner.uniform('12'*32,0)!=runner.uniform('12'*32,1)
    print('PASS | tokenizer control IDs, state labels, exact bytes, tensor slices, signed ranking, seeds | no model instantiated')
if __name__=='__main__':check()
