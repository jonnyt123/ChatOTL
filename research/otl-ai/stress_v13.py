"""Fresh post-selection stress test; no training or selection."""
import argparse, json, random
from pathlib import Path
import torch
import polynomial_v13 as p

def stress(directory):
    torch.set_num_threads(1)
    report={}
    for fmt in ['model.safetensors','model-int8.safetensors']:
        m=p.load(directory/fmt,'bilinear')
        result={'complete_digit_grid':p.score(m,sum(p.v.dataset(),[]))}
        rng=random.Random(17831)
        for width in [4,6,8]:
            scores=[]
            for op in range(3):
                hits=0
                for _ in range(40):
                    a,b=rng.randrange(10**(width-1),10**width),rng.randrange(10**(width-1),10**width)
                    if op==1:a,b=max(a,b),min(a,b)
                    hits+=p.compose(m,a,b,op)==(a+b,a-b,a*b)[op]
                scores.append([hits,40])
            result[str(width)+'_digits']=scores
        edge=[(99999999,1,0),(100000000,1,1),(100000000,99999999,1),(0,0,0),(0,0,1),(0,98765432,2),(99999999,99999999,2),(10101010,90909090,0)]
        result['edge_cases']=[sum(p.compose(m,a,b,op)==(a+b,a-b,a*b)[op] for a,b,op in edge),len(edge)]
        report[fmt]=result
    return report

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--directory',type=Path,required=True);args=cli.parse_args()
    print(json.dumps(stress(args.directory),indent=2))
