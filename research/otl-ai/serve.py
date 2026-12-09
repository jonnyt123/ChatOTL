"""Local-only experimental OpenAI-compatible adapter. Never expose publicly."""
import argparse, hmac, json, os, time, uuid
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import torch
from otl import load, generate
class Message(BaseModel):
    role: str
    content: str=Field(min_length=1,max_length=4096)
class Request(BaseModel):
    model: str
    messages: list[Message]=Field(min_length=1,max_length=16)
    stream: bool=False
    temperature: float=0
def create_app(checkpoint,secret):
    if not secret or len(secret)<32: raise ValueError('Set a local token of at least 32 characters')
    torch.set_num_threads(1); model=load(checkpoint); app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    @app.post('/v1/chat/completions')
    def chat(body: Request, authorization: str=Header(default='')):
        if not hmac.compare_digest(authorization,'Bearer '+secret): raise HTTPException(401,'Unauthorized')
        if body.model!='otl-nano-experimental' or body.messages[-1].role!='user': raise HTTPException(400,'Unsupported model or message sequence')
        prompt=body.messages[-1].content
        reply=generate(model,prompt) or '[Experimental model returned no text]'
        base={'id':'chatcmpl-'+uuid.uuid4().hex,'created':int(time.time()),'model':body.model}
        if not body.stream: return {**base,'object':'chat.completion','choices':[{'index':0,'message':{'role':'assistant','content':reply},'finish_reason':'stop'}]}
        def events():
            for delta,reason in [({'role':'assistant','content':reply},None),({},'stop')]:
                yield 'data: '+json.dumps({**base,'object':'chat.completion.chunk','choices':[{'index':0,'delta':delta,'finish_reason':reason}]})+'\n\n'
            yield 'data: [DONE]\n\n'
        return StreamingResponse(events(),media_type='text/event-stream')
    return app
if __name__=='__main__':
    import uvicorn
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/nano-int8.safetensors'));p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    if os.getenv('OTL_ENABLE_EXPERIMENTAL')!='1': p.error('Set OTL_ENABLE_EXPERIMENTAL=1 to acknowledge research-only status')
    uvicorn.run(create_app(a.checkpoint,os.getenv('OTL_LOCAL_TOKEN','')),host='127.0.0.1',port=a.port)
