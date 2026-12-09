"""Bounded inference adapter, never auto-retries ambiguous provider requests."""
import httpx
from urllib.parse import urlsplit

class Uncertain(RuntimeError): pass

def complete(client, endpoint, secret, model, messages, output_limit, reserved):
    u=urlsplit(endpoint)
    if u.scheme!='https' or not u.hostname or u.username or u.password or u.query or u.fragment or u.path!='/v1/chat/completions': raise ValueError('Require trusted HTTPS completion endpoint')
    if not secret or type(output_limit) is not int or type(reserved) is not int or not 0<output_limit<=reserved: raise ValueError('Invalid budget')
    try:
        with client.stream('POST',endpoint,headers={'Authorization':'Bearer '+secret},json={'model':model,'messages':messages,'max_tokens':output_limit,'stream':False},follow_redirects=False,timeout=30) as response:
            response.raise_for_status(); raw=bytearray()
            for chunk in response.iter_bytes():
                raw.extend(chunk)
                if len(raw)>1_000_000: raise Uncertain('Response exceeds bound')
        import json
        data=json.loads(raw); usage=data['usage']; p,c=usage['prompt_tokens'],usage['completion_tokens']; total=usage['total_tokens']; choice=data['choices'][0]; text=choice['message']['content']
        if any(type(x) is not int or x<0 for x in (p,c,total)) or p+c!=total or total>reserved or c>output_limit or choice['finish_reason']!='stop' or not isinstance(text,str) or not text.strip(): raise Uncertain('Invalid response or usage')
        return text,total
    except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError) as e: raise Uncertain('Provider result unresolved; retain reservation') from e
