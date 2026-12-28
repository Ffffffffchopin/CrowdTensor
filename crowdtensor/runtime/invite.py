from __future__ import annotations
import base64, json
def encode_invite(url: str, token: str) -> str:
    raw=json.dumps({'url':url,'token':token},separators=(',',':')).encode()
    return 'ct1_'+base64.urlsafe_b64encode(raw).decode().rstrip('=')
def decode_invite(value: str) -> dict[str,str]:
    if not value.startswith('ct1_'): raise ValueError('invalid_invite')
    raw=base64.urlsafe_b64decode(value[4:]+'='*((4-len(value[4:])%4)%4)); data=json.loads(raw)
    if not isinstance(data.get('url'),str) or not isinstance(data.get('token'),str): raise ValueError('invalid_invite')
    return data
