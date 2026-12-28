from crowdtensor.runtime.invite import decode_invite, encode_invite
def test_invite_roundtrip():
 x=encode_invite('http://127.0.0.1:8765','secret'); assert x.startswith('ct1_'); assert decode_invite(x)=={'url':'http://127.0.0.1:8765','token':'secret'}
