import hashlib
from crowdtensor.transport.local import LocalFilesystemArtifactPlane
def test_resume_idempotent_and_range(tmp_path):
 p=LocalFilesystemArtifactPlane(tmp_path/'store'); data=b'abcdefghij'*100; h=hashlib.sha256(data).hexdigest(); p.begin_upload('x',byte_length=len(data),sha256=h,chunk_size=100)
 for i in (0,1): p.upload_chunk('x',i,data[i*100:(i+1)*100],hashlib.sha256(data[i*100:(i+1)*100]).hexdigest())
 assert p.resume_upload('x')=={0,1}; p.upload_chunk('x',0,data[:100],hashlib.sha256(data[:100]).hexdigest())
 try: p.upload_chunk('x',2,b'bad','0'*64); assert False
 except ValueError: pass
 for i in range(2,10): p.upload_chunk('x',i,data[i*100:(i+1)*100],hashlib.sha256(data[i*100:(i+1)*100]).hexdigest())
 p.finalize_upload('x'); out=tmp_path/'range'; p.download('x',out,[(10,30)]); assert out.read_bytes()==data[10:30]
