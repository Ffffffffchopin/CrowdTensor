from fastapi.testclient import TestClient
from crowdtensor.transport.http_server import HttpTransportServer
def test_outbound_control_plane_lifecycle(tmp_path):
 s=HttpTransportServer(tmp_path/'a','t'); c=TestClient(s.app); h={'Authorization':'Bearer t'}
 r=c.post('/v1/nodes/register',json={'island_id':'i1','runtime':'cpu'},headers=h); assert r.status_code==200; sid=r.json()['session_id']
 assert c.post(f'/v1/sessions/{sid}/heartbeat',headers=h).status_code==200
 assert c.post(f'/v1/sessions/{sid}/claim',headers=h).json()['status']=='no_work'
 assert c.post(f'/v1/sessions/{sid}/submit',json={'work_id':'w','artifact':{'artifact_id':'a'}},headers=h).json()['accepted']
 assert c.get('/v1/project/status',headers=h).json()['active_islands']==1
