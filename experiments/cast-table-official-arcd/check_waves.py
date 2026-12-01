"""Offline checks for QoS rejection recovery and completed-shard reuse."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import ariel
from audit import read, write
import submit_arcd_full_waves as waves


def check():
    with tempfile.TemporaryDirectory(prefix='arcd-wave-check-') as temp:
        runs = Path(temp)/'runs'
        inflight = runs/'submit-in-flight.json'
        denied_ticket = '1796149271100775278'
        indices = list(range(69))
        write(inflight,dict(ticket=denied_ticket,phase='full',requested=indices))

        with patch.multiple(ariel,RUNS=runs,ROOT=Path(temp)), patch.object(waves,'active_arrays',return_value=set()):
            with patch.object(ariel,'command',return_value='509723|arcd-official-v2|PENDING'):
                try:
                    waves.verify_recovery(denied_ticket)
                except ValueError:
                    assert inflight.exists()
                else:
                    raise AssertionError('Recovered an ambiguous allocation')
            with patch.object(ariel,'command',return_value=''):
                waves.verify_recovery(denied_ticket)
            assert not inflight.exists()
            assert read(runs/'full/rejected-submissions'/f'{denied_ticket}.json')['requested']==indices

            plan = dict(shards=[None]*69)
            with patch.object(ariel,'valid',side_effect=lambda phase,i,shard:i<2):
                pending = waves.pending(plan)
            assert pending==indices[2:]
            refusal = SimpleNamespace(returncode=1,stdout='',stderr='sbatch: error: QOSMaxSubmitJobPerUserLimit')
            ok = SimpleNamespace(returncode=0,stdout='509999\n',stderr='')
            samples = dict(available_workers=4,max_wall_seconds=14400,exclude=[])
            with patch.object(ariel,'resources',return_value=samples), \
                    patch.object(ariel,'command',return_value='test-only estimate'), \
                    patch.object(waves,'quota_slots',return_value=4), \
                    patch.object(waves.subprocess,'run',side_effect=[refusal,ok]) as call:
                receipt = waves.submit_wave(pending,30)
                assert receipt['requested']==[2,3] and receipt['workers']==2
                assert '--array=2,3,4,5%4' in call.call_args_list[0].args[0]
                assert '--array=2,3%2' in call.call_args_list[1].args[0]
            assert len(list((runs/'full/rejected-submissions').glob('*.json')))==2
            assert not inflight.exists()
            assert read(runs/'full/submissions'/f"{receipt['ticket']}.json")==receipt

            with patch.object(ariel,'accounting',return_value={'rows':['509999_2|COMPLETED|0:0|00:59',
                                                                      '509999_3|COMPLETED|0:0|01:01']}), \
                    patch.object(ariel,'valid',return_value=True):
                waves.wait_wave(receipt,plan)
            with patch.object(ariel,'accounting',return_value={'rows':['509999_2|COMPLETED|0:0|00:59',
                                                                      '509999_3|FAILED|1:0|01:01']}):
                try:
                    waves.wait_wave(receipt,plan)
                except ValueError as e:
                    assert 'Wave 509999 failed' in str(e)
                else:
                    raise AssertionError('Failed wave was accepted')
            done_rows = {'rows':['509999_2|COMPLETED|0:0|00:59','509999_3|COMPLETED|0:0|01:01']}
            seen = iter([False,False,True,True,True,True])
            with patch.object(ariel,'accounting',return_value=done_rows), \
                    patch.object(ariel,'valid',side_effect=lambda *a:next(seen,True)), \
                    patch.object(waves.os,'listdir',side_effect=FileNotFoundError), patch.object(waves.time,'sleep') as pause:
                waves.wait_wave(receipt,plan)
                assert pause.call_count==1
            with patch.object(ariel,'accounting',return_value=done_rows), \
                    patch.object(ariel,'valid',return_value=False), \
                    patch.object(waves,'RESULT_GRACE',0.05), \
                    patch.object(waves.os,'listdir'), patch.object(waves.time,'sleep'):
                try:
                    waves.wait_wave(receipt,plan)
                except ValueError as e:
                    assert 'missing validated results for shards [2, 3]' in str(e)
                else:
                    raise AssertionError('Absent results were accepted')
        work = Path(temp)/'work'
        work.mkdir()
        write(work/'environment.json',{'versions':{}})
        write(runs/'smoke/verified.json',{})
        verified = set()
        submitted = []
        def send(indices, minutes):
            assigned = indices[:4]
            submitted.append(assigned)
            return {'requested':assigned}
        def settle(wave, plan):
            assert not verified.intersection(wave['requested'])
            verified.update(wave['requested'])
        with patch.multiple(ariel,RUNS=runs,WORK=work), patch.object(ariel,'check_source'), \
                patch.object(ariel,'dependencies',return_value={}), \
                patch.object(ariel,'plan_shards',return_value=plan), \
                patch.object(ariel,'submissions',return_value=[]), \
                patch.object(ariel,'verify') as verifier, \
                patch.object(ariel,'valid',side_effect=lambda phase,i,shard:i in verified), \
                patch.object(waves,'active_arrays',return_value=set()), \
                patch.object(waves,'submit_wave',side_effect=send), \
                patch.object(waves,'wait_wave',side_effect=settle):
            waves.run(30,None)
        assert verified==set(indices) and len(submitted)==18 and max(map(len,submitted))==4
        verifier.assert_called_once_with('full')
    qos = 'qos_janthonio03_2026_2'
    header = 'Name|Priority|MaxTRESPU|MaxJobsPU|MaxSubmitPU|MaxWall'
    with patch.object(ariel,'command',return_value=f'{header}\n{qos}|0|gres/gpu=4||10|6-00:00:00'):
        assert waves.submit_limit()==10
    with patch.object(ariel,'command',return_value=f'{header}\n{qos}|0|gres/gpu=4|||6-00:00:00'):
        assert waves.submit_limit() is None
    with patch.object(ariel,'command',side_effect=[f'{header}\n{qos}|0|gres/gpu=4||10|', '\n'.join([qos]*7+['other'])]):
        assert waves.quota_slots()==3
    with tempfile.TemporaryDirectory(prefix='arcd-wave-check-') as temp:
        refusal = SimpleNamespace(returncode=1,stdout='',stderr='sbatch: error: QOSMaxSubmitJobPerUserLimit')
        samples = dict(available_workers=4,max_wall_seconds=14400,exclude=[])
        with patch.multiple(ariel,RUNS=Path(temp)/'runs',ROOT=Path(temp)), \
                patch.object(ariel,'resources',return_value=samples), \
                patch.object(ariel,'command',return_value=''), \
                patch.object(waves,'quota_slots',return_value=None), \
                patch.object(waves.subprocess,'run',return_value=refusal) as call:
            try:
                waves.submit_wave(list(range(10)),30)
            except ValueError as e:
                assert 'one-task array' in str(e)
            else:
                raise AssertionError('Repeated QoS refusals were not stopped')
            assert call.call_count==3
            assert not (Path(temp)/'runs/submit-in-flight.json').exists()
    print('QOS_WAVE_REGRESSION_PASS 69 shards in 18 waves; submit-limit parsing, refusal stop, delayed NAS results')


if __name__=='__main__':
    check()
