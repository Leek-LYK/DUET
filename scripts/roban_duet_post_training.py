"""Wait for the active Roban run and, only after success, evaluate and render.

This supervisor never stops or restarts training. It requires the exact source
snapshot, a complete 25k checkpoint, and an idle physical GPU 7. A failure stops
the pipeline and preserves logs/partial results. It does not claim task success.
"""
from __future__ import annotations

import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/data/liyinkun/project/DUET')
RUN = ROOT/'logs/rsl_rl/2026-11-10_23-57-53-Locomotion-Initial-Roban_S22_21dof'
G1_CHECKPOINT = ROOT/'logs/rsl_rl/2026-11-10_11-31-35-Locomotion-G1_23dof/model_24000.pt'
G1_SHA256 = '3ea08646492d84fc6ad508529ef7855745cc7c823812cd0e3318b0db76479aef'
DEV = ROOT/'outputs/roban_duet_development'
PROV = DEV/'provenance'
OUT = ROOT/'outputs/roban_duet_final_eval_20261110'
STATUS = DEV/'post_training_status.json'
UUID = 'GPU-6c1646c9-a004-f383-9152-9a1f0ae13cd0'
ITERATIONS = (10000,12000,14000,16000,18000,20000,22000,24000,25000)


def now():
  return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def status(phase, **extra):
  data={'updated_at':now(),'phase':phase,'supervisor_pid':os.getpid(),**extra}
  tmp=STATUS.with_suffix('.json.tmp')
  tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
  tmp.replace(STATUS)
  print('STATUS',json.dumps(data,ensure_ascii=False),flush=True)


def sha(path):
  h=hashlib.sha256()
  with path.open('rb') as f:
    for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
  return h.hexdigest()


def process_start(pid):
  try:
    raw=Path(f'/proc/{pid}/stat').read_text()
    fields=raw[raw.rfind(')')+2:].split()
    return fields[0],fields[19]  # state and starttime (proc fields 3 and 22)
  except (FileNotFoundError,ProcessLookupError): return None,None


def validate_sources():
  manifest=PROV/'source_files.sha256'
  recorded={line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()}
  current={str(path.relative_to(ROOT)) for path in (ROOT/'src').rglob('*')
           if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc'}
  if recorded!=current:
    raise RuntimeError(f'Training source inventory changed: added={sorted(current-recorded)}, removed={sorted(recorded-current)}')
  check=subprocess.run(['sha256sum','-c',str(manifest)],cwd=ROOT,
                       stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
  if check.returncode: raise RuntimeError('Training source snapshot no longer matches: '+check.stderr[-2000:])
  for line in (PROV/'tool_scripts.sha256').read_text().splitlines():
    expected,path=line.split(maxsplit=1)
    frozen=PROV/Path(path).name
    if not frozen.is_file() or sha(frozen)!=expected:
      raise RuntimeError(f'Frozen evaluator or renderer hash mismatch: {frozen}')


def validate_training():
  import torch
  log=DEV/'formal.log'
  saw_final=False
  with log.open(errors='replace') as f:
    for line in f:
      if 'Learning iteration 25000/25001' in line:saw_final=True
      if '[NanGuard] Detected' in line or 'Traceback (most recent call last)' in line or 'FloatingPointError:' in line:
        raise RuntimeError('Training log contains a numeric guard or traceback; review before evaluation')
  if not saw_final: raise RuntimeError('Training stopped before reporting the final iteration')
  if not G1_CHECKPOINT.is_file():raise RuntimeError(f'Missing G1 reference checkpoint: {G1_CHECKPOINT}')
  if sha(G1_CHECKPOINT)!=G1_SHA256:raise RuntimeError('G1 reference checkpoint hash changed')
  g1=torch.load(G1_CHECKPOINT,map_location='cpu',weights_only=False)
  if g1.get('iter')!=24000:raise RuntimeError('G1 reference checkpoint has the wrong iteration')
  for iteration in ITERATIONS:
    path=RUN/f'model_{iteration}.pt'
    if not path.is_file():raise RuntimeError(f'Missing checkpoint: {path}')
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint.get('iter')!=iteration:raise RuntimeError(f'Wrong iteration in {path}')
    counter=checkpoint.get('infos',{}).get('env_state',{}).get('common_step_counter')
    if counter != (iteration+1)*24:raise RuntimeError(f'Wrong curriculum counter in {path}: {counter}')
    for key in ('actor_state_dict','critic_state_dict'):
      for name,value in checkpoint[key].items():
        if isinstance(value,torch.Tensor) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
          raise RuntimeError(f'Non-finite checkpoint {path}: {key}.{name}')
    for index,state in checkpoint.get('optimizer_state_dict',{}).get('state',{}).items():
      for name,value in state.items():
        if isinstance(value,torch.Tensor) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
          raise RuntimeError(f'Non-finite checkpoint {path}: optimizer[{index}].{name}')
  return len(ITERATIONS)


def gpu7_idle():
  gpu=subprocess.run(['nvidia-smi','-i','7','--query-gpu=uuid,memory.used,utilization.gpu',
                      '--format=csv,noheader,nounits'],check=True,text=True,capture_output=True)
  parts=[x.strip() for x in gpu.stdout.strip().split(',')]
  if len(parts)!=3 or parts[0]!=UUID:raise RuntimeError(f'Physical GPU 7 identity changed: {parts}')
  memory,util=int(parts[1]),int(parts[2])
  apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid',
                       '--format=csv,noheader,nounits'],check=True,text=True,capture_output=True)
  active=[line.strip() for line in apps.stdout.splitlines() if UUID in line]
  return not active and memory<128 and util==0, {'memory_mib':memory,'utilization_pct':util,'active_compute':active}


def wait_gpu(phase):
  while True:
    free,detail=gpu7_idle()
    if free:return
    status('waiting_for_gpu7',next_phase=phase,gpu=detail)
    time.sleep(30)


def egl_device_for_gpu7():
  # EGL's CUDA ordinal is converted back to a PCI address through the CUDA
  # driver before matching nvidia-smi's physical GPU 7; CUDA visibility is not
  # masked while this mapping is queried.
  os.environ.pop('CUDA_VISIBLE_DEVICES',None)
  os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
  expected=subprocess.run(['nvidia-smi','-i','7','--query-gpu=pci.bus_id',
    '--format=csv,noheader'],check=True,text=True,capture_output=True).stdout.strip().lower()
  expected=expected[-12:]
  egl=c.CDLL('libEGL.so.1');egl.eglGetProcAddress.argtypes=[c.c_char_p];egl.eglGetProcAddress.restype=c.c_void_p
  def fn(name,restype,*args):
    ptr=egl.eglGetProcAddress(name)
    if not ptr:raise RuntimeError(f'Missing EGL extension {name!r}')
    return c.CFUNCTYPE(restype,*args)(ptr)
  query=fn(b'eglQueryDevicesEXT',c.c_uint,c.c_int,c.POINTER(c.c_void_p),c.POINTER(c.c_int))
  attrib=fn(b'eglQueryDeviceAttribEXT',c.c_uint,c.c_void_p,c.c_int,c.POINTER(c.c_ssize_t))
  n=c.c_int(); devices=(c.c_void_p*64)()
  if not query(64,devices,c.byref(n)):raise RuntimeError('Cannot enumerate EGL devices')
  driver=c.CDLL('libcuda.so.1')
  if driver.cuInit(0):raise RuntimeError('CUDA driver initialization failed')
  for i in range(n.value):
    ordinal=c.c_ssize_t(-1)
    if not attrib(devices[i],0x323A,c.byref(ordinal)) or ordinal.value<0:continue
    dev=c.c_int();buf=c.create_string_buffer(32)
    if driver.cuDeviceGet(c.byref(dev),int(ordinal.value)):continue
    if driver.cuDeviceGetPCIBusId(buf,len(buf),dev):continue
    if buf.value.decode().lower()[-12:]==expected:return i
  raise RuntimeError(f'No EGL device mapped to physical GPU 7 at {expected}')


def child_command(phase,args,log_path,env):
  status(phase,command=args,log=str(log_path))
  with log_path.open('w') as log:
    proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    status(phase,child_pid=proc.pid,log=str(log_path))
    ret=proc.wait()
  if ret:raise RuntimeError(f'{phase} failed with exit {ret}; see {log_path}')


def validate_optional_gait_metrics(row):
  for metric,count_key in (('foot_slip_speed_m_s','foot_slip_valid_env_steps'),
                           ('action_second_difference_mean','action_second_difference_valid_env_steps')):
    count=row.get(count_key)
    if not isinstance(count,int) or not 0<=count<=row['valid_samples']:
      raise RuntimeError(f'Invalid {count_key}: {row}')
    value=row.get(metric)
    if (count and (value is None or not math.isfinite(float(value)))) or (not count and value is not None):
      raise RuntimeError(f'Invalid {metric}: {row}')


def combine_optional_gait_metric(a,b,metric,count_key):
  count=a[count_key]+b[count_key]
  if not count:return None
  return sum(row[metric]*row[count_key] for row in (a,b) if row[count_key])/count


def select_checkpoint():
  data=json.loads((OUT/'evaluation.json').read_text())
  rows=data['results']
  if len(rows)!=len(ITERATIONS)*2:raise RuntimeError(f'Expected {len(ITERATIONS)*2} results; got {len(rows)}')
  by_iter={}
  for row in rows:
    if row.get('task')!='Roban-S22-21Dof-Duet-Flat':raise RuntimeError(f'Unexpected Roban task: {row}')
    m=re.fullmatch(r'model_(\d+)\.pt',Path(row['checkpoint']).name)
    if not m:raise RuntimeError(f'Unexpected checkpoint {row}')
    iteration=int(m.group(1)); seed=row['seed']
    if iteration not in ITERATIONS or seed not in (0,1):raise RuntimeError(f'Unexpected result {row}')
    expected=RUN/f'model_{iteration}.pt'
    if Path(row['checkpoint'])!=expected or row['checkpoint_sha256']!=sha(expected):raise RuntimeError(f'Checkpoint provenance mismatch: {row}')
    if row['num_envs']!=1024 or row['steps']!=1000:raise RuntimeError(f'Wrong evaluation protocol: {row}')
    if row.get('self_contact_sensor_slots')!=1:raise RuntimeError(f'Unexpected self-contact sensor configuration: {row}')
    if not all(math.isfinite(float(row[k])) for k in ('score','vxy_err_m_s','yaw_err_rad_s','height_err_m','falls_per_env_min',
      'arm_target_tracking_mae_rad','arm_target_speed_rad_s','self_contact_over_50n_env_step_fraction','max_self_contact_force_n')):
      raise RuntimeError(f'Non-finite evaluation result: {row}')
    validate_optional_gait_metrics(row)
    if seed in by_iter.setdefault(iteration,{}):raise RuntimeError(f'Duplicate evaluation: {iteration}, {seed}')
    by_iter[iteration][seed]=row
  ranked=[]
  for iteration in ITERATIONS:
    cases=by_iter.get(iteration,{})
    if set(cases)!={0,1}:raise RuntimeError(f'Missing seeds for {iteration}')
    a,b=cases[0],cases[1]
    ranked.append({'iteration':iteration,'checkpoint':a['checkpoint'],'checkpoint_sha256':a['checkpoint_sha256'],
      'total_falls':a['fall_events']+b['fall_events'],
      'mean_falls_per_env_min':(a['falls_per_env_min']+b['falls_per_env_min'])/2,
      'mean_vxy_err_m_s':(a['vxy_err_m_s']+b['vxy_err_m_s'])/2,
      'mean_yaw_err_rad_s':(a['yaw_err_rad_s']+b['yaw_err_rad_s'])/2,
      'mean_height_err_m':(a['height_err_m']+b['height_err_m'])/2,
      'mean_arm_target_tracking_mae_rad':(a['arm_target_tracking_mae_rad']+b['arm_target_tracking_mae_rad'])/2,
      'mean_arm_target_speed_rad_s':(a['arm_target_speed_rad_s']+b['arm_target_speed_rad_s'])/2,
      'mean_self_contact_over_50n_env_step_fraction':(a['self_contact_over_50n_env_step_fraction']+b['self_contact_over_50n_env_step_fraction'])/2,
      'max_self_contact_force_n':max(a['max_self_contact_force_n'],b['max_self_contact_force_n']),
      'foot_slip_speed_m_s':combine_optional_gait_metric(a,b,'foot_slip_speed_m_s','foot_slip_valid_env_steps'),
      'action_second_difference_mean':combine_optional_gait_metric(a,b,'action_second_difference_mean','action_second_difference_valid_env_steps'),
      'mean_score':(a['score']+b['score'])/2})
  ranked.sort(key=lambda r:(r['mean_score'],r['total_falls'],r['iteration']))
  g1_rows=json.loads((OUT/'g1_baseline.json').read_text())['results']
  if len(g1_rows)!=2 or {r['seed'] for r in g1_rows}!={0,1}:
    raise RuntimeError('Expected two G1 reference seeds')
  for row in g1_rows:
    if (row.get('task')!='Unitree-G1-23Dof-Duet-Flat' or Path(row['checkpoint'])!=G1_CHECKPOINT
        or row['checkpoint_sha256']!=sha(G1_CHECKPOINT) or row['num_envs']!=1024 or row['steps']!=1000
        or row.get('self_contact_sensor_slots')!=1):
      raise RuntimeError(f'G1 baseline protocol or provenance mismatch: {row}')
    if not all(math.isfinite(float(row[k])) for k in ('score','vxy_err_m_s','yaw_err_rad_s','height_err_m','falls_per_env_min',
      'arm_target_tracking_mae_rad','arm_target_speed_rad_s','self_contact_over_50n_env_step_fraction','max_self_contact_force_n')):
      raise RuntimeError(f'Non-finite G1 baseline result: {row}')
    validate_optional_gait_metrics(row)
  a,b=g1_rows
  g1={'checkpoint':str(G1_CHECKPOINT),'checkpoint_sha256':sha(G1_CHECKPOINT),'seeds':[0,1],
      'total_falls':a['fall_events']+b['fall_events'],
      'mean_vxy_err_m_s':(a['vxy_err_m_s']+b['vxy_err_m_s'])/2,
      'mean_yaw_err_rad_s':(a['yaw_err_rad_s']+b['yaw_err_rad_s'])/2,
      'mean_height_err_m':(a['height_err_m']+b['height_err_m'])/2,
      'mean_arm_target_tracking_mae_rad':(a['arm_target_tracking_mae_rad']+b['arm_target_tracking_mae_rad'])/2,
      'mean_arm_target_speed_rad_s':(a['arm_target_speed_rad_s']+b['arm_target_speed_rad_s'])/2,
      'mean_self_contact_over_50n_env_step_fraction':(a['self_contact_over_50n_env_step_fraction']+b['self_contact_over_50n_env_step_fraction'])/2,
      'max_self_contact_force_n':max(a['max_self_contact_force_n'],b['max_self_contact_force_n']),
      'foot_slip_speed_m_s':combine_optional_gait_metric(a,b,'foot_slip_speed_m_s','foot_slip_valid_env_steps'),
      'action_second_difference_mean':combine_optional_gait_metric(a,b,'action_second_difference_mean','action_second_difference_valid_env_steps'),
      'source':'g1_baseline.json; same evaluator, environment count, duration and seeds; robot heights/arm distributions differ'}
  result={'created_at':now(),'selection':'Lowest mean of repository weighted score over seeds 0 and 1; evaluation noise can affect ordering.',
    'g1_reference':g1,
    'ranked':ranked,'selected':ranked[0]}
  (OUT/'selection.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
  return result


def validate_videos():
  manifest=json.loads((OUT/'manifest.json').read_text())
  expected={'01_forward','02_backward','03_lateral','04_turn','05_height','06_arm_motion','07_deep_squat','08_low_walk'}
  videos=manifest['videos']
  if (len(videos)!=len(expected) or {v['name'] for v in videos}!=expected
      or len({v['video'] for v in videos})!=len(expected) or manifest.get('smoke_only')):
    raise RuntimeError('Expected eight distinct full videos')
  verified=[]
  for video in manifest['videos']:
    path=OUT/video['video']
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
      'stream=codec_name,width,height,nb_frames:format=duration','-of','json',str(path)],
      capture_output=True,text=True,check=True)
    info=json.loads(probe.stdout);stream=info['streams'][0];duration=float(info['format']['duration'])
    if (stream['codec_name']!='h264' or stream['width']!=1280 or stream['height']!=720
        or int(stream['nb_frames'])!=250 or abs(duration-10)>1e-3):
      raise RuntimeError(f'Invalid video {path}: {info}')
    subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True)
    verified.append({'path':str(path),'sha256':sha(path),'frames':250,'duration_s':duration,
                     'reset_count':video['reset_count']})
  (OUT/'video_validation.json').write_text(json.dumps({'created_at':now(),'videos':verified},ensure_ascii=False,indent=2)+'\n')
  return manifest


def validate_command_sweep(selection):
  data=json.loads((OUT/'command_sweep.json').read_text());rows=data['results']
  commands={'stand':(0.,0.,0.,.74),'forward':(.5,0.,0.,.74),'backward':(-.35,0.,0.,.74),
    'lateral_left':(0.,.3,0.,.74),'lateral_right':(0.,-.3,0.,.74),
    'turn_left':(0.,0.,.5,.74),'turn_right':(0.,0.,-.5,.74),'lower_height':(0.,0.,0.,.60),
    'deep_height':(0.,0.,0.,.56),'low_walk':(.3,0.,0.,.65)}
  tasks={'roban':'Roban-S22-21Dof-Duet-Flat','g1':'Unitree-G1-23Dof-Duet-Flat'}
  if len(rows)!=len(commands)*len(tasks)*2:raise RuntimeError('Wrong number of command-sweep results')
  indexed={}
  for row in rows:
    task=row['task'];seed=row['seed'];scenario=row['scenario']
    if task not in tasks.values() or seed not in (0,1) or scenario not in commands:
      raise RuntimeError(f'Unexpected sweep result: {row}')
    kind='roban' if task==tasks['roban'] else 'g1'
    expected=Path(selection['selected']['checkpoint']) if kind=='roban' else G1_CHECKPOINT
    if Path(row['checkpoint'])!=expected or row['checkpoint_sha256']!=sha(expected):
      raise RuntimeError(f'Sweep checkpoint mismatch: {row}')
    if (row['num_envs']!=128 or row['steps']!=500 or abs(row['policy_dt_s']-.02)>1e-8
        or abs(row['duration_s']-10.)>1e-8 or abs(row['warmup_s']-.5)>1e-8
        or any(abs(a-b)>1e-7 for a,b in zip(row['command'],commands[scenario],strict=True))):
      raise RuntimeError(f'Unexpected sweep protocol: {row}')
    if not 0<=row['first_fall_envs']<=128 or row['fall_events_including_after_reset']<row['first_fall_envs']:
      raise RuntimeError(f'Invalid sweep fall counts: {row}')
    if abs(row['survival_fraction']-(1.-row['first_fall_envs']/128))>1e-6:
      raise RuntimeError(f'Invalid sweep survival fraction: {row}')
    if not 0<=row['valid_samples']<=128*475:
      raise RuntimeError(f'Invalid sweep sample count: {row}')
    for key in ('mean_actual','mean_abs_error','actual_std'):
      if len(row[key])!=4 or (row['valid_samples'] and not all(math.isfinite(float(x)) for x in row[key])):
        raise RuntimeError(f'Invalid sweep metric {key}: {row}')
      if not row['valid_samples'] and (row['first_fall_envs']!=128 or any(x is not None for x in row[key])):
        raise RuntimeError(f'Invalid no-survivor sweep metric {key}: {row}')
    k=(kind,scenario,seed)
    if k in indexed:raise RuntimeError(f'Duplicate sweep result: {k}')
    indexed[k]=row
  summary={}
  for scenario,command in commands.items():
    summary[scenario]={'command':list(command)}
    for kind in tasks:
      a=indexed[(kind,scenario,0)];b=indexed[(kind,scenario,1)];n=a['valid_samples']+b['valid_samples']
      def weighted(key):
        if not n:return [None]*4
        return [sum(r[key][i]*r['valid_samples'] for r in (a,b) if r['valid_samples'])/n for i in range(4)]
      summary[scenario][kind]={
        'mean_actual':weighted('mean_actual'),
        'mean_abs_error':weighted('mean_abs_error'),
        'first_fall_envs':a['first_fall_envs']+b['first_fall_envs'],
        'total_envs':256,'survival_fraction':1.-(a['first_fall_envs']+b['first_fall_envs'])/256,
        'valid_samples':n}
  result={'created_at':now(),'protocol':data['protocol'],'scenarios':summary}
  (OUT/'command_sweep_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
  return result


def write_summary(selection,manifest,sweep):
  b=selection['selected']; g=selection['g1_reference']
  number=lambda value:'不可计算' if value is None else f'{value:.4f}'
  lines=['# Roban DUET 训练完成后的仿真评测','',
    '训练使用 4096 环境、物理 GPU 7、TensorBoard，正式运行已完成 25001 次更新。',
    '候选检查点为 10000–24000 每 2000 轮和最终 25000；每个检查点在种子 0 和 1 下分别测试 1024 环境、20 秒，包含随机手臂目标、推扰和观测噪声。',
    '按仓库加权分数在两个种子上的均值选择检查点；该有限样本排名不能保证其他条件下最优。','',
    f"选中 `model_{b['iteration']}.pt`：两次测试总跌倒 {b['total_falls']} 次，平面速度误差 {b['mean_vxy_err_m_s']:.4f} m/s，偏航误差 {b['mean_yaw_err_rad_s']:.4f} rad/s，高度误差 {b['mean_height_err_m']:.4f} m。",
    f"对照的 G1 24000 轮两种子合计跌倒 {g['total_falls']} 次，误差约 {g['mean_vxy_err_m_s']:.4f} m/s、{g['mean_yaw_err_rad_s']:.4f} rad/s、{g['mean_height_err_m']:.4f} m。双方使用同一评测代码、环境数、时长和随机种子；机器人的根节点、身高范围与手臂分布不同。",'',
    f"手臂目标跟踪 MAE（按关节和有效环境步平均）Roban {b['mean_arm_target_tracking_mae_rad']:.4f} rad，G1 {g['mean_arm_target_tracking_mae_rad']:.4f} rad；自碰撞传感器在单个有效策略步内出现超过 50 N 峰值的比例分别为 {b['mean_self_contact_over_50n_env_step_fraction']:.4%} 与 {g['mean_self_contact_over_50n_env_step_fraction']:.4%}。传感器只有一个接触槽，无法计全同时发生的自碰撞；两种机器人的几何和手臂目标分布也不同。",'',
    f"接触脚平均滑动速度：Roban {number(b['foot_slip_speed_m_s'])} m/s，G1 {number(g['foot_slip_speed_m_s'])} m/s；策略动作二阶差分均值：Roban {number(b['action_second_difference_mean'])}，G1 {number(g['action_second_difference_mean'])}。滑动速度只统计至少一只脚接触的有效步，动作差分排除了重置附近的步。",'',
    '分项指令测试使用每个种子 128 环境、每项 10 秒，手臂固定、无推扰和观测噪声；误差只统计前 0.5 秒之后仍未跌倒的环境。完整数据与存活率见 `command_sweep.json` 和 `command_sweep_summary.json`。','',
    '| 场景 | 命令 [vx, vy, yaw, h] | Roban 平均实际值 | G1 平均实际值 | Roban / G1 存活 |',
    '| --- | --- | --- | --- | --- |']
  for name,item in sweep['scenarios'].items():
    fmt=lambda values:', '.join('—' if x is None else f'{x:.3f}' for x in values)
    lines.append(f"| {name} | {fmt(item['command'])} | {fmt(item['roban']['mean_actual'])} | {fmt(item['g1']['mean_actual'])} | {item['roban']['survival_fraction']:.1%} / {item['g1']['survival_fraction']:.1%} |")
  lines.extend(['',
    '八段视频使用单环境 play 配置，关闭观测噪声与推扰；06 的手臂是脚本外部目标，其他视频手臂保持默认。07 和 08 分别测试深蹲与低姿态行走。CSV 包含逐帧手臂目标与实际值。','']
  )
  for v in manifest['videos']:
    lines.append(f"- `{v['video']}`：{v['duration_s']} 秒，重置 {v['reset_count']} 次。")
  lines.extend(['','完整测试结果与选型依据见 `evaluation.json`、`selection.json`；视频和数值一致性见 `manifest.json` 与 `video_validation.json`。这些结果均为仿真，未验证真机部署。',''])
  (OUT/'README.md').write_text('\n'.join(lines))


def main():
  p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-pid',type=int,required=True);args=p.parse_args()
  os.chdir(ROOT);state,start=process_start(args.train_pid)
  if state is None or state=='Z':raise RuntimeError(f'Training process {args.train_pid} is not live at supervisor launch')
  command=Path(f'/proc/{args.train_pid}/cmdline').read_bytes().replace(b'\0',b' ').decode('utf8','replace')
  if 'scripts/train.py Roban-S22-21Dof-Duet-Flat' not in command:raise RuntimeError(f'Unexpected training process: {command}')
  validate_sources()
  while True:
    current,actual_start=process_start(args.train_pid)
    if current is None or current=='Z' or actual_start!=start:break
    status('waiting_for_training',train_pid=args.train_pid,train_process_state=current)
    time.sleep(30)
  status('validating_training',train_pid=args.train_pid)
  validate_sources();count=validate_training()
  if OUT.exists():raise RuntimeError(f'Output directory already exists; preserve it and stop: {OUT}')
  OUT.mkdir(parents=True)
  wait_gpu('evaluation')
  env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(ROOT),
    PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/duet-matplotlib',WANDB_MODE='disabled')
  cmd=[str(ROOT/'.venv/bin/python'),'-u',str(PROV/'roban_duet_evaluate.py'),'--device','cuda:0',
       '--num-envs','1024','--steps','1000','--seed','0','1','--checkpoint',
       *(str(RUN/f'model_{i}.pt') for i in ITERATIONS),'--out',str(OUT/'evaluation.json')]
  child_command('evaluating_checkpoints',cmd,OUT/'evaluation.log',env)
  wait_gpu('g1_baseline')
  cmd=[str(ROOT/'.venv/bin/python'),'-u',str(PROV/'roban_duet_evaluate.py'),'--device','cuda:0',
       '--task','Unitree-G1-23Dof-Duet-Flat','--num-envs','1024','--steps','1000',
       '--seed','0','1','--checkpoint',str(G1_CHECKPOINT),'--out',str(OUT/'g1_baseline.json')]
  child_command('evaluating_g1_baseline',cmd,OUT/'g1_baseline.log',env)
  selection=select_checkpoint()
  wait_gpu('command_sweep')
  cmd=[str(ROOT/'.venv/bin/python'),'-u',str(PROV/'duet_command_sweep.py'),'--device','cuda:0',
       '--num-envs','128','--seed','0','1','--seconds','10','--warmup','.5',
       '--roban-checkpoint',selection['selected']['checkpoint'],'--g1-checkpoint',str(G1_CHECKPOINT),
       '--out',str(OUT/'command_sweep.json')]
  child_command('evaluating_command_sweep',cmd,OUT/'command_sweep.log',env)
  sweep=validate_command_sweep(selection)
  wait_gpu('rendering')
  validate_sources()
  # Query EGL before CUDA_VISIBLE_DEVICES is set in the renderer process.
  egl=egl_device_for_gpu7();env.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=str(egl))
  cmd=[str(ROOT/'.venv/bin/python'),'-u',str(PROV/'roban_duet_render.py'),'--device','cuda:0',
       '--checkpoint',selection['selected']['checkpoint'],'--out-dir',str(OUT)]
  child_command('rendering_videos',cmd,OUT/'render.log',env)
  status('validating_outputs')
  manifest=validate_videos()
  if manifest['checkpoint_sha256']!=selection['selected']['checkpoint_sha256']:
    raise RuntimeError('Video checkpoint does not match selected checkpoint')
  source=Path(selection['selected']['checkpoint'])
  checkpoint_copy=OUT/source.name
  shutil.copyfile(source,checkpoint_copy)
  if sha(checkpoint_copy)!=selection['selected']['checkpoint_sha256']:
    raise RuntimeError('Copied checkpoint hash mismatch')
  write_summary(selection,manifest,sweep)
  paths=[OUT/'evaluation.json',OUT/'g1_baseline.json',OUT/'selection.json',OUT/'command_sweep.json',OUT/'command_sweep_summary.json',OUT/'manifest.json',OUT/'video_validation.json',OUT/'README.md',
         checkpoint_copy, OUT/manifest['actor_onnx'],
         *(OUT/v['video'] for v in manifest['videos']),*(OUT/v['measurements'] for v in manifest['videos'])]
  (OUT/'SHA256SUMS').write_text(''.join(f'{sha(path)}  {path.relative_to(OUT)}\n' for path in paths))
  status('complete',output=str(OUT),selected_iteration=selection['selected']['iteration'],
         tested_checkpoints=count,goal_performance_requires_review=True)


if __name__=='__main__':
  try:main()
  except BaseException as exc:
    status('failed',error=f'{type(exc).__name__}: {exc}')
    raise
