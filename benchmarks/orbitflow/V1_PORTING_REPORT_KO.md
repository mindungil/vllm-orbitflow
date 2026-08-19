# OrbitFlow를 vLLM V1 엔진에 포팅한 방법과 검증 상태

## 1. 이 문서가 답하는 질문

이 문서는 한 가지 질문만 다룬다.

> OrbitFlow의 시스템 기여를 vLLM V1의 실제 실행 경로에 어떻게 옮겼고,
> 어떤 대안을 검토했으며, 현재 어디까지 검증했는가?

성능 우위, 논문 전체 실험 재현, baseline 순위는 이 문서의 범위가 아니다.
그 항목들은 Stage 1 실험 보고서에서 별도로 다룬다.

대상 저장소와 기준점은 다음과 같다.

| 항목 | 값 |
| --- | --- |
| 저장소 | `https://github.com/mindungil/vllm-orbitflow` |
| upstream 기준 | vLLM `v0.25.1`, `752a3a504485790a2e8491cacbb35c137339ad34` |
| Stage 1 branch | `orbitflow-v1-stage1-faithful` |
| 이 문서가 감사한 구현 | Stage 1 최종 freeze commit; 결과 manifest에 전체 hash 기록 |
| 주 검증 GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition 4장 |
| 검증 driver/CUDA | NVIDIA `580.173.02`, CUDA `13.0` |

## 2. 결론과 정확한 완료 상태

OrbitFlow의 핵심 메커니즘은 V1에 포팅됐다. 구현은 별도 simulator가 아니라
V1 scheduler, KV allocator/coordinator, model runner, attention-layer hook,
EngineCore output 경로를 실제로 통과한다.

포팅된 범위는 다음과 같다.

- request별 GPU resident layer 집합과 prefetch distance 선택
- 공유 GPU KV budget을 포함한 SLO-aware planning
- runtime compute/transfer profile feedback과 비동기 re-planning
- 새 요청 admission deferral과 migration 중 KV-preserving hold
- demotion deposit과 promotion restore를 포함한 live migration
- layer-wise H2D/D2H overlap과 단일 staging pool 재사용
- 실제 output FIFO backlog를 planner slack으로 사용하는 Token Deposit
- 실행 중 victim의 full-KV deposit, GPU block 반환, 무재계산 resume
- generation 완료 시 Token Deposit 잔여 FIFO의 final burst
- TP rank 전체의 migration 완료 확인
- bounded pinned-CPU backing과 선택적 NVMe spill/reload

메커니즘 구현은 완료됐으며, 최종 Stage 1 포팅 판정에는 동일 freeze commit의
TP=1/2/4 byte/hash 및 실제 pause-transaction gate와 전체 회귀가 필요하다.

논문 전체 실험 matrix의 완료 여부는 이 포팅 완료 판정과 별개다.

## 3. 논문 메커니즘을 V1에 매핑한 방식

| OrbitFlow 메커니즘 | V1 구현 위치 | 포팅 방식 |
| --- | --- | --- |
| Request-wise layer residence | `vllm/v1/orbitflow/planner.py`, `scheduler.py` | request마다 resident layer tuple을 선택하고 scheduler placement로 전달 |
| Request-wise prefetch distance | `planner.py`, `runtime.py` | request별 distance를 metadata에 넣고 layer pipeline이 load 시점을 계산 |
| Runtime re-planning | `controller.py`, `scheduler.py` | batch/profile/window 변화를 감지하고 새 placement epoch 생성 |
| One-step-ahead planning | `controller.py` | steady-state solve를 별도 CPU thread에 제출하고 다음 scheduler step에서 소비 |
| PAUSE/RESUME | `scheduler.py`, `vllm/v1/core/sched/scheduler.py` | 실행 중 victim의 전체 KV를 CPU에 저장하고 GPU block을 반환한 뒤 새 block에 복원해 재계산 없이 재개 |
| Live residence migration | `scheduler.py`, `kv_cache_coordinator.py`, `layer_store.py` | demotion deposit, allocator rebind, promotion force-load를 단계적으로 수행 |
| Layer-wise transfer overlap | `runtime.py`, `layer_store.py`, connector layer hook | H2D를 앞 layer에서 시작하고 소비 layer 직전에 CUDA event 대기 |
| Token Deposit | `token_deposit.py`, `vllm/v1/engine/core.py` | 생성 output을 EngineCore FIFO에서 pacing하고 실제 queue depth를 planner에 반환하며 generation 종료 시 잔여 FIFO를 한 번에 방출 |
| Shared GPU KV budget | `planner.py`, `kv_cache_utils.py`, `scheduler.py` | 논리 budget과 실제 V1 block-pool capacity를 모두 검사 |
| TP coordination | `metadata.py`, connector worker/scheduler | 모든 rank의 deposit 완료가 합쳐진 뒤 scheduler migration 상태 전이 |
| CPU/NVMe tier | `layer_store.py` | pinned arena를 durable backing으로 사용하고 부족하면 LRU NVMe spill/reload |

## 4. V1 내부에서 바꾼 부분

### 4.1 새 OrbitFlow 계층

`vllm/v1/orbitflow/` 아래에 policy와 runtime을 분리해 추가했다.

| 파일 | 책임 |
| --- | --- |
| `types.py` | request profile, placement, configuration, replan reason |
| `config.py` | connector extra configuration 해석과 활성화 판정 |
| `planner.py` | request-wise/uniform 후보 생성과 solver-independent planning lifecycle |
| `solver.py` | solver 입력/결과 계약, backend 선택과 fallback 정책 |
| `solver_backends.py` | Gurobi/HiGHS/search 구현 |
| `controller.py` | epoch, trigger, validity window, async solve lifecycle과 trace |
| `scheduler.py` | V1 request 상태를 profile로 변환하고 placement/migration state 관리 |
| `allocator.py` | production path와 분리된 block-allocation 모델/test helper |
| `block_manager.py` | 단일 staging pool의 physical block 재사용과 request 간 alias 방지 |
| `runtime.py` | request별 layer prefetch, wait, save action 생성 |
| `layer_store.py` | H2D/D2H, pinned backing, NVMe, byte validation, transfer lifetime |
| `profiler.py` | CUDA event 기반 compute/H2D/D2H 측정 |
| `metadata.py` | scheduler-worker metadata와 TP rank 결과 병합 |
| `token_deposit.py` | output pacing FIFO, backlog, finish/abort semantics |

`OrbitFlowConnector`는 이 계층을 V1의 scheduler side와 worker side에 연결한다.
production block allocation은 이 helper가 아니라
`vllm/v1/orbitflow/coordinator.py`의 `OrbitFlowKVCacheCoordinator`와 V1
`BlockPool`이 수행한다. V1 core에는 OrbitFlow 정책을 넣지 않고, connector가
선택하는 KV group layout/coordinator와 live reconfiguration을 실행하는 일반
extension point만 추가했다.

### 4.2 KV layout과 allocator

수정 파일:

- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/orbitflow/coordinator.py`

앞의 네 core 파일은 custom group/coordinator factory와 group 재배치라는 일반
계약만 가진다. 레이어별 residence, 단일 staging partition 계산, 실제
staging allocator는 OrbitFlow 모듈에 남긴다. 따라서 일반 V1 경로는 custom
coordinator가 없으면 기존 coordinator를 그대로 사용한다.

일반 V1 KV group은 모든 attention layer가 같은 request block ownership을
공유한다. OrbitFlow는 request A의 layer 0은 resident이고 layer 1은 offloaded인
동안 request B가 다른 layer 집합을 가질 수 있어야 한다. 이를 위해 attention
layer별 HMA KV group을 만들고 다음 두 종류의 block을 함께 관리한다.

- resident layer: V1 shared block pool에서 받은 영구 physical block
- offloaded layer: 단일 staging pool이 제공하는 재사용 가능 virtual block

durable KV는 CPU arena에 있고 staging block은 현재 layer compute를 위한
일시적인 GPU window다. 같은 staging physical ID는 서로 다른 layer에서
재사용할 수 있지만 같은 layer의 동시 request끼리는 겹칠 수 없다.

allocator는 세 수준에서 용량을 검사한다.

1. planner의 byte budget
2. resident/staging partition의 block capacity
3. migration 직전 V1 block pool의 실제 free-block 수

세 번째 검사는 `724f0eefa`에서 추가됐다. 논리 resident budget이 맞더라도
V1 cache/allocator가 보는 순간 free-block 수와 차이가 날 수 있기 때문이다.
들어가지 않는 promotion은 실패시키거나 부분 적용하지 않고 ready queue에 남겨
다음 scheduler step에서 다시 시도한다.

### 4.3 Core scheduler 통합

수정 파일: `vllm/v1/core/sched/scheduler.py`

매 scheduler iteration 시작 시 connector가 현재 request 집합으로 placement를
준비한다. core scheduler는 그 결과를 사용해 다음을 수행한다.

- paused/admission-deferred request를 이번 execution batch에서 제외
- ready migration을 실제 block-pool 여유와 함께 원자적으로 적용
- migration으로 바뀐 block ID를 scheduler와 worker metadata에 동기화
- 같은 step의 fresh-block zeroing이 promotion restore를 덮지 않도록 제외
- 실행 중 pause victim의 전체 KV 저장 완료 후 GPU block을 모두 반환
- CPU-paused Request의 토큰 위치를 유지하고 새 block에 복원해 무재계산 재개
- 완료 request의 placement, migration, staging 상태 정리

PAUSE는 vLLM의 preemption과 동일하지 않다. preemption/recompute는 KV를
해제하고 나중에 다시 계산할 수 있지만 OrbitFlow PAUSE는 KV 전체를 CPU에 먼저
확정 저장한 뒤 physical GPU ownership을 반환한다. Request와
`num_computed_tokens`는 유지하며, 재입장 때 새 block table에 CPU KV를 복원한 뒤
다음 토큰부터 이어간다. 저장·복원 중인 transaction만 보호하고 일반 실행 요청은
solver가 pause victim으로 선택할 수 있다.

### 4.4 Layer-wise data path

수정/신규 파일:

- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/orbitflow_connector.py`
- `vllm/model_executor/layers/attention/attention.py`
- `vllm/model_executor/layers/attention/kv_transfer_utils.py`
- `vllm/v1/orbitflow/runtime.py`
- `vllm/v1/orbitflow/layer_store.py`
- `vllm/v1/worker/gpu/model_runner.py`

worker는 request별 distance에 따라 각 layer의 load/store action을 만든다.
V1 connector base에 `load_before_kv_update` hook을 추가하고 attention의
`unified_kv_cache_update()` 직전에 호출한다. 이는 current-token KV write보다
먼저 completed prefix를 복구해야 하는 correctness barrier다.

1. 미래 소비 layer의 H2D를 transfer stream에 제출
2. 해당 attention layer가 KV를 읽거나 쓰기 직전에 CUDA event 대기
3. layer compute 이후 새로 dirty해진 block range를 D2H 저장
4. live demotion이면 전체 valid prefix가 durable backing에 들어간 뒤 완료 ack

연속 block은 run으로 합치고 한 layer의 여러 run은
`ops.swap_blocks_batch`로 한 번에 제출한다. CUDA backend가 지원하면
`cuMemcpyBatchAsync`를 사용하며, 지원하지 않는 layout은 안전한 copy fallback을
사용한다.

H2D validation은 current forward가 갱신할 dirty tail을 비교 대상에서 제외한다.
그 tail은 layer-local D2H 이후 검증한다. compiled/eager 실행에서 KV write의
정확한 Python callback 시점이 달라도 false mismatch를 만들지 않기 위해서다.

### 4.5 Migration protocol

residence swap은 한 번에 block table을 바꾸지 않는다.

1. 현재 resident 집합에서 빠질 layer를 계산
2. demotion layer의 full valid KV를 CPU에 deposit
3. 모든 worker와 TP rank의 deposit completion 확인
4. V1 coordinator가 선택된 모든 demotion block을 먼저 반환
5. 실제 free-block 범위에서 promotion block 할당
6. scheduler/worker block table을 target residence로 동기화
7. promotion layer를 새 block에 force-load
8. compute stream이 restore event를 기다린 뒤 실행

swap에 demotion과 promotion이 함께 있으면 두 scheduler phase로 나눈다.
demotion이 capacity를 풀기 전에 promotion이 먼저 block을 요구하는 transient
OOM을 피하기 위해서다. request가 paused/deferred 상태면 새 promotion도
release하지 않는다.

### 4.6 Token Deposit

초기 호환 필드인 synthetic `orbitflow_deposit_ms`만으로는 논문과 같은 semantics가
아니다. 최종 포트는 `EngineCore`의 실제 output 경로에 FIFO를 넣었다.
`EngineCore`는 일반 `OutputPacingPolicy`만 호출하고, FIFO와 TBT 해석은
connector가 생성한 `OrbitFlowTokenDeposit`이 구현한다.

- request별 TBT SLO와 ratio로 release cadence 계산
- frontend 전송보다 generation이 앞서갈 수 있도록 output buffering
- 실제 queued-token count를 connector scheduler로 전달
- planner는 `queued_tokens × effective TBT SLO`를 slack으로 사용
- generation 완료 시 남은 buffered output을 FIFO 순서로 한 번에 방출
- 마지막 buffered output 뒤에 finish를 전달
- abort 시 pending output과 backlog를 함께 제거
- sync/async frontend가 동일한 EngineCore 경로 사용

이는 cadence control이지 hard real-time deadline 보장이 아니다. OS timer,
IPC, scheduler jitter 때문에 개별 interval tail은 목표를 넘을 수 있다.
또한 현재 구현은 generation이 끝난 뒤에도 buffered output을 같은 cadence로
내보낸다. 원 논문은 이 시점에 잔여 deposit을 한 번에 방출하므로 Stage 1에서는
FIFO/finish ordering을 보존하는 final-burst 경로가 추가로 필요하다.

### 4.7 Runtime profiling과 비동기 planning

CUDA event로 layer compute와 H2D/D2H 시간을 측정하고 TP rank 결과를
aggregate한다. scheduler는 EWMA profile을 다음 placement epoch에 사용한다.

초기 placement나 안전한 이전 placement가 없는 recovery는 synchronous일 수
있다. steady state에서는 다음 step의 KV growth를 포함한 profile을 background
CPU thread에 제출하고, 다음 scheduler step에서 compatible한 결과만 소비한다.
request topology나 epoch가 달라진 결과는 stale로 폐기한다.

planner timeout은 개별 후보나 backend마다 새로 시작하지 않고 한 번의 end-to-end
deadline을 사용한다. solver는 OrbitFlow 내부 `SolverBackend` 계약으로 planner와
분리했다. 기본값인 `gurobi`는 Gurobi만 실행하며 설치·라이선스 문제가 있으면 즉시
명확하게 실패한다. fallback을 원하는 경우에만 `auto`를 선택하고, 이때 순서는
Gurobi, HiGHS, bounded search다. 따라서 운영자가 요청하지 않은 solver 전환으로
성능이나 실험 의미가 조용히 바뀌지 않는다.

Stage 1 publication campaign도 `gurobi` backend와 1,500 ms shared deadline을
명시적으로 고정한다. auditor는 Gurobi가 optimal solve 또는 MILP infeasibility를
증명한 뒤 적용되는 final-request liveness fallback만 승인하며 다른 backend 실행을
거부한다. 이 campaign은 100 ms hard-deadline 재현을 주장하지 않는다.

## 5. 다른 선택지와 채택하지 않은 이유

| 선택지 | 채택 여부 | 판단 |
| --- | --- | --- |
| core extension 없이 out-of-tree KV connector만 구현 | 채택하지 않음 | request-wise per-group block ownership, pre-KV-update barrier, migration block-table 교체에는 V1의 일반 hook이 필요 |
| V1 generic offload job tracker 재사용 | 채택하지 않음 | generic 경로는 group 간 block ID uniqueness를 가정하지만 OrbitFlow는 staging ID를 layer 간 의도적으로 재사용 |
| 전용 attention kernel 작성 | 채택하지 않음 | V1 attention 앞뒤 hook과 CUDA event로 correctness와 overlap을 구현할 수 있어 kernel fork 비용을 피함 |
| PAUSE 시 KV 해제 후 recompute | 채택하지 않음 | 논문의 non-destructive PAUSE/RESUME semantics를 깨고 recomputation cost를 숨김 |
| 모든 request에 같은 residence/distance | ablation으로만 유지 | 구현은 단순하지만 OrbitFlow 핵심인 request-wise 선택을 제거하므로 `uniform` 비교 정책으로만 제공 |
| 항상 synchronous planning | 초기/recovery에만 허용 | scheduler critical path를 solver latency로 막으므로 steady state는 one-step-ahead async |
| synthetic Token Deposit slack | 호환 fallback으로만 유지 | 실제 generation-delivery backlog와 일치하지 않아 EngineCore FIFO를 canonical 경로로 선택 |
| promotion을 planner budget만으로 허용 | 채택하지 않음 | 실제 V1 block pool의 cache/free 상태와 순간적으로 다를 수 있어 allocator 직전 재검증 추가 |
| migration swap을 한 step에 적용 | 채택하지 않음 | demotion 반환 전 promotion 할당이 transient OOM과 restore race를 만들 수 있어 phased protocol 사용 |
| prefix-cache hit로 offloaded KV 표현 | 채택하지 않음 | active-request KV와 completed-prefix reuse의 semantics가 다르고 ownership을 이중 계산할 위험이 있음 |

## 6. 포팅 중 발견한 주요 결함과 수정

| 결함 | 원인 | 수정 |
| --- | --- | --- |
| v0.25.1 coordinator/allocation API 불일치 | 초기 코드와 exact tag API 차이 | constructor, group, allocation 호출을 pinned base에 맞춤 |
| migration restore가 zero-init에 덮임 | 새 block zeroing과 force-load stream race | migrated promotion block을 zeroing 제외 집합에 추가 |
| TP state가 한 rank 완료 후 전이 | rank completion을 개별 event로 취급 | metadata merge 후 전체 rank ack에서만 ready 전이 |
| backing arena 조기 해제 | promotion H2D 완료 전에 CPU backing release | force-load completion 이후 해제 |
| topology 변경과 pending D2H race | arena resize/release가 transfer stream과 겹침 | topology 변경 경계에서만 stream fence |
| pressure livelock | CPU-paused request까지 실행 후보로 반복 선택 | 실제 sequence slot만 계획하고 저장·복원 transaction을 직렬화 |
| all-paused 무한 replan | 한 request도 capacity에 못 들어가지만 계속 pause 반환 | single-request feasibility 검사와 fail-fast |
| no-PAUSE planner가 timeout을 반복 초과 | 내부 probe마다 timeout clock 재설정 | 전체 solve에 하나의 deadline 적용 |
| 논리 capacity는 맞지만 promotion OOM | planner accounting과 실제 block-pool free 수 차이 | promotion release 시 resident gate, 적용 직전 actual-free gate 추가 |
| generic connector가 OrbitFlow hook으로 오검출 | proxy/mock의 동적 attribute | connector class capability를 명시적으로 검사 |
| run마다 개별 copy submission | Python/driver submission overhead | contiguous run coalescing과 layer별 batched DMA |

## 7. 직접적인 검증 증거

### 7.1 Unit 및 regression 범위

`tests/v1/orbitflow/`는 다음을 직접 검사한다.

- staging reuse, request alias 방지, resident/staging capacity
- coordinator allocation과 migration ordering
- H2D/D2H dirty range, full deposit, backing lifetime, NVMe, batched DMA
- request-wise/uniform constraint, SLO, growth window, timeout/fallback
- PAUSE protection, held promotion, actual block-pool promotion gate
- async submit/consume/stale/error/shutdown
- Token Deposit pacing, backlog, finish, speculative chunk, abort
- TP metadata aggregation과 migrated block-table 갱신
- dynamic arrival/trace workload 생성

핵심 회귀는 V1 scheduler, KV cache utils, single-type KV manager까지 포함한다.
최신 promotion gate 추가 후 planner/coordinator 관련 54개 테스트와 Ruff가
통과했다. 최종 freeze 전에는 전체 OrbitFlow 및 core regression을 같은 HEAD에서
다시 실행한다.

### 7.2 실제 GPU에서 이미 확인한 범위

- Llama-3.1-8B에서 forced H2D/D2H byte validation
- Qwen2.5-7B의 다른 layer/KV-head geometry에서 byte validation
- TP=1/2/4 dynamic-arrival stock control과 validated OrbitFlow
- TP rank 전체의 demotion deposit 및 promotion force-load
- PAUSE 후 preserved-KV RESUME와 live migration
- pinned CPU 부족 시 NVMe spill/reload
- 실제 EngineCore Token Deposit backlog와 token-level cadence
- asynchronous dynamic arrival 중 stale-plan 폐기와 stock-comparable output hash
- Llama-3.1-70B TP=2/4 correctness gate

비동기 dynamic smoke에서는 arrival 중 plan이 stale이 되어 폐기됐고 모든 request가
완료됐으며 output hash가 stock control과 일치했다. planner trace는 submit, solve,
consume/wait, stale, error를 분리해 기록한다.

이전 TP=1/2/4 correctness trace에는 각각 14/14/26개의
`PROFILE_MISMATCH` reason과 4/5/3개의 stale-plan 폐기가 기록됐다. 즉
profile-mismatch trigger와 stale rejection은 실제 GPU에서 발생했다. 아래의
재검증 항목은 이 메커니즘을 새로 구현한다는 뜻이 아니라, 최신 capacity 수정과
동일한 HEAD에서 byte/hash evidence를 다시 고정한다는 뜻이다.

### 7.3 현재 HEAD에서 다시 확인해야 하는 것

아래는 구현 누락이 아니라 최종 수정 이후의 evidence freshness 문제다.

1. `724f0eefa`에서 TP=1/2/4 stock/validated correctness 재실행
2. 동일 HEAD에서 dynamic arrival와 profile-mismatch async transition 재실행
3. promotion actual-free gate를 통과하는 full-system long-context 완료
4. 전체 OrbitFlow/core regression, Ruff, `git diff --check`
5. 최신 planner trace의 solve, wait, stale, submit-to-terminal 분포 확정

현재 component long-context 캠페인이 세 번째 항목을 수행 중이다. 이 run은
`validate_transfers=false`이므로 liveness/allocator 통합 증거이며 byte-validation
대체물이 아니다. 완료 result와 planner trace가 모두 생성된 run만 증거로
인정한다.

## 8. 의도적으로 지원하지 않는 조합

현재 포트는 시작 시 다음 조합을 명시적으로 거부한다. 정본은
`docs/features/orbitflow_v1.md`이며, 이 절은 그 내용을 따른다.

- pipeline parallelism
- prefix caching
- Token Deposit과 data parallel size가 1보다 큰 조합
- full/dense attention이 아닌 layer
- target KV만 사용하는 `ngram`/`ngram_gpu` 이외의 speculative decoding.
  EAGLE, MTP, `draft_model` 같은 model-based proposer는 draft KV layer의
  placement semantics가 정의되기 전까지 비활성이다.

다음 두 항목은 이전 판에서 거부 목록에 있었으나 현재는 지원한다.

- layer 간 KV page size가 다른 모델. 공유 physical block stride로 packing한다.
- vLLM async scheduling. migration은 async 경계에서 fence되며, OrbitFlow의
  CPU planner는 여전히 one-step-ahead background thread에서 동작한다.
  layer-wise asynchronous operation은 full CUDA graph에 capture할 수 없어
  piecewise CUDA graph mode를 요구한다.

NVMe는 capacity tier다. pinned DRAM과 같은 latency tier라고 주장하지 않는다.
Token Deposit도 hard deadline scheduler가 아니다.

이 제약들은 숨은 fallback이 아니라 config validation으로 fail-fast한다. 지원
범위를 넓히는 작업은 Stage 2 대상이며 Stage 1 포팅의 의미를 소급 변경하지 않는다.

## 9. 핵심 변경 이력

| Commit | 포팅에 직접 관련된 내용 |
| --- | --- |
| `b808d1a9f` | V1 connector, planner, scheduler, runtime의 기본 포트 |
| `6a62f7618` | CPU/NVMe tier와 planner 완성 |
| `e4fd166ef` | TP migration 수정 |
| `d49f9535b` | live migration과 full-system validation 강화 |
| `1fdb9091b` | decode transfer 및 planning 최적화 |
| `c191a5985`, `94e184bba` | exact v0.25.1 coordinator/allocation API 적응 |
| `84462bf65` | migration restore와 zeroing race 수정 |
| `d7405245e`, `b0700a0bd` | pressure liveness, physical/NVMe capacity 강화 |
| `c19a4accc` | EngineCore real Token Deposit 완성 |
| `77486937a` | layer별 batched DMA |
| `51aff0de3` | one-step-ahead asynchronous planning |
| `3ad417bfb` | dynamic-arrival stale-plan GPU 검증 |
| `08f27be1e` | solver/transfer/deposit/shutdown failure injection |
| `6778db6b7`, `85c18028f` | bounded search와 end-to-end planner deadline |
| `d1964664a`, `724f0eefa` | resident 및 actual V1 block-pool promotion gate |

## 10. 최종 판정 기준

다음 조건을 모두 만족하면 포팅 자체를 최종 검증 완료로 판정한다.

- 논문의 핵심 메커니즘이 simulator가 아닌 V1 실제 경로에 연결됨
- in-flight victim의 KV를 CPU에 보존하고 resident GPU block을 반환한 뒤
  recomputation 없이 RESUME함
- Token Deposit이 실제 output/backlog 경로를 사용하고 generation 종료 시
  논문과 같은 final burst를 수행함
- TP=1/2/4에서 rank coordination과 output correctness가 확인됨
- dynamic arrival, completion, profile mismatch 중 stale plan이 적용되지 않음
- planner overhead가 scheduler wait를 포함해 기록됨
- 최신 HEAD에서 unit/core regression과 full-system GPU gate가 통과함
- 지원하지 않는 기능과 V1-specific 제약이 명시적으로 공개됨

요청별 배치, transfer/migration, runtime feedback, output FIFO와 명시적 제약은
구현됐다. 논문 동등 Pause/Resume, Token Deposit final burst, 최종 solver,
최신-HEAD byte/hash refresh와 profile-mismatch 전환 증거는 아직 남아 있다.
이 gate를 통과한 뒤 문서의 상태 문구와 commit을 freeze하면,
“OrbitFlow의 기여를 현실적인 제약 아래 vLLM V1에 완전히 포팅하고 검증했다”는
주장은 방어 가능하다.

그 주장은 원 논문의 절대 수치 복제, 모든 GPU에서의 성능 우위, 또는 지원하지
않는 V1 기능까지 포함하는 무제약 구현을 뜻하지 않는다.
