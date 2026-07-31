# OrbitFlow의 vLLM V1 포팅: 구현, 검증, 실험과 현재 판단

## 1. 문서의 목적과 기준 시점

이 문서는 OrbitFlow를 최신 vLLM V1 엔진에 이식하면서 지금까지 수행한 구현,
설계 판단, 오류 수정, 기능 검증, 실험 설계, 관찰 결과와 남은 한계를 하나로
정리한 통합 문서다. 구현 완료와 실험 완료를 구분하며, 성능이 좋았던 결과만
선택하지 않는다.

기준 시점은 2026년 7월 30일이며 저장소 상태는 다음과 같다.

| 항목 | 기준 |
| --- | --- |
| 저장소 | `https://github.com/mindungil/vllm-orbitflow` |
| 브랜치 | `orbitflow-v1-stage1-faithful` |
| 문서 작성 전 HEAD | `c915a78c26cb6672e82b402795213b2719c1fb07` |
| upstream 기준 | vLLM `v0.25.1`, `752a3a504485790a2e8491cacbb35c137339ad34` |
| 주 GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition 4장, 장당 97,887 MiB |
| 현재 드라이버/CUDA | NVIDIA `580.173.02`, CUDA `13.0` |
| 주 모델 | Llama 3.1 8B Instruct 및 Llama 3.1 70B Instruct |
| 추가 구조 검증 모델 | Qwen2.5 7B Instruct |

현재 단계의 목적은 원 논문의 절대 성능 수치를 그대로 복제하는 것이 아니다.
다른 GPU 아키텍처와 다른 엔진 세대에서 OrbitFlow의 핵심 시스템 기여를 보존해
합리적으로 이식했는지를 판단하는 것이다.

따라서 이 문서가 지지하려는 최종 표현은 다음과 같다.

> OrbitFlow의 요청별·레이어별 KV 배치, 실행 중 KV 이동, 동적 재계획,
> 재계산 없는 Pause–Resume, 실제 출력 backlog를 사용하는 Token Deposit을
> vLLM V1의 실제 실행 경로에 이식했다. 핵심 기능의 타당성은 폭넓게 확인했으나,
> compact acceptance 실험이 모두 끝나기 전까지 최종 Stage 1 완료나 원 논문 전체
> 재현을 주장하지 않는다.

## 2. 무엇을 재현하려 했는가

OrbitFlow의 차별점은 단순한 CPU KV 오프로딩 하나가 아니라 다음 구성요소의
폐루프 결합에 있다.

1. 요청마다 GPU에 남길 KV 레이어와 미리 가져올 거리를 다르게 결정한다.
2. 공유 GPU KV 용량과 요청별 지연 목표를 함께 고려한다.
3. 실제 계산·전송 시간과 요청 집합이 바뀌면 배치를 다시 계산한다.
4. overload에서 실행 중 요청을 멈추더라도 KV를 버리지 않고 CPU에 보존한 뒤
   GPU 블록을 반환하고, 나중에 재계산 없이 재개한다.
5. 이미 생성됐지만 아직 사용자에게 전달되지 않은 토큰을 실제 시간적 여유로
   사용한다.

레이어 단위 복사, CPU 오프로딩 또는 출력 지연을 각각 구현했다는 사실만으로는
OrbitFlow의 기여를 재현했다고 보기 어렵다. 위 구성요소가 실제 V1 스케줄링,
물리 KV 블록, attention 실행과 출력 경로에 함께 연결되어야 한다.

## 3. 원본과 현재 구현이 동일한 범위

현재 포트는 다음 의미론을 원본 OrbitFlow와 같은 목표로 구현한다.

| 원본의 핵심 메커니즘 | 현재 V1 포트의 상태 |
| --- | --- |
| 요청별 GPU 상주 레이어 선택 | 구현 및 기능 검증 |
| 요청별 prefetch 거리 선택 | 구현 및 uniform 대비 반복 실험 수행 |
| 공유 GPU KV budget | 계획 단계와 실제 물리 블록 단계에서 검사 |
| SLO-aware 배치 | 모델·TP별 측정 프로파일을 이용해 구현 |
| 실행 중 profile feedback | 실제 계산·전송 측정을 다음 배치에 반영 |
| 동적 arrival에 따른 재계획 | 구현 및 seeded 동적 도착 검증 |
| 레이어별 H2D/D2H와 계산 중첩 | 구현, 실제 전송 및 byte 검증 |
| live residence migration | 저장·반환·할당·복원 순서로 구현 |
| in-flight Pause–Resume | 전체 KV deposit, 물리 블록 반환, 무재계산 resume 구현 |
| Token Deposit | 실제 출력 FIFO와 backlog feedback 구현 |
| generation 종료 시 final burst | FIFO와 finish 순서를 보존해 구현 |
| TP rank 간 완료 확인 | TP 2/4에서 전체 rank 확인 후 상태 전이 |

동일하다고 말하는 대상은 핵심 정책과 실행 의미론이다. 원본 prototype의 내부 코드,
엔진 API, 스케줄링 시점 또는 자료구조를 그대로 복사한 것은 아니다.

## 4. 원본과 아직 같지 않거나 직접 비교할 수 없는 범위

### 4.1 엔진 구조가 다르다

원본은 당시 vLLM 실행 구조를 전제로 한다. 현재 포트는 V1의 공용 블록 풀,
매 iteration 스케줄링, scheduler–worker 메타데이터 교환, 컴파일된 실행 경로와
실제 출력 전달 경로에 맞춰 다시 설계했다. 따라서 코드 구조의 동일성을 주장하지
않는다.

### 4.2 하드웨어가 다르다

현재 주 환경은 RTX PRO 6000 Blackwell이며 원 논문과 GPU 세대, 메모리 용량,
연산 성능, PCIe 특성이 다르다. 절대 처리량과 지연이 같을 수 없으므로 모델과 TP별
resident 성능을 다시 측정해 SLO 프로파일을 만들었다.

### 4.3 모든 논문 실험을 반복하지 않는다

초기에는 논문의 전체 baseline, context, batch, burstiness, TP와 70B 조합을 넓게
반복하는 466-run 수준의 계획을 만들었다. 그러나 현재 목적은 논문 작성이나 원 논문
수치의 완전 복제가 아니라 V1 포팅의 합리성을 판단하는 것이다. 이에 따라 이미
확인된 calibration과 correctness 증거를 재사용하고, 핵심 정책·구성요소·TP·70B
대표점만 새로 수행하는 116-run compact acceptance로 범위를 줄였다.

### 4.4 지원 범위에 명시적인 제한이 있다

- dense full-attention decoder를 대상으로 한다.
- V1 prefix caching과 동시에 사용하지 않는다.
- pipeline parallelism과 speculative decoding은 현재 지원하지 않는다.
- Token Deposit과 data parallel size 1 초과 조합은 지원하지 않는다.
- NVMe는 용량 확장 계층이며 pinned CPU 메모리와 같은 성능을 가정하지 않는다.
- Token Deposit은 cadence control이지 hard real-time deadline 보장이 아니다.

이 제한들은 숨겨진 실패가 아니라 현재 포트의 명시적 계약이다.

## 5. 요청별·레이어별 KV 배치를 V1에 옮긴 방법

### 5.1 기본 V1과 필요한 표현의 차이

기본 V1은 일반적인 full-attention 모델에서 하나의 요청에 속한 여러 레이어가
공통된 형태의 KV 블록 소유 관계를 사용하는 데 적합하다. OrbitFlow에는 다음과
같은 상태가 필요하다.

> 요청 A는 일부 레이어의 KV를 GPU에 두고 나머지를 CPU에 둔다.
>
> 요청 B는 요청 A와 다른 레이어 조합을 GPU에 둔다.

따라서 요청 단위의 단일 배치만으로는 OrbitFlow 상태를 표현할 수 없다.

### 5.2 현재 포트의 배치 방식

요청의 각 attention 레이어를 다음 두 형태로 나눈다.

- GPU 상주 레이어는 요청이 소유한 물리 GPU KV 블록을 계속 사용한다.
- CPU 오프로딩 레이어는 CPU에 durable KV를 보존하고, 계산할 때만 staging GPU
  영역으로 가져온다.

staging 영역은 앞으로 사용할 몇 개 레이어만 담으며 시간차를 두고 재사용된다.
서로 다른 레이어는 같은 물리 staging 번호를 재사용할 수 있지만, 같은 레이어에서
동시에 실행되는 서로 다른 요청의 영역은 겹치지 않도록 분리한다.

배치 판단에는 다음 정보가 들어간다.

- 요청별 현재 KV 크기와 향후 토큰 증가량
- 레이어 계산 시간과 CPU–GPU 전송 시간
- 전체 GPU KV 용량과 CPU 저장 용량
- 요청별 TBT/TPOT 목표
- 아직 전달되지 않은 출력 토큰 수
- 현재 배치를 유지할 수 있는 decode 단계 수

가능한 모든 레이어 조합을 무제한 탐색하지는 않는다. 주기적인 오프로딩 패턴과
prefetch 거리 후보를 만들고, 그중 요청마다 하나를 선택한다. 이는 원 논문의 정책
의미를 유지하면서 솔버 탐색 크기를 제한하기 위한 선택이다.

### 5.3 논리 budget과 물리 블록의 이중 검사

솔버가 byte 단위 예산에 맞는 배치를 만들더라도 실제 적용 시점의 V1 블록 풀은
다를 수 있다. 그래서 다음 세 수준을 확인한다.

1. 솔버의 전체 byte budget
2. resident 영역과 staging 영역의 block capacity
3. migration 적용 직전 V1 블록 풀의 실제 free-block 수

실제 블록이 부족하면 일부 promotion만 적용하지 않는다. 기존의 일관된 상태를
유지하거나 다음 scheduler step에서 다시 시도한다.

## 6. 실행 중 KV 이동과 계산·전송 중첩

### 6.1 레이어 실행 순서

CPU에 보관된 KV는 다음과 같이 사용한다.

1. 목표 레이어보다 몇 레이어 앞에서 H2D 전송을 별도 GPU 전송 흐름에 제출한다.
2. 앞선 레이어들의 GPU 계산과 전송을 동시에 진행한다.
3. 목표 attention 레이어가 기존 KV를 읽거나 현재 토큰 KV를 쓰기 직전에 전송
   완료 신호를 확인한다.
4. 기존 KV가 준비된 뒤 attention 계산과 현재 토큰 KV 기록을 수행한다.
5. 새로 변경된 유효 범위를 CPU 원본에 D2H로 반영한다.
6. 사용이 끝난 staging 영역을 이후 레이어가 재사용한다.

복원 완료 전에 현재 토큰의 KV를 쓰면 이전 KV와 새 KV가 덮일 수 있다. 따라서
전송 완료 확인은 단순 성능 최적화가 아니라 correctness barrier다.

### 6.2 전송 제출 비용 절감

KV 블록마다 작은 복사를 반복하지 않도록 연속 블록을 하나의 run으로 합친다.
같은 레이어에 속한 여러 run도 가능한 범위에서 한 번에 제출한다. 최신 CUDA가
지원하면 batched DMA 경로를 사용하고, 지원하지 않는 layout은 안전한 복사
경로로 돌아간다.

CPU backing과 전송 descriptor는 비동기 전송에 적합한 pinned memory를 사용한다.
CPU 용량이 부족하면 오래 사용하지 않은 KV를 NVMe로 spill하고 필요할 때 reload할
수 있다.

### 6.3 live residence migration

실행 중 resident 레이어 구성을 바꿀 때 block table을 즉시 교체하지 않는다.

1. GPU에서 빠질 레이어의 전체 유효 KV를 CPU에 저장한다.
2. 모든 worker와 TP rank의 저장 완료를 확인한다.
3. demotion 레이어의 GPU 블록을 반환한다.
4. 실제 free-block 범위에서 promotion 레이어의 새 블록을 할당한다.
5. CPU KV를 새 GPU 블록에 복원한다.
6. 복원 완료 후 계산을 재개한다.

반환을 먼저 하고 할당을 나중에 하는 이유는, 곧 반환될 블록을 아직 점유한 채 새
블록을 먼저 요구하면서 transient OOM이 발생하는 것을 막기 위해서다.

## 7. 실행 상태에 따른 동적 제어

### 7.1 재계획 trigger

다음 상황에서 현재 배치의 유효성을 다시 평가한다.

- 새 요청 도착 또는 기존 요청 종료
- 현재 배치의 validity window 만료
- 실제 계산·전송 시간이 예측과 크게 달라짐
- 요청별 KV 증가로 기존 용량 또는 SLO 조건이 더 이상 맞지 않음
- 출력 backlog 변화로 요청의 시간적 여유가 달라짐

실제 GPU에서 측정한 레이어 계산과 H2D/D2H 시간을 완화된 누적값으로 다음
배치 판단에 반영한다. 고정된 이론값 하나만 사용하는 방식이 아니다.

### 7.2 one-step-ahead 비동기 planning

steady state에서는 GPU가 현재 배치로 실행하는 동안 CPU가 다음 단계의 배치를
계산한다. 다음 scheduler step에서도 요청 집합과 기준 epoch가 일치할 때만 결과를
적용한다. 그사이에 요청이 들어오거나 종료되어 결과가 낡으면 폐기한다.

초기 배치나 안전한 이전 배치가 없는 복구 상황은 동기 계획이 필요할 수 있다.
하지만 정상 실행에서는 솔버 시간이 매 decode step의 GPU 실행을 직접 막지 않도록
한다.

### 7.3 admission deferral

새 요청을 기존 요청과 함께 안전하게 실행할 배치가 없으면 아직 실행을 시작하지
않은 요청의 입장을 미룬다. 기존 요청이 진행하거나 종료해 여유가 생기면 다시
검토한다.

admission deferral은 Pause–Resume이 아니다. 전자는 아직 실행하지 않은 요청을
대기시키는 것이고, 후자는 이미 실행 중인 요청의 전체 KV를 보존하면서 GPU
메모리를 반환하는 것이다.

## 8. Pause–Resume을 V1에 옮긴 방법

기본 V1의 선점은 KV를 해제하고 필요하면 이전 토큰을 다시 계산할 수 있다.
OrbitFlow Pause는 다음 의미를 갖도록 별도 transaction으로 구현했다.

1. 실행 중 victim 요청을 선택한다.
2. victim의 모든 유효 KV를 CPU에 확정 저장한다.
3. TP를 사용하면 모든 rank의 저장 완료를 확인한다.
4. resident 블록과 staging 소유권을 반환한다.
5. 요청의 계산 위치, 생성 상태와 CPU KV 소유권은 유지한다.
6. 여유가 생기면 새 GPU 블록을 할당한다.
7. CPU KV를 새 블록에 복원한다.
8. 이전 prompt나 decode 구간을 재계산하지 않고 다음 토큰부터 재개한다.

저장 또는 복원 중인 요청은 GPU 실행 batch에 넣지 않는다. 복원 도중 실패하거나
토큰 위치가 바뀌는 등 transaction 일관성을 확인할 수 없으면 실행을 계속하지
않는 fail-closed 방식을 사용한다.

검증에서는 단순한 상태 이름이 아니라 다음 사건의 순서와 수치를 확인했다.

- pause 요청
- full-KV deposit 완료와 예상 전송 byte
- 양수의 물리 GPU 블록 반환
- 새 블록 할당
- computed-token 위치 보존
- 복원 이후 resume
- TP 전체 rank acknowledgement

## 9. Token Deposit을 V1에 옮긴 방법

Token Deposit은 생성과 사용자 전달을 분리한다. 빠르게 생성된 토큰을 요청별
FIFO에 저장하고 설정한 cadence에 맞춰 사용자에게 전달한다.

현재 포트는 이를 가상 slack 값이 아니라 실제 V1 출력 경로에 넣었다.

- 요청별 출력 순서와 전달 간격을 관리한다.
- 아직 전달되지 않은 실제 토큰 수를 planner에 전달한다.
- planner는 queued token 수와 유효 TBT 목표를 시간적 여유로 사용한다.
- generation이 끝나면 남은 FIFO를 순서대로 final burst로 방출한다.
- 마지막 출력 뒤에 finish를 전달한다.
- abort된 요청의 대기 출력과 backlog를 함께 제거한다.
- 동기·비동기 frontend가 같은 핵심 출력 경로를 사용한다.

50 ms 목표의 token trace에서는 평균 ITL 49.80 ms를 얻었지만 p95 52.28 ms,
최대 54.21 ms였고 15개 interval 중 8개가 엄격한 50 ms 선을 넘었다. 따라서
Token Deposit은 평균 cadence를 제어하고 실제 backlog를 제공하지만, OS timer,
IPC와 scheduler jitter까지 제거하는 hard deadline 보장은 아니다.

## 10. 솔버는 어떻게 구현했는가

솔버는 각 요청에 대해 다음을 선택한다.

- GPU에 상주시킬 레이어 패턴
- CPU KV를 몇 레이어 앞에서 가져올지 나타내는 prefetch 거리
- 현재 선택을 몇 decode 단계 동안 유지할지 나타내는 validity window
- 필요할 경우 admission 또는 Pause 대상

목적은 단순히 GPU 상주 레이어 수를 최대화하는 것이 아니다. 공유 GPU 용량,
예측 계산·전송 지연, 요청별 SLO, KV 증가량과 Token Deposit slack을 함께
만족시키는 배치를 찾는다.

Stage 1 publication 경로는 SciPy/HiGHS MILP backend와 전체 solve에 공유되는
1,500 ms deadline을 고정한다. 작은 문제에서는 exhaustive search와 결과를
교차 검증했고, Gurobi를 사용할 수 있는 환경에서는 동일 제약의 결과를 비교할 수
있게 했다. Gurobi 라이선스 유무에 따라 실험 의미가 바뀌지 않도록 HiGHS를 최종
고정 backend로 선택했다.

timeout에서 얻은 불완전한 incumbent를 성공한 최종 해처럼 사용하지 않는다.
정상적인 optimal 결과 또는 infeasibility가 확인된 뒤 적용하는 제한적 liveness
fallback만 결과 감사에서 허용한다. 개별 후보마다 timeout을 새로 시작하지 않고
한 번의 end-to-end deadline을 사용한다.

원 논문의 100 ms hard solver deadline을 재현했다고 주장하지 않는다. 현재
campaign의 1,500 ms는 동일 문제를 안정적으로 풀고 backend/status/overhead를
기록하기 위한 포팅 검증 조건이다.

## 11. 검토한 다른 구현 선택과 판단

| 선택지 | 판단 |
| --- | --- |
| 외부 KV connector만 추가 | 요청별·레이어별 물리 소유권, 복원 barrier와 block-table 교체를 표현할 수 없어 채택하지 않음 |
| PAUSE 시 KV 해제 후 재계산 | 원 논문의 비파괴 Pause 의미를 깨므로 채택하지 않음 |
| 모든 요청에 같은 거리 사용 | 구현은 단순하지만 핵심 요청별 정책이 사라져 uniform ablation으로만 유지 |
| 모든 계획을 동기 실행 | scheduler critical path가 solver를 기다리므로 초기·복구에만 허용 |
| 가상 Token Deposit slack 사용 | 실제 생성·전달 backlog와 다르므로 호환용이 아닌 실제 FIFO를 기준으로 구현 |
| planner byte budget만 믿고 migration 적용 | V1 물리 블록 상태와 어긋날 수 있어 적용 직전 재검사 추가 |
| demotion과 promotion을 한 단계에 적용 | transient OOM과 restore race 위험이 있어 두 단계 transaction 사용 |
| prefix-cache hit로 active offloaded KV 표현 | completed-prefix reuse와 active-request KV의 의미가 달라 이중 계산 위험 때문에 채택하지 않음 |
| 전용 attention kernel 작성 | 기존 V1 실행 전후의 전송 hook과 event로 구현 가능해 별도 kernel fork를 피함 |

## 12. 포팅 과정에서 발견하고 해결한 문제

### 12.1 정확한 v0.25.1 API 불일치

초기 코드는 최신 개발 브랜치와 v0.25.1의 coordinator 및 allocation 방식 차이로
그대로 동작하지 않았다. 포팅 기준을 정확한 v0.25.1 commit에 고정하고 모든
할당·group 처리와 호출 순서를 그 버전에 맞췄다.

### 12.2 복원된 KV가 새 블록 초기화에 덮이는 문제

promotion용 새 블록의 KV를 CPU에서 복원한 뒤, 같은 scheduler step의 일반적인
fresh-block 초기화가 그 값을 덮을 수 있었다. migration으로 복원한 블록은 해당
초기화 대상에서 제외해 해결했다.

### 12.3 TP rank 하나만 끝났는데 migration이 완료되는 문제

rank별 완료 event를 요청 전체의 완료로 취급하던 경로를 수정했다. 모든 TP rank의
acknowledgement를 합친 뒤에만 다음 상태로 전환한다.

### 12.4 비동기 전송 중 CPU backing이 먼저 해제되는 문제

promotion H2D 완료 전에 CPU 저장 공간이 해제될 수 있었다. force-load 완료 이후에
backing을 반환하고 topology 변경 경계에서 필요한 stream fence를 수행하도록 했다.

### 12.5 메모리 압박에서 livelock하는 문제

CPU-paused 요청을 계속 실행 후보로 선택하거나, 요청 하나도 설정 용량에 들어갈 수
없는데 all-paused 결과를 반복하는 문제가 있었다. 실제 sequence slot만 계획하고,
단일 요청 feasibility를 먼저 검사하며, 불가능한 설정은 즉시 오류로 처리했다.

### 12.6 planner timeout이 후보마다 다시 시작되는 문제

후보 탐색마다 timeout clock이 재설정되어 전체 지연이 설정값을 크게 넘을 수 있었다.
전체 solve에 하나의 deadline을 적용하도록 수정했다.

### 12.7 논리 용량은 맞지만 실제 promotion이 OOM인 문제

계획 시점의 byte accounting과 적용 시점의 V1 free block 수가 달랐다. promotion을
내보내기 전 resident capacity를 확인하고, 실제 적용 직전에 block pool을 다시
검사하도록 했다.

### 12.8 전송 제출 overhead

연속 block마다 개별 복사를 제출하던 경로를 연속 run 병합과 레이어별 batched DMA로
바꿨다. pinned descriptor buffer도 재사용하도록 했다.

### 12.9 Pause 재개 실패 시 상태 불일치

복원 할당 또는 detach rollback이 실패했는데 요청이 일반 실행으로 돌아갈 가능성을
막았다. transaction 상태가 불명확하면 실행을 계속하지 않는 fail-closed 규칙을
추가했다.

### 12.10 실험 인프라 문제

동적 workload의 요청 수, 재대기 시 E2E 기준시각, in-progress 결과의 manifest,
suite별 index 충돌, TP=4 teardown 순서, 실패한 planner trace 보존과 dirty-worktree
검사를 수정했다. 환경이 맞지 않거나 결과가 일부만 생성된 경우 성공 결과로
인정하지 않도록 감사 도구를 강화했다.

## 13. 실험 환경 문제와 복구

실험 중 NVIDIA user-space library는 `580.173.02`인데 kernel module이
`580.159.03`인 API mismatch가 발생했다. 구버전 module이 요구한 GSP firmware도
없어 GPU 초기화가 실패했다.

GPU 사용 프로세스가 없는 것을 확인한 뒤 NVIDIA module을 다시 적재했고, kernel과
user-space가 모두 `580.173.02`로 일치하는 것을 확인했다. 이후 네 장의 GPU가
정상적으로 표시되고 메모리 사용 프로세스가 없는 상태에서 실험을 재개했다.

초기의 v0.25.1 예비 결과 일부는 격리된 `580.159.03` user-space/kernel 조합에서
생성됐고, 현재 compact campaign은 일치하는 `580.173.02` 조합에서 생성된다.
서로 다른 드라이버 시점의 절대값을 하나의 반복 집합으로 섞지 않으며, 각 결과의
환경 manifest로 구분한다.

이 문제는 OrbitFlow 로직의 실패가 아니라 서버에 적재된 드라이버 구성요소의 버전
불일치였다. module 제거는 GPU 작업을 중단시킬 수 있으므로 일반적인 공유 서버에서
무조건 실행할 수 있는 복구법은 아니며, 사용 프로세스와 관리 권한을 확인해야 한다.

## 14. 기능 정확성 검증

문서 작성 시점의 HEAD에서 OrbitFlow 전용 unit/regression 전체를 다시 실행한
결과는 **158 passed, 2 skipped**였다. 두 skip은 선택적 환경 의존 경로이며 실패는
없었다. 과거 Stage 1 분리 시점에는 OrbitFlow 93개와 V1 scheduler/KV 관련 선택
회귀 192개가 통과한 기록도 있다. 현재 수치는 테스트가 추가된 이후 전용 suite를
다시 실행한 결과다.

### 14.1 CPU/GPU 전송과 실제 byte

강제 오프로딩과 mixed long-context에서 H2D/D2H를 동기 검증했다. 관찰된 레이어별
batched 전송은 8 MiB 및 32 MiB 규모였으며 byte mismatch 없이 완료됐다.
전송 검증은 복사를 동기화하므로 correctness 증거로만 사용하고 성능 표에서는
제외했다.

### 14.2 migration과 Pause transaction

demotion 전체 deposit, 물리 블록 반환, promotion 할당, force-load, computed-token
보존과 resume 순서를 검증했다. TP 1/2/4 강제 Pause trace에서는 반환·재할당된
블록이 양수이고 모든 rank의 acknowledgement가 모였음을 확인했다.

### 14.3 TP 2와 TP 4

Llama 3.1 8B의 TP=2와 TP=4에서 모든 rank가 대응하는 transfer와 migration을
수행했고, byte validator가 오류를 보고하지 않았다. TP=4 correctness control의
네 요청 output hash도 stock control과 일치했다.

TP=4 종료 시 stock과 OrbitFlow 양쪽에서 worker grace period와 resource tracker
경고가 발생한 적이 있다. 결과가 기록된 뒤 나타나는 공통 V1 multiprocessing
teardown 문제로 분리해 기록했다.

### 14.4 다른 모델 구조

Qwen2.5 7B Instruct는 Llama 8B와 레이어 수, hidden size, attention head와 KV head
구성이 다르다. 4K 요청 두 개의 강제 오프로딩과 Pause–Resume에서 전송 검증을
통과했고 두 output hash가 stock과 일치했다. 이는 구현이 Llama의 고정된 32개
레이어나 KV-head geometry에만 묶이지 않았다는 기능 증거다.

### 14.5 70B 모델

Llama 3.1 70B를 TP=2/4에서 stock과 byte-validated OrbitFlow로 실행했다. 각
treatment는 요청 네 개와 총 187개 출력 토큰을 완료했고 전송 오류가 없었다.
교차 정책 greedy hash는 TP=2에서 1/4, TP=4에서 3/4가 일치했다. byte 정확성과
출력 길이는 통과했지만 모든 생성 trajectory의 bit-identical 일치를 주장하지
않는다.

### 14.6 hash 차이의 해석

greedy decoding이라도 batching과 kernel 실행 순서가 달라지면 거의 같은 logit의
토큰 선택이 달라질 수 있다. 일부 교차 정책 hash 차이는 이러한 near-tie와
batch-shape 차이로 설명 가능하지만, 그것이 원인이라고 증명한 것은 아니다.

따라서 다음을 분리해 보고한다.

- byte validator는 KV 복사 자체의 정확성을 검사한다.
- output length와 완료 여부는 실행 liveness를 검사한다.
- output hash는 end-to-end trajectory 차이를 드러낸다.
- hash 차이를 자동으로 corruption이라 부르지도, 자동으로 무시하지도 않는다.

## 15. 성능 및 정책 실험 설계

### 15.1 왜 stock, native, uniform, request-wise를 나눴는가

| 처리 | 답하는 질문 |
| --- | --- |
| stock V1 | 오프로딩하지 않을 때 V1 자체 성능은 어떤가 |
| native V1 CPU offload | V1의 completed-prefix 저장·복원 경로 비용과 이점은 어떤가 |
| Batch-Uniform | 모든 요청에 같은 layer/prefetch 정책을 적용하면 어떤가 |
| Request-Wise | 요청 이질성을 이용한 선택 자체가 이점을 주는가 |
| +Pause–Resume | admission만으로 부족한 압박에서 실행 중 KV 보존이 작동하는가 |
| +Token Deposit | 실제 출력 backlog를 배치 여유로 쓰면 어떤가 |
| Dynamic Heuristic | 매 iteration의 단순 균일 greedy 정책과 비교하면 어떤가 |
| DeepSpeed/FlexGen 계열 | 논문이 비교한 고정·batch-boundary 정책과 비교하면 어떤가 |

stock과 native는 논문의 다섯 offload baseline을 대신하지 않는다. 최신 V1에서
현실적으로 사용 가능한 추가 시스템 control이다.

### 15.2 왜 uniform과 request-wise를 별도로 비교했는가

두 treatment는 같은 V1 전송 경로를 사용하면서 정책의 자유도만 바꾼다.

- uniform은 모든 offloaded 요청에 같은 prefetch 거리를 적용한다.
- request-wise는 요청별 길이, SLO와 시간적 여유에 따라 서로 다른 거리를 고른다.

따라서 이 비교는 “오프로딩이 stock보다 빠른가”가 아니라 “OrbitFlow의 요청별
선택이 공통 정책보다 나은가”를 분리한다.

### 15.3 입력 길이를 길게 만든 이유

KV 오프로딩은 짧은 context에서 복사와 제어 비용만 추가될 가능성이 크다.
긴 context와 서로 다른 길이의 요청이 함께 있어야 다음을 관찰할 수 있다.

- 요청별 KV 크기 차이
- 메모리 압박과 admission
- 서로 다른 prefetch 거리의 가치
- 실행 중 KV 증가와 재계획
- Pause와 migration의 필요성

예비 실험은 8K/16K/32K 입력과 128-token 출력을 사용했다. compact headline은
vendored trace의 길이를 3배로 확장한 39개 요청, 최대 길이 98,304, 동시 요청 수
4를 사용한다. calibration은 1K/8K/32K/65K에서 긴 decode를 실행해 context와 TP에
따른 resident TBT를 측정했다.

### 15.4 prompt 내용

성능 실험의 핵심 변수는 prompt의 언어적 품질이 아니라 token 길이, KV 증가량과
arrival이다. 그래서 요청별로 결정적이지만 서로 다른 token ID 패턴을 사용하고
greedy decoding을 적용했다. 동일 seed와 treatment 사이에서 입력 token sequence를
고정할 수 있고 tokenizer 또는 외부 데이터 변동을 줄일 수 있다.

ShareGPT 계열 trace에서는 요청 순서와 입출력 길이 분포를 보존하되, legacy V0의
`arrival_time`을 실제 초로 사용하지 않았다. 그 값은 당시 엔진의 scheduler-step
index이므로 Blackwell/V1에서 초로 해석하면 원 prototype의 속도에 offered load가
종속된다.

### 15.5 동적 arrival와 burstiness

도착은 seed가 고정된 Poisson 또는 gamma-renewal 과정으로 생성한다. 평균 도착률과
CV를 따로 설정해 같은 평균 부하에서도 burstiness가 바뀌는 경우를 표현할 수 있다.
동적 arrival는 초기 batch 하나만 실행하는 실험으로는 볼 수 없는 admission,
stale plan 폐기와 재계획을 확인하기 위해 필요하다.

### 15.6 왜 세 개 seed인가

seed 101/202/303은 같은 workload 분포에서 도착 간격과 일부 실행 순서를 바꾼다.
한 번의 우연한 batch 구성이나 시스템 jitter가 treatment 순위를 결정하는 것을
줄이기 위해 headline 정책을 세 번 반복한다. 세 번은 광범위한 통계적 일반화를
위한 큰 표본은 아니며, compact engineering acceptance에서 최소한의 반복성과
중앙값을 확인하기 위한 선택이다.

### 15.7 SLO를 만드는 방법

Blackwell과 각 TP 조합에서 resident V1의 token 시간을 직접 측정해 context 길이에
대한 프로파일을 만들었다. Llama 8B는 TP=1/2/4, 70B는 TP=2/4를 각각 분리했다.
프로파일에는 모델 revision, TP, KV budget과 원시 결과 hash를 고정했다.

headline의 SLO scale 1.5는 resident 예측보다 제한된 여유를 주는 조건이고, loose
Token Deposit의 3.5는 더 넓은 slack에서 메커니즘이 작동하는지를 분리하는
조건이다. 한 GPU/TP의 프로파일을 다른 조합에 재사용하지 않는다.

### 15.8 실제 KV 메모리 제한

`gpu_memory_utilization=0.3`은 GPU 연산 사용률 30%가 아니며, 약 30 GiB의 KV를
쓴다는 뜻도 아니다. compact 실험은 KV cache 크기를 명시적으로 12 GiB로
고정한다. 이 명시적 KV 크기가 일반적인 memory-utilization 기반 자동 산정보다
우선한다.

Llama 3.1 8B BF16에서 12 GiB KV는 약 98,304 token capacity로 보고됐다. planner의
GPU budget도 per rank 12 GiB로 맞춰 stock과 OrbitFlow가 같은 물리 KV 예산을
보도록 했다.

## 16. 지금까지의 주요 성능 결과

### 16.1 예비 6-request 이질적 long-decode 실험

입력은 8K/16K/32K를 반복하는 요청 여섯 개, 출력은 요청당 128 token, TP=1이었다.
각 treatment를 세 번 실행했다.

| 처리 | 출력 처리량 중앙값 | TBT 중앙값 | 요청별 평균 TBT의 p95 | TTFT 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| stock V1 | 68.284 tok/s | 33.108 ms | 49.595 ms | 4,252.449 ms |
| native V1 offload | 67.873 tok/s | 36.782 ms | 48.576 ms | 4,325.151 ms |
| Batch-Uniform | 26.509 tok/s | 176.387 ms | 214.954 ms | 6,093.159 ms |
| Request-Wise | 27.003 tok/s | 170.663 ms | 214.064 ms | 6,467.732 ms |

Request-Wise는 Uniform 대비 다음 차이를 보였다.

- 출력 처리량 1.86% 증가
- TBT 중앙값 3.25% 감소
- 요청별 평균 TBT p95 0.41% 감소
- TTFT 중앙값 6.15% 증가

따라서 요청별 선택은 작은 반복 가능한 정책 이점을 보였지만 모든 latency를
개선하지는 않았다. 이 결과는 Request-Wise 대 Uniform ablation이지 OrbitFlow의
stock 대비 절대 우위를 증명하지 않는다.

Request-Wise는 stock보다 출력 처리량이 60.46% 낮았다. workload가 resident로
처리 가능한 경우 layer transfer와 staging, planning 비용이 이득보다 컸다.

### 16.2 native offload가 빠르게 보인 이유

예비 no-reuse workload에서 native V1 offload는 stock 처리량의 99.40%를 유지했고
Request-Wise보다 151.35% 빨랐다. 하지만 이 실행에서는 약 15.0 GB의 store만
기록됐고 load는 관찰되지 않았다. 따라서 주로 connector/store overhead를 본
것이며, active-request KV를 계속 CPU와 GPU 사이에서 이동하는 OrbitFlow와 동일한
의미의 비교가 아니다.

동일한 8K prefix를 두 번째 round에서 재사용한 별도 실험에서는 실제 CPU-to-GPU
load가 발생했다.

| 처리 | 출력 처리량 중앙값 |
| --- | ---: |
| stock 재계산 | 36.686 tok/s |
| native completed-prefix 복원 | 59.970 tok/s |
| Request-Wise OrbitFlow | 31.146 tok/s |

native 복원은 stock 재계산보다 63.47%, Request-Wise보다 92.54% 높았다. 이는 긴
완료 prefix를 여러 요청 사이에서 재사용할 때 복원이 재계산보다 유리할 수 있음을
보인다. 다만 native의 cross-request completed-prefix reuse와 OrbitFlow의
within-request active-KV 배치는 서로 다른 문제를 푼다.

### 16.3 compact headline에서 현재 완료된 결과

현재 compact 조건은 Llama 3.1 8B, 39개 동적 요청, trace scale 3, arrival 150 rpm,
CV 1, 최대 동시 요청 4, per-rank KV 12 GiB, seed 101/202/303이다.

| 처리 | 3-seed 출력 처리량 중앙값 | p99 ITL 중앙값 | request TBT attainment 중앙값 | request TPOT attainment 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| stock V1 | 182.685 tok/s | 20.083 ms | 33.33% | 84.62% |
| native V1 offload | 182.129 tok/s | 20.072 ms | 12.82% | 84.62% |
| Dynamic Heuristic | 41.423 tok/s | 155.140 ms | 0% | 0% |

이 표에는 아직 완료되지 않은 Uniform, Request-Wise, Pause–Resume와 Token Deposit을
넣지 않는다. 따라서 현시점의 최종 treatment 순위표가 아니다.

### 16.4 stock V1이 가장 빠른 결과의 해석

stock V1이 빠르다는 사실은 “항상 오프로딩하지 않는 것이 최선” 또는 “재계산이
항상 복원보다 낫다”는 결론이 아니다.

대표적인 seed 101 stock headline에서는 39개 요청이 약 12.7초 안에 도착했지만
전체 실행은 약 805초 지속됐고, 일부 TTFT는 수백 초까지 증가했다. 이는 stock이
전체 요청을 동시에 메모리에 넣은 것이 아니라 admission queue로 흡수한 것이
지배적이었음을 보인다. GPU에 입장한 요청은 resident로 빠르게 decode할 수 있으므로
처리량과 ITL은 좋지만 기다리는 요청의 TTFT와 E2E는 커질 수 있다.

현재 stock 결과 JSON과 console에는 요청별 선점 횟수나 재계산 token 수가 기록되지
않는다. 로그에도 명시적 preemption/recompute 표식이 없었다. 따라서 다음과 같이
말해야 한다.

> 긴 admission waiting이 지배적이었다는 것은 확인했지만, 일부 preemption 또는
> recomputation이 함께 발생하지 않았다고 증명하지는 못했다.

최종 문서에서 stock의 재계산이 0이었다고 단정하려면 total preemption 수,
preempted-request 수, 요청별 preemption, recomputed token과 시간별 running/waiting
및 KV 사용량을 추가 계측해야 한다.

## 17. calibration과 planner overhead에서 확인한 내용

### 17.1 8B resident profile

1K/8K/32K/65K prompt, 1,024 output token, seed 101/202/303을 TP별로 측정했다.

| TP | context 계수 A, seconds/token | 상수 B, seconds | R² | 관측치 수 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.7165477e-8 | 0.01144770 | 0.99718 | 12,276 |
| 2 | 4.3140666e-8 | 0.00689523 | 0.98771 | 12,276 |
| 4 | 2.6149004e-8 | 0.00511454 | 0.92686 | 12,276 |

현재 compact profile에는 드라이버 복구 이후의 TP1 KV16 보정도 포함된다. 프로파일
불일치 시 benchmark가 실행을 거부하도록 모델, revision, TP와 KV budget을 묶었다.

### 17.2 70B resident profile

70B는 TP=2/4에서 1K/8K/32K/65K prompt와 512 output token으로 측정했다.

| TP | A, seconds/token | B, seconds | R² | 관측치 수 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.0687453e-7 | 0.05152894 | 0.98868 | 6,132 |
| 4 | 6.8948345e-8 | 0.03019453 | 0.98579 | 6,132 |

24개 calibration run은 모두 512개 출력 token을 완료했다.

### 17.3 비동기 planner 관찰

초기 동적 smoke에서는 네 요청이 고정된 Poisson offset으로 도착했다. 초기 동기
계획 이후 일곱 번의 background solve가 실행됐고, 유효한 plan을 scheduler가
소비할 때 기다린 시간은 약 0.0017–0.0031 ms였다. 요청 도착으로 낡은 plan 하나는
정상적으로 폐기됐다.

TP=1/2/4 동적 correctness trace에서도 stale-plan 폐기와 solver error 0을
확인했다. 다만 transfer validation과 Token Deposit pacing이 켜진 correctness
run의 시간 분포는 publication 성능값으로 사용하지 않는다.

## 18. baseline 구현과 비교의 경계

원 논문의 정책을 최신 V1의 같은 layer-transfer 경로 위에서 다음과 같이 매핑했다.

| 정책 | 현재 의미 |
| --- | --- |
| DeepSpeed-style | 영구 resident KV 없이 현재 레이어와 한 레이어 lookahead 중심의 정적 staging |
| FlexGen-style | offline-fixed uniform 거리 |
| FlexGen+ | 요청 join/leave에서 capacity-greedy uniform 재계획 |
| SLO-aware uniform | 요청 join/leave에서 profiled SLO-constrained uniform 재계획 |
| Dynamic Heuristic | 매 decode iteration에서 균일 오프로딩 수를 greedy하게 선택 |
| OrbitFlow | iteration/profile/window trigger에서 요청별 거리와 배치 선택 |

adaptive baseline은 새 요청이 들어가지 않으면 admission-defer한다. 실행 중 요청의
KV를 deposit하고 반환하는 OrbitFlow Pause를 baseline 성능에 몰래 포함하지 않는다.

원 artifact의 이름과 논문 설명에는 일부 불일치가 있었다. 현재 포트는 legacy
이름만 따르지 않고 논문이 설명한 의미를 canonical mapping으로 사용하며 raw
result에는 실제 실행 mode를 기록한다.

## 19. 결과가 의미하는 것과 의미하지 않는 것

### 19.1 현재까지 지지되는 주장

- 요청별·레이어별 KV 상주와 prefetch 결정을 V1 물리 블록에 적용할 수 있다.
- 실제 GPU–CPU KV 전송과 layer 계산 경계가 연결되어 있다.
- 실행 중 residence를 KV 손실 없이 바꿀 수 있다.
- 실행 중 요청의 전체 KV를 deposit하고 블록을 반환한 뒤 재계산 없이 복원할 수
  있다.
- Token Deposit의 실제 FIFO backlog가 planner에 전달된다.
- 동적 arrival에서 background plan을 적용하고 stale 결과를 버릴 수 있다.
- TP 2/4와 Llama 8B/70B 및 Qwen 구조에서 핵심 correctness 경로를 실행했다.
- Request-Wise는 예비 이질적 workload에서 Uniform보다 작은 정책 이점을 보였다.
- resident로 처리 가능한 workload에서는 stock V1이 OrbitFlow보다 훨씬 빠를 수
  있다.

### 19.2 현재까지 지지되지 않는 주장

- 원본 OrbitFlow 코드를 그대로 복사했다.
- 원 논문의 모든 절대 수치와 실험 matrix를 재현했다.
- OrbitFlow가 모든 workload에서 stock 또는 native V1보다 빠르다.
- 오프로딩이 항상 재계산보다 낫거나, 재계산이 항상 오프로딩보다 낫다.
- Token Deposit이 모든 개별 token interval의 hard SLO를 보장한다.
- 일부 output hash 차이의 원인이 확정적으로 floating-point near-tie다.
- 현재 결과만으로 모든 GPU, 모델 또는 최신 offload system에 일반화할 수 있다.
- stock headline에서 preemption/recomputation이 전혀 없었다.

## 20. compact acceptance 현재 진행 상태

2026년 7월 30일 현재 두 compact spec을 감사한 결과는 다음과 같다.

| 항목 | 개수 |
| --- | ---: |
| 전체 기대 run | 116 |
| 유효 | 97 |
| 누락 | 19 |
| 무효 | 0 |
| 완료율 | 83.62% |

현재 실행 중인 campaign 프로세스는 없다.

남은 19개는 다음과 같다.

- 8B Uniform 3 seeds
- 8B Request-Wise 3 seeds
- 8B Pause–Resume 3 seeds
- 8B Token Deposit, strict SLO 3 seeds
- 8B Token Deposit, loose SLO 3 seeds
- 8B OrbitFlow TP=2 대표점 1개
- 8B OrbitFlow TP=4 대표점 1개
- 70B TP=4 Dynamic Heuristic 대표점 1개
- 70B TP=4 complete OrbitFlow 대표점 1개

즉, 구현의 핵심 기능 검증은 상당히 진행됐지만 최종 component comparison,
TP 대표 성능점과 70B 대표점은 아직 비어 있다. 현 상태를 “최종 검증 완료”라고
표현하지 않는다.

## 21. 최종 완료 전에 필요한 최소 작업

1. 누락된 19개 compact run을 동일 freeze 조건에서 완료한다.
2. 모든 결과를 감사해 missing 0, invalid 0을 확인한다.
3. Uniform → Request-Wise → Pause–Resume → Token Deposit의 증분 효과를 세 seed의
   중앙값과 분포로 정리한다.
4. TP=2/4와 70B 대표점에서 planner/transfer/migration 오류가 없음을 확인한다.
5. stock 결과에 preemption 및 recomputation 계측을 추가할지 결정한다. stock
   압박 해석을 강하게 주장하려면 이 계측과 필요한 재실행이 필수다.
6. 최종 HEAD에서 관련 unit/regression, 환경 검사와 결과 manifest를 다시 확인한다.
7. 이 문서를 최종 수치로 갱신하고 commit 및 push한 뒤 원격 branch의 commit을
   재확인한다.

## 22. 최종 판단

현재 구현은 connector 수준의 모형이나 simulator가 아니다. 요청별 레이어 배치가
V1의 실제 물리 KV 블록 소유권을 바꾸고, 레이어 실행 전후로 실제 KV를 전송하며,
스케줄러가 admission·migration·Pause·resume 상태를 관리하고, 실제 출력 FIFO의
backlog가 다음 계획에 들어간다.

따라서 현시점의 가장 정확한 평가는 다음과 같다.

> OrbitFlow의 핵심 시스템 의미론은 vLLM v0.25.1 V1 엔진에 현실적으로 충실하게
> 포팅됐고, correctness와 주요 작동 경로는 폭넓게 검증됐다. 다만 compact
> acceptance 116개 중 19개가 남아 있으므로 Stage 1의 통합 성능·구성요소 검증은
> 아직 완료되지 않았다.

최종 19개가 통과하고 결과 감사와 회귀가 완료되면 다음처럼 표현할 수 있다.

> 원 논문의 절대 수치나 전체 실험을 그대로 복제한 것은 아니지만, 다른 GPU
> 아키텍처와 최신 V1 엔진의 현실적 제약 안에서 OrbitFlow의 핵심 기여를 보존한
> 합리적이고 검증 가능한 포팅이다.

그때도 “원 논문 전체의 완전한 수치 재현”이나 “모든 조건에서의 성능 우위”라고
표현해서는 안 된다.

## 23. 발표에서 사용할 수 있는 핵심 답변

### 원본 OrbitFlow와 현재 구현은 어디까지 같은가

원본의 요청별 레이어 배치, prefetch 거리, 동적 재계획, 실행 중 KV 보존형
Pause–Resume과 실제 Token Deposit 의미론을 보존했다. 내부 코드는 원본을 그대로
복사한 것이 아니라 V1의 블록 풀, scheduler, attention과 출력 경로에 맞춰
재구현했다.

### 왜 stock V1이 가장 빨랐는가

해당 workload에서는 stock이 GPU에 들어온 요청을 resident로 빠르게 처리하고 나머지
요청을 긴 admission queue에서 기다리게 할 수 있었다. OrbitFlow는 CPU–GPU 전송,
staging과 planning 비용을 실제로 지불한다. 따라서 resident 실행이 가능한 구간에서는
stock이 빠른 것이 자연스럽다. 이는 메모리 압박에서의 tail latency와 admission
능력까지 stock이 항상 우월하다는 뜻은 아니다.

### 그러면 재계산이 복원보다 항상 좋은가

아니다. 동일 8K prefix를 재사용한 control에서는 native 복원이 stock 재계산보다
63.47% 높은 처리량을 보였다. 어느 쪽이 나은지는 재사용할 prefix 길이, 전송 비용,
재계산 비용과 대기 정책에 달려 있다.

### 왜 Request-Wise의 이점이 1.86%뿐인가

이 결과는 같은 전송 경로 안에서 요청별 선택의 순수한 정책 효과를 분리한 예비
ablation이다. 전송 경로 전체가 stock보다 느린 상태에서도 Request-Wise가 Uniform보다
조금 나았다는 의미다. 1.86%를 일반적 우월성으로 확대하지 않으며 최종 세-seed
compact component 결과가 필요하다.

### 30% GPU 제한인데 왜 메모리 부족이 명확하지 않았나

30%는 GPU 연산 utilization이 아니다. 또한 실제 KV cache는 명시적으로 12 GiB로
고정됐다. stock은 모든 39개 요청을 동시에 받지 않고 admission queue로 대기시킬 수
있으므로, 전체 workload가 12 GiB를 넘는다는 사실과 실행 중 요청이 즉시 OOM 또는
재계산을 겪는다는 사실은 같지 않다.

### 포팅이 완전히 검증됐는가

핵심 기능과 correctness는 상당 부분 검증됐지만 최종 compact matrix는 97/116이다.
남은 19개 component, TP와 70B 대표점을 완료하고 최종 감사와 회귀를 통과하기 전에는
Stage 1 전체 완료라고 답하지 않는다.
