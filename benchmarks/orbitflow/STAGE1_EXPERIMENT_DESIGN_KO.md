# OrbitFlow V1 Stage 1 실험 설계, 선택 근거와 결과 해석

이 문서는 Stage 1에서 무엇을 측정하는지만 나열하지 않고, 입력과 부하를 왜 그렇게
정했는지, 각 비교군이 어떤 질문에 답하는지, 지표가 서로 다르게 움직일 때 어떻게
해석해야 하는지까지 함께 설명한다.

여기에는 두 종류의 증거가 함께 등장하므로 범위를 먼저 구분한다.

- `1.86%` 처리량 개선은 최종 466-run publication matrix의 결론이 아니라, 포팅
  과정에서 수행한 6-request uniform 대 request-wise 예비 ablation의 결과다.
- 최종 Stage 1 순위와 효과 크기는 동일 freeze commit에서 선언된 466개 run이 모두
  끝나고 auditor가 valid 466, invalid 0, missing 0을 확인한 뒤에만 확정한다.
- 예비 결과는 설계 선택의 동기와 지표 해석을 설명하는 증거로 남기되, 최종 결과를
  대신하지 않는다.

예비 raw 수치와 correctness evidence는 [RESULTS.md](RESULTS.md), baseline의 정확한
역할은 [BASELINES.md](BASELINES.md), 최종 인정 조건은
[STAGE1_ACCEPTANCE.md](STAGE1_ACCEPTANCE.md)에 연결돼 있다.

## 1. 실험의 목적

Stage 1의 질문은 원 논문의 절대 성능 수치를 그대로 얻을 수 있는지가 아니다.
하드웨어와 엔진 세대가 달라졌기 때문에 절대 처리량과 지연은 직접 일치하지
않는다. 이 단계에서 확인하려는 것은 다음과 같다.

> OrbitFlow의 핵심 메커니즘을 vLLM v0.25.1 V1 엔진과 NVIDIA RTX PRO 6000
> Blackwell 환경에 옮긴 뒤, 원 논문과 대응되는 workload와 비교 정책을 사용했을
> 때 같은 연구 질문을 공정하게 다시 평가할 수 있는가?

이를 위해 논문의 모델 규모, 동적 요청 도착, 요청별 KV 배치, Pause–Resume,
Token Deposit, 주요 baseline, TP, sensitivity, component ablation, solver
overhead를 하나의 선언적 캠페인으로 구성했다.

## 2. 원 논문 조건과의 대응

| 평가 축 | 원 논문의 조건 | Stage 1 구성 | 판단 |
| --- | --- | --- | --- |
| 엔진 | 당시 OrbitFlow가 수정한 기존 vLLM 실행 경로 | vLLM v0.25.1 V1 실제 scheduler·KV·attention·output 경로 | 엔진 세대가 다른 포팅 실험 |
| GPU | 논문에서 사용한 이전 세대 NVIDIA GPU | RTX PRO 6000 Blackwell Server Edition 4장 | 절대 수치가 아닌 메커니즘·상대 비교 재현 |
| 모델 규모 | LLaMA 3 계열 8B와 70B | Llama-3.1 8B와 70B snapshot을 revision까지 고정 | 동일 모델 규모와 계열 |
| 요청 trace | ShareGPT에서 파생한 길이 분포 | 저장소에 포함한 동일 계열 trace와 길이 배율 | 동적 길이 이질성 보존 |
| 도착 과정 | Poisson 도착과 burstiness 변화 | Poisson 및 지정 CV의 renewal/lognormal 도착 | 평균 부하와 burstiness를 분리 평가 |
| 반복 | workload 반복 실행 | seed 101, 202, 303 | 모든 주요 비교에서 3회 반복 |
| 메모리 제약 | 제한된 GPU KV 용량 | 실제 V1 KV 할당량과 planner budget을 같은 값으로 고정 | 제어군에 숨은 추가 HBM이 생기지 않음 |
| SLO | 해당 GPU에서 측정한 resident 기준에 scale 적용 | TP·KV budget별 Blackwell resident profile을 별도 보정 | 하드웨어 차이를 반영한 상대 SLO |
| 비교 정책 | DeepSpeed, FlexGen, FlexGen+, SLO-aware, Dynamic Heuristic | 다섯 정책을 같은 V1 전송 경로에 명시적으로 구현 | 논문 주요 baseline 대응 |
| 추가 제어군 | 논문 외부 | stock V1 resident와 native V1 offload | V1 포팅 비용과 기본 엔진 성능을 별도 공개 |
| 분산 실행 | TP=2와 TP=4 | TP=2와 TP=4, rank 전체 migration 완료 확인 | 논문 TP 범위 대응 |
| sensitivity | context, batch size, burstiness | 세 축을 OrbitFlow·FlexGen+·Dynamic Heuristic으로 비교 | OrbitFlow 단독 곡선이 아닌 비교 실험 |
| 구성요소 | request-wise, Pause–Resume, Token Deposit | 순차 component ablation | 각 기여의 효과 분리 |
| solver | 호출 빈도와 wall-time overhead | solve·wait·stale·submit-to-terminal 분포 | scheduler 통합 비용까지 측정 |

## 3. 전체 캠페인 크기

선언된 캠페인은 총 466개 run이다.

- 8B 캠페인: 384개
- 70B 캠페인: 82개

각 run은 하나의 모델, 정책, workload 조건, TP 설정, SLO 설정, seed 조합을
나타낸다. 단순히 생성된 JSON 파일 수를 세는 대신 선언된 조합과 실제 결과를
일대일로 대조한다.

### 8B 캠페인

| Suite | Run 수 | 목적 |
| --- | ---: | --- |
| TP=1 resident calibration | 12 | 1K/8K/32K/64K에서 Blackwell 기준 SLO profile 생성 |
| TP=2 resident calibration | 12 | TP=2 전용 SLO profile 생성 |
| TP=1 16 GiB calibration | 12 | 128K context 조건의 별도 메모리 budget 보정 |
| TP=4 resident calibration | 12 | TP=4 전용 SLO profile 생성 |
| correctness | 12 | TP=1/2/4 stock control, byte-validated OrbitFlow, 실제 pause transaction과 batch-shape-matched control |
| headline | 144 | 5개 논문 baseline, 2개 V1 control, OrbitFlow를 부하·SLO별 비교 |
| tight component ablation | 12 | tight SLO에서 네 단계 구성 비교 |
| loose component ablation | 12 | loose SLO에서 같은 네 단계 비교 |
| context | 9 | complete OrbitFlow의 8K/32K/128K 계열 조건 |
| context comparative | 45 | FlexGen+·Dynamic Heuristic·OrbitFlow 비교 |
| batch size | 9 | 동시 요청 수 2/4/8 변화 |
| batch comparative | 18 | batch 변화에서 두 주요 baseline 비교 |
| burstiness | 9 | arrival CV 1/3/5 변화 |
| burstiness comparative | 18 | burstiness 변화에서 두 주요 baseline 비교 |
| tensor parallel | 6 | complete OrbitFlow TP=2/4 |
| TP comparative | 42 | TP=2/4에서 FlexGen+·SLO-aware·Dynamic Heuristic·OrbitFlow 비교 |

### 70B 캠페인

| Suite | Run 수 | 목적 |
| --- | ---: | --- |
| correctness | 4 | TP=2/4 stock control과 byte-validated OrbitFlow 비교 |
| TP=2 resident calibration | 12 | 70B TP=2 SLO profile 생성 |
| TP=4 resident calibration | 12 | 70B TP=4 SLO profile 생성 |
| context comparative | 54 | TP=4에서 FlexGen+·Dynamic Heuristic·OrbitFlow의 context/SLO 비교 |

## 4. Headline 비교

8B headline은 다음 정책을 같은 trace와 GPU KV budget에서 비교한다.

1. DeepSpeed-style: 대부분의 KV를 CPU에 두는 보수적 정책
2. FlexGen-style: 예상 최대 batch를 기준으로 미리 정한 고정 배치
3. FlexGen+: batch 구성이 바뀔 때 uniform offload 거리를 다시 계산
4. SLO-aware uniform: SLO를 고려하지만 batch 전체가 같은 거리 사용
5. Dynamic Heuristic: 매 iteration에서 용량 중심으로 공격적으로 재배치
6. OrbitFlow: 요청별 거리, 동적 재계획, Pause–Resume, Token Deposit
7. stock V1 resident: CPU KV offload를 사용하지 않는 V1 기준점
8. native V1 offload: V1이 제공하는 기본 offload 경로의 추가 기준점

비교 조건은 다음과 같다.

- 요청 수: 39
- 최대 동시 요청 수: 4
- arrival rate: 90/150/210 requests per minute
- arrival CV: 1
- SLO scale: 1.5/3.5
- seed: 101/202/303
- physical V1 KV budget과 OrbitFlow planner budget: 각각 같은 12 GiB

원 논문의 baseline 다섯 개만 보고하지 않고 stock/native V1도 함께 두는 이유는,
포팅된 시스템이 원 논문 정책에는 이기더라도 최신 V1 기본 경로보다 느릴 수 있는
가능성을 숨기지 않기 위해서다. 반대로 stock V1이 더 빠르더라도 CPU offload가
필요한 메모리 압력 조건과 HBM에 모두 들어가는 조건은 별도로 해석한다.

## 5. Component ablation

구성요소 실험은 다음 순서로 기능을 하나씩 추가한다.

1. Batch-Uniform
   - batch의 모든 offloaded 요청이 같은 prefetch 거리 사용
   - Pause–Resume 없음
   - Token Deposit 없음
2. Request-Wise
   - 요청별 prefetch 거리 사용
   - Pause–Resume 없음
   - Token Deposit 없음
3. Request-Wise + Pause–Resume
   - overload 시 실행 중 요청을 안전하게 중단하고 GPU KV 용량 회수
   - Token Deposit 없음
4. Complete OrbitFlow
   - Request-Wise + Pause–Resume + Token Deposit

이 순서를 tight SLO와 loose SLO에서 각각 seed 3개로 반복한다. 따라서 성능 차이를
요청별 배치, Pause–Resume, Token Deposit 중 어느 요소가 만든 것인지 분리할 수
있다.

### Batch-Uniform과 Request-Wise를 따로 두는 이유

두 정책은 가능한 한 같은 실행 경로, 같은 전송 구현, 같은 메모리 budget, 같은
요청과 seed를 사용한다. 첫 두 단계에서는 Pause–Resume과 Token Deposit도 모두
끄고, 바꾸는 것은 배치 결정의 단위뿐이다.

- Batch-Uniform은 동시에 실행되는 오프로딩 요청이 하나의 공통 residence 패턴과
  prefetch 거리를 사용한다. 구현이 단순하고 전송 패턴이 규칙적이지만, 짧은 요청과
  긴 요청, 빡빡한 SLO와 느슨한 SLO를 구분하지 못한다.
- Request-Wise는 각 요청의 현재 KV 크기, 남은 출력 길이, SLO 여유와 전송 비용에
  따라 서로 다른 residence와 거리를 선택할 수 있다.

이 비교가 필요한 이유는 OrbitFlow가 빨랐을 때 그 차이가 단순히 새로운 전송
코드를 사용했기 때문인지, 요청 이질성을 이용한 배치 정책 때문인지 분리하기
위해서다. 반대로 uniform이 더 빠른 조건이 있다면 요청별 최적화의 solver와
migration 비용이 그 조건에서는 이득보다 컸다는 의미가 된다. Request-Wise가
항상 더 좋다는 결론을 미리 가정하지 않는다.

Pause–Resume과 Token Deposit을 그 뒤에 누적해서 추가하는 이유도 같다. 순차
ablation은 완성 시스템까지 실제 의존 관계를 보존하면서 각 단계의 한계효과를
측정한다. 다만 이 한계효과는 추가 순서에 의존할 수 있으므로, 네 단계 결과를 각
구성요소의 독립적이고 보편적인 효과라고 과장하지 않는다.

실제 pause correctness gate는 실행 중 victim의 CPU deposit, 양수의 resident GPU
block 반환, 이후 recomputation 없는 복귀를 planner trace에서 순서대로 확인한다.
Token Deposit은 계산 종료 시 잔여 FIFO를 한 번에 방출하며, component ablation은
이 최종 semantics를 포함한 freeze commit에서 수행한다.

## 6. Sensitivity 구성

### Context length

- trace length scale: 0.5/2/8
- 목표 범위: 8K/32K/128K 계열
- 최대 model length: 131,072
- 128K 조건은 physical/planner KV budget을 함께 16 GiB로 증가
- 비교: FlexGen+, Dynamic Heuristic, complete OrbitFlow
- 70B는 TP=4에서 같은 세 정책과 tight/loose SLO를 비교

긴 context 하나가 수학적으로도 들어갈 수 없는 budget을 고정한 채 실패율을
비교하지 않는다. 128K 조건에서 budget을 늘리는 경우 모든 비교 정책에 같은
물리 용량을 적용한다.

### Batch size

- 최대 동시 요청 수: 2/4/8
- 비교: FlexGen+, Dynamic Heuristic, complete OrbitFlow
- seed: 101/202/303

### Burstiness

- 평균 arrival rate는 고정
- arrival CV: 1/3/5
- lognormal inter-arrival 분포
- 비교: FlexGen+, Dynamic Heuristic, complete OrbitFlow

평균 부하와 burstiness를 동시에 바꾸지 않으므로, 관측된 차이를 요청 도착의
군집성에 연결할 수 있다.

### Tensor parallelism

- TP=2와 TP=4
- 각 TP 설정에 별도로 보정한 resident SLO profile 사용
- 비교: FlexGen+, SLO-aware uniform, Dynamic Heuristic, complete OrbitFlow
- 모든 TP rank가 migration/deposit 완료를 보고한 뒤 상태 전이

## 7. 실제 입력은 무엇인가

### 7.1 Trace가 보존하는 것

publication workload는 저장소에 고정한 39-request trace를 사용한다. 원본
artifact의 ShareGPT 파생 요청에서 다음 정보만 보존한다.

- 요청 순서
- 입력 token 길이
- 출력 token 길이
- ChatBot Q&A, Creative Generation, Legal Contract Analysis, Proofreading이라는
  요청 범주 표식

39개 요청의 범주 수는 각각 16, 13, 4, 6개다. 범주 표식은 길이 분포의 출처를
설명할 뿐, 자연어 원문을 그대로 재생한다는 뜻은 아니다. 원 artifact의
`arrival_time`도 초 단위 시각이 아니라 과거 엔진의 decode-step 번호이므로 그대로
재사용하지 않는다.

길이 배율을 적용하기 전 trace의 입력 길이는 11–5,867 token, 출력 길이는
75–9,955 token이다. 중앙값은 각각 122와 186 token이다. 이렇게 짧은 요청과 매우
긴 요청을 함께 보존하는 이유는 요청별 KV 크기와 남은 실행 시간이 달라야
request-wise 정책의 선택 여지가 생기기 때문이다. 길이가 모두 같으면 uniform과
request-wise의 차이를 의도적으로 약화시키게 된다.

### 7.2 프롬프트 내용

실제 모델 입력은 자연어 대화문이 아니라 요청별로 고정된 token-ID sequence다.
각 요청은 모델의 BOS token이 있으면 이를 맨 앞에 두고, 나머지는 해당 요청의
seed에서 결정되는 서로 다른 유효 vocabulary token으로 채운다. special token은
제외한다. 같은 seed와 요청 번호라면 모든 treatment가 정확히 같은 입력 token을
받는다.

이 선택의 목적은 언어 품질을 평가하는 것이 아니라 KV 메모리, attention 계산,
scheduling과 전송을 평가하는 데 있다.

- 실제 token 수를 정확히 통제할 수 있다.
- 정책마다 동일한 입력을 재현할 수 있다.
- 반복 token으로 인한 비현실적인 공통 prefix와 prefix-cache 이득을 피한다.
- 원문 내용이나 개인정보 없이 ShareGPT 계열의 길이 이질성을 보존한다.
- 프롬프트의 의미나 정답 품질이 시스템 성능의 교란변수가 되지 않는다.

따라서 이 실험으로 응답 품질이나 실제 대화 의미의 대표성을 주장하지 않는다.
prefix caching도 끄며, 결과 비교는 생성 token hash와 시스템 지표를 대상으로
한다.

### 7.3 출력 길이와 decoding

출력 길이도 trace의 요청별 길이에 같은 배율을 적용한다. greedy decoding을
사용하고 EOS를 무시해 각 요청이 선언된 수만큼 정확히 생성되도록 한다. 이렇게
해야 정책별 조기 EOS 차이가 처리량이나 KV 성장량을 바꾸지 않는다. 출력 token
sequence의 hash는 stock control과의 정확성 비교에 사용한다.

greedy decoding이라도 batch 구성이나 부동소수점 near-tie가 달라지면 극소수
token이 달라질 수 있다. 따라서 hash 불일치는 즉시 메모리 손상으로 단정하지 않고,
byte-validation 결과, batch-shape-matched control과 반복 안정성을 함께 본다.

## 8. 입력 길이와 길이 배율을 그렇게 정한 이유

### 8.1 Headline의 3배 trace

8B headline과 component ablation은 39개 전체 trace에 입력과 출력을 모두 3배로
늘린다. 이때 입력은 33–17,601 token, 출력은 225–29,865 token이고, 한 요청의
입력+출력 최대치는 47,466 token이다. 전체 생성량은 147,027 token이다.

원 논문의 대표 설정은 6배 길이지만, 현재 12 GiB의 동일 physical/planner KV
budget에서 6배 trace의 전체 출력 KV는 planner가 허용하는 최소 50% resident
placement만 가정해도 약 18 GiB가 필요했다. 그러면 Pause–Resume이 없는 baseline과
초기 component 단계는 정책의 질과 관계없이 완주할 수 없다. 실패가 너무 작은
메모리 상한 때문에 이미 결정된 실험은 유효한 ablation이 아니다.

3배 trace는 같은 계산에서 약 9 GiB를 요구해 12 GiB 안에 prompt와 staging
headroom을 남기면서도 장·단 요청의 이질성과 장시간 decode를 유지한다. 즉,
OrbitFlow에 유리하도록 부하를 줄인 것이 아니라 모든 비교 treatment가 수학적으로
완주 가능한 공통 영역을 선택한 것이다.

### 8.2 Context sensitivity의 0.5/2/8배

context sensitivity는 약 8K/32K/128K endpoint를 만들기 위해 0.5, 2, 8배를
사용한다. 8배 조건의 최대 입력+출력은 126,576 token이다. 이 조건에서만
physical V1 KV와 planner KV budget을 모든 정책에 동일하게 16 GiB로 올리고,
16 GiB에서 따로 측정한 resident SLO profile을 사용한다.

128K 요청 하나조차 들어갈 수 없는 12 GiB를 고집하면 context 증가의 영향이
아니라 사전에 정해진 capacity failure를 측정하게 된다. 반대로 OrbitFlow에만
16 GiB를 주지 않고 비교군 모두의 실제 KV allocation과 planner budget을 함께
올려 hidden-capacity 이득을 막는다.

### 8.3 Calibration의 1K/8K/32K/64K

resident calibration은 1K, 8K, 32K, 64K prompt에서 긴 출력 구간을 측정한다.
한 점의 속도를 모든 context에 적용하지 않고, context와 생성 위치가 커질수록
변하는 resident inter-token time을 직선의 기울기와 절편으로 적합하기 위해서다.
현재 TP=1 12 GiB profile은 12,276개의 interval을 사용하며 적합도의 결정계수는
0.997이다. TP와 KV budget이 바뀌면 별도 profile을 사용한다.

### 8.4 예비 6-request ablation의 8K/16K/32K와 128-token 출력

1.86%가 나온 예비 실험은 최종 trace가 아니라 8K, 16K, 32K prompt를 두 번씩
순환하는 6-request workload와 요청당 128 output token을 사용했다. 세 길이는 한
batch 안의 KV 이질성을 명확하게 만들고, 127개의 inter-token interval은 steady
decode 비교가 가능하면서 개발 중 한 반복의 시간을 제한한다. 이 실험은 정책
방향을 확인하기 위한 checkpoint이며 dynamic-arrival publication 결과가 아니다.

## 9. 요청 도착과 부하를 그렇게 정한 이유

Headline은 90, 150, 210 request/minute를 사용한다. 같은 39개 요청을 상대적으로
낮은·중간·높은 offered-rate로 재생해 정책이 한 부하에서만 좋은지, queue와 KV
압력이 커질 때도 유지되는지 본다. 이 세 점이 모두 안정 영역이라고 미리 가정하지
않고 completion, queueing과 goodput으로 실제 overload 여부를 판정한다. 최대 동시
sequence 수는 4로 고정해 부하 변화와 batch 상한 변화를 섞지 않는다.

CV=1인 gamma renewal은 exponential inter-arrival, 즉 Poisson arrival가 된다.
원 artifact의 step 번호를 초로 해석하면 오래된 엔진 속도가 새 Blackwell/V1
실험의 도착률을 결정하므로, 요청 순서와 길이는 보존하되 wall-clock arrival은
seeded process로 다시 만든다.

burstiness sensitivity에서는 평균 150 request/minute를 고정하고 lognormal
inter-arrival의 CV만 1, 3, 5로 바꾼다. 평균과 군집성을 동시에 바꾸지 않아 결과
차이를 burst에 연결할 수 있다. batch sensitivity에서는 반대로 도착 과정과 평균을
고정하고 최대 동시 sequence만 2, 4, 8로 바꾼다.

모든 publication 성능 run은 직렬 실행한다. GPU를 나눠 동시에 실행해도 CPU KV
offload는 같은 PCIe root complex, NUMA memory와 host bandwidth를 경쟁할 수 있다.
GPU별 병렬화로 시간을 줄이면 바로 측정하려는 전송 지연이 외부 간섭으로 바뀐다.

## 10. SLO는 어떻게 만들고 왜 1.5/3.5를 쓰는가

SLO는 논문에서 사용한 다른 GPU의 절대 millisecond 값을 복사하지 않는다. 같은
모델 snapshot, 같은 TP, 같은 physical KV budget에서 stock-resident V1을 먼저
측정하고 다음 형태로 요청별 resident 예상 inter-token time을 만든다.

`resident estimate = A × (input length + requested output length) + B`

즉, 요청이 끝날 때의 가장 긴 context를 기준으로 보수적인 하나의 SLO를 정한다.
profile 자체의 interval fitting에는 실제 generation 위치별 표본을 사용한다.

각 요청의 평가 SLO는 이 예상값에 scale을 곱한다. 1.5는 resident보다 50%의 여유만
주는 tight 조건이고, 3.5는 offload와 재계획을 흡수할 여유가 큰 loose 조건이다.
두 값을 함께 쓰는 이유는 정책이 빡빡한 deadline에서만 공격적인지, 느슨한
deadline에서 GPU residence를 줄여도 되는지를 확인하기 위해서다.

Token Deposit treatment의 사용자-visible release interval에는 원 OrbitFlow 실험
harness와 같은 2.5 ratio를 적용한다. 이는 생성 속도와 전달 cadence를 분리해 쌓인
token을 slack으로 사용하는 메커니즘을 재현하기 위한 것이며, ratio를 탐색해 가장
좋은 값을 고른 결과가 아니다. correctness gate의 짧은 40 ms 설정은 2.5배 후
100 ms release interval을 만들어 실제 FIFO backlog와 final burst를 짧은 시간 안에
검증하기 위한 기능 시험이다. publication SLO sweep의 근거로 사용하지 않는다.

SLO 관련 지표는 세 층으로 나눠 읽는다.

- token-interval attainment: 모든 개별 ITL 중 deadline 이하의 비율
- request strict-TBT attainment: 한 번도 deadline을 넘지 않은 요청의 비율
- request TPOT attainment: 요청의 평균 ITL이 deadline 이하인 비율

평균 TPOT 통과와 모든 개별 token의 strict 통과는 다르다. 최종 표는 둘을 모두
보고해 평균이 tail violation을 숨기지 못하게 한다.

## 11. 왜 세 번 반복하고 seed는 무엇을 바꾸는가

주요 비교는 seed 101, 202, 303으로 세 번 반복한다. seed는 요청별 synthetic
prompt token과 wall-clock inter-arrival schedule을 결정한다. 같은 seed에서는 모든
treatment가 같은 요청 길이, 출력 길이, prompt와 arrival를 받아 paired comparison이
된다. 서로 다른 seed는 arrival 군집과 입력 token 차이에 대한 민감도를 드러낸다.

세 번은 systems publication에서 최소한의 반복 분포를 확보하면서 466-run 전체
matrix를 현실적으로 실행하기 위한 하한이다. 한 번의 최고값이나 평균만 보고하지
않고 다음을 함께 남긴다.

- 세 raw repetition
- repetition median
- deterministic bootstrap 95% median interval
- 실행별 environment, command, seed와 commit

세 번만으로 1–2% 차이의 보편적 통계 유의성을 강하게 주장할 수는 없다. interval이
겹치거나 순위가 seed마다 바뀌면 동률 또는 불확실로 해석한다. 1.86% 예비 결과도
세 번 모두 방향이 같았다는 반복성 증거이지, 모든 workload에서의 우위를 보장하는
수치가 아니다.

## 12. 각 baseline과 V1 control이 답하는 질문

| 비교군 | 답하려는 질문 | 해석할 때 주의할 점 |
| --- | --- | --- |
| DeepSpeed-style | KV를 거의 CPU에 두는 보수적 layer streaming과 비교하면 어떤가 | 전송량이 많아 느리더라도 안전한 하한 역할 |
| FlexGen-style | 한 번 정한 uniform 배치를 고정하면 어떤가 | dynamic arrival 변화에 적응하지 않음 |
| FlexGen+ | join/leave 때 capacity에 맞춰 uniform 거리를 다시 정하면 어떤가 | 요청별 이질성과 SLO를 직접 최적화하지 않음 |
| SLO-aware uniform | 같은 SLO 정보와 profile을 쓰되 요청별 선택을 금지하면 어떤가 | request-wise 자체의 효과를 분리하는 강한 control |
| Dynamic Heuristic | solver 없이 매 iteration 용량 중심으로 재배치하면 어떤가 | 잦은 migration과 SLO 비인지 비용이 나타날 수 있음 |
| Batch-Uniform | OrbitFlow와 같은 후보·전송 경로에서 한 거리만 쓰면 어떤가 | component ablation용이며 paper baseline 전체를 대신하지 않음 |
| Request-Wise | 요청별 선택만 추가하면 무엇이 달라지는가 | Pause–Resume과 Deposit을 끈 상태는 완성 OrbitFlow가 아님 |
| Complete OrbitFlow | 요청별 선택, Pause–Resume, Token Deposit을 합치면 어떤가 | 세 메커니즘의 상호작용을 포함 |
| stock V1 resident | offload가 필요 없을 때 V1 자체의 상한은 어느 정도인가 | 논문 offload baseline과 같은 메모리 동작이 아님 |
| native V1 offload | 최신 V1이 제공하는 completed-prefix 저장·복원 경로와 비교하면 어떤가 | active-request layer KV placement와 semantics가 다름 |

stock과 native를 포함하는 이유는 포팅 시스템이 오래된 baseline에만 이기고 최신
V1보다 크게 느린 상황을 숨기지 않기 위해서다. 그러나 둘을 논문 baseline처럼
취급해 placement policy의 승패를 판정하지 않는다. paper baseline 다섯 개와
OrbitFlow는 가능한 한 같은 layer-transfer data path에서 정책만 바꾸고,
stock/native는 V1 systems control로 별도 표기한다.

## 13. 예비 1.86% 결과를 정확히 읽는 법

6-request 예비 ablation의 세 반복 median은 다음과 같다.

| 지표 | Batch-Uniform | Request-Wise | 상대 변화 |
| --- | ---: | ---: | ---: |
| output throughput | 26.509 tok/s | 27.003 tok/s | +1.86% |
| median request mean-TBT | 176.387 ms | 170.663 ms | -3.25% |
| request-level p95 mean-TBT | 214.954 ms | 214.064 ms | -0.41% |
| median TTFT | 6,093.159 ms | 6,467.732 ms | +6.15% |
| mean-TBT SLO violation | 0 | 0 | 변화 없음 |

Request-Wise는 짧거나 빡빡한 요청에 더 유리한 residence와 distance를 줄 수 있어
steady decode의 중앙 TBT와 전체 완료 시간을 조금 줄였다. 그러나 placement
선택과 초기 batch 형태가 달라져 TTFT는 오히려 늘었다. 따라서 이 결과는 모든
latency가 좋아졌다는 뜻이 아니라 throughput/TBT와 TTFT 사이의 trade-off다.

처리량 증가율과 TBT 감소율이 서로 역수처럼 정확히 맞지 않는 이유는 측정 대상이
다르기 때문이다.

- throughput은 768개 생성 token 전체를 workload 시작부터 마지막 완료까지의
  wall-clock 시간으로 나눈 값이다.
- 표의 TBT는 요청별 평균 TBT 여섯 개의 중앙값이다.
- 전체 시간에는 prefill, TTFT, 요청 간 동시 실행, scheduling, migration과 마지막
  straggler가 모두 포함된다.
- 한두 긴 요청의 완료 시점은 throughput에 크게 영향을 주지만 요청 중앙 TBT에는
  같은 비중으로 나타나지 않는다.

SLO 위반이 0인데 TBT가 170–176 ms인 것도 모순이 아니다. 이 예비 실험은 요청
인덱스에 따라 300, 400, 600 ms의 mean-TBT SLO를 순환 적용했다. 가장 작은 300 ms
deadline도 관측된 request mean과 p95보다 느슨했으므로 두 정책 모두 통과했다.
SLO pass/fail은 threshold를 넘었는지 보는 이진 결과이고, TBT는 threshold 안에서의
상대 품질을 계속 구분한다.

더 중요한 한계는 당시 violation 정의가 요청의 mean TBT 기준이었다는 점이다.
평균 아래에 숨어 있는 개별 긴 interval을 배제하지 못한다. 최종 466-run harness가
개별 ITL, p95/p99/max, strict request attainment와 TPOT attainment를 모두 기록하는
이유가 바로 이것이다.

## 14. 왜 native가 가장 좋아 보였는가

여기서 native는 `native V1 offload` control을 뜻한다. 다만 native가 항상
1등이었던 것은 아니다.

### 14.1 Prefix 재사용이 없는 6-request 실험

- stock V1: 68.284 tok/s
- native V1 offload: 67.873 tok/s
- Request-Wise OrbitFlow: 27.003 tok/s

이 조건에서는 stock이 가장 빨랐고 native는 stock보다 0.60% 낮았다. native가
15.03 GB를 CPU에 저장했지만 CPU에서 GPU로 다시 불러온 byte는 0이었다. 요청 간
prefix 재사용이 없었기 때문에 active decode 중 KV를 실제로 왕복한 것이 아니라
주로 store overhead만 측정했다. 반면 OrbitFlow는 8 GiB planner cap에 맞추기 위해
active request의 layer KV를 실제로 H2D/D2H하고 staging, barrier와 planning 비용을
지불했다.

또한 이 예비 checkpoint는 stock/native의 물리 V1 KV allocation을 8 GiB로 강제한
최종 capacity-matched 설계 이전 결과다. 96 GiB Blackwell에서 workload가 HBM에
들어가는 동안 offload하지 않는 control과 강제로 offload하는 OrbitFlow를 절대
성능 순위로 읽으면 불공정하다. 이 문제 때문에 최종 headline은 모든 control의
physical V1 KV와 OrbitFlow planner budget을 같은 12 GiB로 고정한다.

### 14.2 동일 8K prefix를 두 번째 round에서 재사용한 실험

- native V1 offload: 59.970 tok/s
- stock recomputation: 36.686 tok/s
- Request-Wise OrbitFlow: 31.146 tok/s

여기서는 native가 가장 빨랐다. 두 번째 round가 첫 round와 동일한 완료 prefix를
요청했고, native는 CPU에 저장한 prefix KV 2.15–3.22 GB를 실제로 다시 불러와 긴
prefill 재계산을 피했다. stock은 같은 8K prefix를 다시 계산했다. 이는 native가
설계된 사용 사례에서 얻은 정상적인 이득이다.

OrbitFlow가 푸는 문제는 다르다. 아직 생성 중인 여러 요청의 KV를 layer별로
GPU/CPU에 배치하고, 동적 arrival와 SLO 아래에서 실행을 지속하는 것이 핵심이다.
완료된 다른 요청의 동일 prefix를 재사용하는 기능이 아니다. 따라서 반복-prefix
결과는 “V1 native cache가 자신의 reuse workload에서 매우 효과적이다”라는 systems
control이지, OrbitFlow의 request-wise placement가 틀렸다는 직접 증거가 아니다.

### 14.3 그래도 OrbitFlow의 실제 overhead는 숨기지 않는다

semantics 차이만으로 성능 격차를 모두 무시할 수도 없다. 현재 faithful V1 포트는
다음 비용을 실제로 지불한다.

- offloaded layer마다 필요한 H2D load와 새 KV의 D2H store
- 전송 완료를 보장하는 layer 경계 barrier
- staging 공간과 block ownership 관리
- residence migration과 Pause–Resume transaction
- 동적 profile 수집, planner 실행과 stale-plan 처리
- Token Deposit을 켠 경우 사용자-visible pacing

Blackwell의 큰 HBM으로 이미 resident 실행이 가능한 조건에서는 이 비용이 순수
overhead가 되는 것이 자연스럽다. Stage 1의 목적은 이 사실을 감추고 무조건적인
속도 우위를 주장하는 것이 아니라, 제한된 동일 KV budget과 동적 pressure에서
논문 메커니즘을 공정하게 재평가하는 것이다. V1-native 최적화는 frozen Stage 1을
기준으로 Stage 2에서 별도로 다룬다.

## 15. 지표가 서로 다르게 움직일 때의 해석 규칙

- throughput 상승 + TBT 하락 + TTFT 상승: steady decode와 전체 drain은
  좋아졌지만 첫 token admission/prefill은 느려진 trade-off다.
- SLO attainment 동일 + TBT 차이: 둘 다 deadline 안에 있지만 사용자 경험의
  여유와 tail이 다르다. 동일하다고 결론내리지 않는다.
- 평균 TBT 통과 + strict ITL 실패: 대부분 token은 제시간에 왔지만 일부 긴 stall이
  평균에 가려졌다. hard per-token 보장을 주장할 수 없다.
- throughput 상승 + SLO attainment 하락: 더 많은 일을 끝냈지만 deadline을
  희생했다. SLO-aware 정책의 승리로 보지 않는다.
- Pause 증가 + completion 개선: overload에서 liveness를 산 대가일 수 있다.
  pause byte, resume latency와 recomputation 여부를 같이 본다.
- solver wall time이 작음 + submit-to-terminal이 큼: 계산 자체보다 queueing,
  background thread 또는 stale 결과 처리 비용이 문제일 수 있다.
- stock/native 우세: workload가 offload를 실제로 요구했는지와 load byte가 있었는지
  먼저 확인한다.
- 한 seed에서만 우세: 반복 median과 interval이 확인될 때까지 treatment 우위를
  확정하지 않는다.

## 16. 측정 지표

각 결과에는 최소한 다음 지표가 필요하다.

- TBT와 TPOT SLO attainment
- TTFT
- end-to-end latency
- throughput
- p50/p95/p99 token interval
- request completion과 finish reason
- planner invocation 수
- solver wall time
- background solve wait time
- stale-plan 수와 폐기 이유
- submit-to-terminal planner latency
- H2D/D2H byte 및 시간
- Pause와 Resume 횟수 및 보존·복원 byte
- Token Deposit queue depth와 실제 release interval

평균값만으로 Token Deposit의 안정성을 주장하지 않는다. 요청별 token trace에서
strict tail을 계산하고, 세 seed의 분포와 bootstrap median interval을 함께
보고한다.

지표의 분모와 시작점도 고정한다.

- output throughput은 모든 요청의 생성 token 합을 첫 arrival부터 마지막 요청
  완료까지의 wall-clock 시간으로 나눈다.
- TTFT는 요청이 실제 제출된 시점부터 frontend가 첫 token을 받은 시점까지다.
- ITL은 frontend에서 연속 두 token을 받은 시각의 차이다.
- TPOT는 한 요청의 ITL 평균이며, TBT 표기는 문맥에 따라 개별 ITL 또는 요청의
  mean ITL을 뜻할 수 있으므로 최종 표에서 둘을 분리한다.
- E2E는 arrival 기준 TTFT와 첫 token 이후 마지막 token까지의 시간을 합친 값이다.
- planner overhead는 solver 내부 wall time뿐 아니라 submit, background wait,
  consume, stale 폐기와 terminal 상태까지 포함한다.

## 17. 실행 및 결과 인정 규칙

### 고정하는 실행 조건과 그 이유

- 모델과 revision을 고정해 weight·tokenizer 변경을 막는다.
- 8B TP=1 headline은 placement 효과를 가장 직접적으로 보며, TP=2/4와 70B는 별도
  sensitivity와 model-scale gate로 둔다.
- 8B의 physical/planner KV는 12 GiB, 128K endpoint는 16 GiB로 맞춘다. 96 GiB
  카드 전체를 열어 두면 offload가 필요 없는 resident 실험이 된다.
- CPU KV cache는 64 GiB로 두어 CPU tier 부족이나 NVMe spill이 headline을
  교란하지 않게 한다. NVMe는 별도 correctness 실험에서만 평가한다.
- 최대 동시 sequence 4를 headline에서 고정하고, 2/4/8 변화는 batch sensitivity로
  분리한다.
- 성능 run에서는 byte-validation을 끈다. validation의 강제 synchronization이
  overlap과 latency를 바꾸기 때문이다.
- 각 run은 새 엔진 process에서 시작해 이전 treatment의 KV, prefix와 allocator
  상태를 물려받지 않는다. 모델 준비 이후 workload wall clock을 측정한다.
- 공개 MILP backend와 1,500 ms deadline을 고정하고, optimal 또는 허용된 정확한
  종료 provenance가 없는 결과는 auditor가 거부한다.
- TP=4는 마지막에 실행한다. 현재 V1/driver 조합에서 multiprocessing teardown 뒤
  CUDA visibility가 흔들릴 수 있어, 중간에 두면 뒤의 TP=1/2 결과까지 오염될 수
  있기 때문이다.

publication run은 다음 조건을 모두 만족해야 한다.

- 정확한 모델 revision과 trace/profile hash
- 지정된 Stage 1 freeze commit
- clean worktree
- GPU·driver·CUDA 정보 기록
- 실행 직전 다른 GPU compute process가 없음
- 선언된 명령과 실제 manifest 명령이 일치
- 완료된 request 수와 token trace가 일치
- planner error 없음
- 최종 solver backend와 solve status provenance가 존재
- byte-validation run은 실제 H2D/D2H 비교를 통과
- stock control과 output hash 비교

GPU가 서로 달라도 CPU offload 실험을 병렬 실행하면 PCIe와 host memory 대역폭을
공유할 수 있다. 현재 서버에서는 correctness와 비성능 pilot만 GPU별로 나눌 수
있고, publication performance run은 직렬로 실행한다.

## 18. 현재 진행 상태

2026-07-29의 구현 전 460-run 사양을 당시 결과 디렉터리와 대조한 보관용
inventory는 다음과 같다.

- auditor-valid artifact: 107
- invalid artifact: 0
- missing artifact: 353
- complete: false

이 수치는 지금까지 생성된 파일의 형식과 당시 manifest가 현재 선언과 일치하는지를
보여주는 진행 inventory다. 최종 Stage 1 완료율을 뜻하지 않는다.

이 inventory 뒤에 결과 의미에 직접 영향을 주는 세 가지 변경을 완료했다.

1. 논문 동등 in-flight Pause–Resume
2. Token Deposit final-burst semantics
3. 실제 캠페인 크기에서 optimal provenance를 남기는 최종 MILP backend

실제 pause correctness control 6개도 추가돼 최종 사양은 466개가 됐다. 기존
107개를 최종 표에 섞지 않고, 최종 구현을 동결한 한 commit에서 전체 466개를
다시 실행한다.

현재 publication rerun은 진행 중이다. 완료되지 않은 run을 결과로 세지 않으며,
중간 순위로 결론을 확정하지 않는다. 따라서 이 문서의 native 및 1.86% 분석은
보관된 예비 checkpoint의 원인을 설명하는 것이고 최종 Stage 1 headline 판정은
아니다.

## 19. 리뷰 시 자주 생길 수 있는 질문

### 자연어 prompt가 아니면 현실성이 없는가

언어 품질이나 tokenizer workload 연구라면 한계다. 그러나 이 실험의 독립변수는
KV placement와 scheduling이며 실제 모델 forward와 실제 token generation을
수행한다. 길이, KV 성장, attention 계산과 전송량은 실제다. 내용 효과를 제거한
대가로 의미 대표성을 주장하지 않으며, 이는 명시된 범위 제한이다.

### 39개 요청이면 너무 적지 않은가

한 run의 trace 크기와 전체 466-run coverage 사이의 절충이다. 39개 안에 네 요청
범주와 매우 넓은 입력·출력 길이 분포가 있고, 세 arrival rate, 세 seed, 두 SLO,
context/batch/burstiness/TP 축으로 반복한다. 단일 39-request run을 일반화 근거로
쓰지 않고 전체 matrix의 paired distribution을 사용한다.

### seed 세 개로 1.86%를 믿을 수 있는가

예비 결과는 작은 반복 가능한 방향성 증거다. 최종 주장은 raw repetitions와
bootstrap interval을 보고 결정한다. 1.86% 자체를 보편적 개선이나 통계적으로
확정된 효과라고 표현하지 않는다.

### treatment 실행 순서가 결과를 편향시키지 않는가

예비 6-request ablation은 treatment 순서를 반복마다 바꿨다. 최종 declarative
matrix는 재현 가능한 고정 순서이며 각 run을 새 process와 idle-GPU preflight로
격리한다. TP=4만 운영상 마지막으로 미룬다. 고정 순서는 완전한 무작위화가 아니므로
장시간의 온도·clock·host drift가 남을 수 있다. 최종 해석에서는 같은 seed의 paired
결과, 세 반복의 시간 추세와 environment evidence를 확인하고, 작은 효과가 실행
순서와 함께 움직이면 interleaved 확인 run 없이 우위로 확정하지 않는다.

### Token Deposit이 일부러 TBT를 느리게 만들면 불리하지 않은가

Token Deposit의 목적은 계산을 느리게 하는 것이 아니라 빠르게 생성한 token을
deadline cadence에 맞춰 전달하고 backlog를 이후 stall을 가릴 slack으로 쓰는
것이다. raw compute throughput, frontend-visible ITL, SLO attainment를 분리해
보고해야 한다. 전달 pacing이 늘린 TBT를 계산 성능 저하와 혼동하지 않는다.

### 왜 correctness run은 성능표에 넣지 않는가

byte-validation은 각 전송을 동기화하고 비교하므로 실제 overlap을 의도적으로
깨뜨린다. correctness에는 강하지만 latency에는 인위적 overhead가 있다. 성능 run은
validation을 끄고, 별도 correctness gate가 같은 경로의 byte/hash 정확성을 증명한다.

### 다른 GPU에서 논문 재현이라고 할 수 있는가

원 논문의 절대 tok/s를 복제했다고 말할 수는 없다. 모델 규모, trace 계열,
baseline, 동적 arrival, SLO 정규화, TP와 sensitivity라는 연구 질문을 보존하고,
Blackwell에서 resident profile을 다시 측정해 상대 비교를 수행한다. 최종 표현은
“다른 GPU와 V1 엔진에서의 연구적으로 비교 가능한 포팅 및 재평가”다.

### 왜 8B는 넓게, 70B는 82개 핵심 matrix만 실행하는가

8B는 baseline 전체, component, context, batch, burstiness와 TP를 넓게 반복해 정책
인과관계를 분해하기에 현실적인 비용이다. 70B는 TP=2/4 correctness와 resident
calibration을 먼저 증명하고, 논문의 핵심 장문 scale endpoint인 TP=4 context/SLO
비교에 집중한다. 70B에서 8B의 384개를 그대로 복제하지 않았다는 점은 범위 제한이며,
70B 결과는 model-scale gate이지 모든 sensitivity의 두 번째 완전 복제본이 아니다.

### 왜 96 GiB GPU에서 KV budget을 12 GiB로 제한하는가

카드 전체를 사용하면 8B의 많은 조건이 resident로 끝나 offloading 정책의 차이가
사라진다. 명시적 KV allocation만 12 GiB로 제한해 모델 weight와 실행 workspace를
건드리지 않으면서 KV pressure를 만든다. 중요한 것은 작은 숫자 자체가 아니라
stock, native, paper baseline과 OrbitFlow에 같은 physical KV 상한을 적용하는
것이다. 128K처럼 단일 요청의 feasibility가 달라지는 조건은 모두 함께 16 GiB로
올린다.

### 가장 빠른 정책 하나만 고르면 되지 않는가

아니다. workload가 HBM에 들어가면 stock이 합리적이고, 완료 prefix가 반복되면
native reuse가 합리적이며, active long-request KV가 제한된 HBM을 경쟁하면
OrbitFlow의 질문이 중요해진다. 서로 다른 semantics와 capacity regime을 한 순위로
합치지 않고 조건별로 결론을 낸다.

### 왜 correctness와 calibration을 포함해 466개나 필요한가

headline만으로는 성능 숫자가 잘못된 KV 이동 위에서 나온 것인지, SLO 기준이 다른
하드웨어의 값을 재사용한 것인지 알 수 없다. correctness는 실제 byte/hash와
Pause–Resume transaction을 증명하고, calibration은 각 TP·budget의 resident 기준을
만든다. 나머지 comparative sensitivity는 특정 context, batch 또는 burst에서만
성립하는 결론을 일반화하지 않게 한다.

## 20. Stage 1 완료 판정

다음 조건을 모두 만족해야 Stage 1을 완료로 본다.

1. 원 논문 동등 Pause–Resume와 Token Deposit semantics가 같은 최종 코드에 존재
2. 최종 MILP backend와 timeout/provenance 정책 확정
3. TP=1/2/4 byte/hash correctness gate 통과
4. 466개 중 valid 466, invalid 0, missing 0
5. 모든 headline treatment가 seed 3개를 가짐
6. 선언된 baseline·component·sensitivity·70B 결과표 생성
7. solver 및 scheduler 통합 overhead 분포 생성
8. 하드웨어·엔진 차이와 지원하지 않는 조합 공개
9. freeze commit과 결과 manifest의 commit이 일치

이 조건을 만족한 뒤의 주장은 “원 논문의 절대 수치를 그대로 복제했다”가 아니라,
“OrbitFlow의 시스템 기여를 다른 GPU 아키텍처와 vLLM V1 엔진에서 연구적으로
비교 가능한 조건으로 포팅하고 재평가했다”가 된다.
