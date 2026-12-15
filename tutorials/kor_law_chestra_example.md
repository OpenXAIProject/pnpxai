# Legal Explainability: Precedent Report Example - KorLawChestra

최종 업데이트: 2026-12-14

이 문서는 ETRI가 개발한 판례 분석 멀티에이전트 오케스트레이터 **KorLawChestra**를 이용해, 한국 판례(판결문)로부터 원문 근거가 연결된 판례 해설 보고서를 생성하는 방법을 소개합니다. KorLawChestra는 PnPXAI 공동연구의 4세부 성과물입니다.

> **라이선스 안내**
> KorLawChestra는 [CC BY-NC 4.0](http://creativecommons.org/licenses/by-nc/4.0/)(© ETRI)으로 배포되며 비상업적 용도로만 사용할 수 있습니다. PnPXAI 저장소에는 KorLawChestra의 코드가 포함되어 있지 않으며, 이 튜토리얼은 별도로 내려받은 KorLawChestra를 import해 호출합니다. 상업적 이용은 [KorLawChestra 저장소](https://github.com/ETRI-XAINLP/KorLawChestra)의 안내에 따라 ETRI에 문의하십시오.

**Contents**
1. [KorLawChestra 개요](#overview)
2. [준비](#setup)
3. [판례 데이터 준비](#data)
4. [실행 계획 수립](#plan)
5. [계획 실행](#execute)
6. [중간 산출물: 결론의 근거 추적](#artifacts)
7. [보고서 검증·교정](#verify)
8. [최종 보고서](#report)
9. [정리](#next)

## 1. KorLawChestra 개요<a name="overview"></a>

KorLawChestra는 판결문을 입력받아 실무용 해설 보고서를 만드는 멀티에이전트 시스템입니다. 보고서의 서술이 판결문의 어느 부분에 근거하는지 추적할 수 있고, 원문과 어긋난 인용이나 원문에 없는 조문을 코드로 걸러 냅니다. 법률 전문가의 판단 결과를 그 근거와 함께 설명하는 도구로 쓸 수 있습니다.

```mermaid
flowchart LR
    A["판결문 + 메타데이터"] --> B["PlanningAgent<br/>실행 계획(DAG) 수립"]
    B --> C["워커 에이전트 8개<br/>(Blackboard 공유)"]
    C --> D["보고서 초안"]
    D --> E["검증·교정 루프"]
    E --> F["최종 보고서"]
```

- **PlanningAgent**: 판례의 특성과 사용자 목표를 보고 어떤 워커를 어떤 순서로 실행할지 태스크 그래프를 세웁니다. 빠진 선행 작업과 실행 순서는 코드가 보정하고, 계획 수립에 실패하면 표준 파이프라인으로 대체합니다.
- **워커 에이전트 8개**: 섹션 분리, 세그먼트 분리, Claim(핵심 판단) 추출, 원문 근거 매핑(Provenance), 쟁점 지도, 법령·선례 정리, 보고서 설계, 보고서 작성을 맡습니다. 에이전트끼리 직접 주고받지 않고 공유 저장소(Blackboard)에 산출물을 읽고 씁니다.
- **검증·교정 루프**: 완성된 보고서를 원문·판결 결과와 대조하고, 위반이 있는 섹션만 다시 생성합니다.
- **결정론 우선**: 사건 식별 정보, 섹션 분리, 인용문 대조, 조문 근거 확인처럼 정답이 원문에 있는 작업은 LLM 대신 코드가 처리합니다.

KorLawChestra는 Streamlit 기반의 인터랙티브 보고서 앱도 제공합니다. 아래는 앱에서 판례 한 건을 분석하는 과정을 단계별로 캡처한 화면입니다. 화면 속 판례는 이 튜토리얼의 예제 판례와 다릅니다.

**① 계획 수립과 실행**: PlanningAgent가 세운 태스크 8개가 의존 관계(deps)에 따라 차례로 실행되며, 태스크마다 완료·실행 중·대기 상태가 표시됩니다. 아래 창에는 각 워커의 출력이 실시간으로 나타납니다.

![KorLawChestra 앱: 실행 계획과 진행 상황](./data/kor_law_chestra_img/step1_plan_execution.png)

**② 검증·교정**: 보고서 위쪽의 "교정한 내용" 패널에서 검증 루프가 찾은 문제와 교정 전·후 내용을 섹션별로 확인할 수 있습니다. 아래는 S1 섹션에 빠져 있던 상고심의 판단 내용을 보완한 예입니다.

![KorLawChestra 앱: 검증·교정 내역](./data/kor_law_chestra_img/step2_verification.png)

**③ 최종 보고서**: 서술마다 원문 근거가 번호로 연결되고, 상단에 자동 검증 결과(교정 건수, 인용 정확도)가 표시됩니다. 섹션마다 있는 "편집 및 재생성"으로 해당 섹션을 고쳐 다시 생성할 수 있습니다.

![KorLawChestra 앱: 원문 근거가 연결된 최종 보고서](./data/kor_law_chestra_img/step3_report.png)

이 튜토리얼에서는 Streamlit UI 없이 노트북에서 파이프라인을 단계별로 실행하며 각 단계의 산출물을 살펴봅니다.

## 2. 준비<a name="setup"></a>

### 2.1 KorLawChestra 내려받기

KorLawChestra는 pip 패키지가 아니므로 저장소를 내려받은 뒤 경로를 등록해 사용합니다. 아래 예제는 `pnpxai`와 `KorLawChestra`를 같은 상위 폴더에 두고 `pnpxai/tutorials`에서 실행한다고 가정합니다. 이 튜토리얼은 KorLawChestra 내부 모듈을 직접 호출하므로, 아래 버전으로 고정하는 것을 권장합니다.

```bash
git clone https://github.com/ETRI-XAINLP/KorLawChestra.git
git -C KorLawChestra checkout f3eb39f25062e86ce9dc1f72ad80be42c78bf179
```

### 2.2 패키지 설치

Python 3.10 이상이 필요합니다. Streamlit UI를 쓰지 않으므로 KorLawChestra의 `requirements.txt` 전체를 설치할 필요는 없습니다. 파이프라인 실행에는 `openai`만 있으면 되고, `datasets`는 예제 판례를 내려받는 데 씁니다.

```bash
pip install "openai>=1.40" datasets
```

### 2.3 LLM 추론 서버

KorLawChestra는 OpenAI 호환 `/v1` 엔드포인트를 호출합니다. 요청마다 vLLM·sglang 확장 파라미터(`chat_template_kwargs`)를 함께 보내므로 vLLM 또는 sglang 서버를 권장합니다. 개발 기준 컨텍스트 길이는 131,072입니다. 서버 설정은 KorLawChestra README의 "LLM 서버 실행" 절을 참고하세요.

```bash
# 예: vLLM
vllm serve <모델 경로 또는 이름> --max-model-len 131072 --port 10003
```

이 문서의 실행 결과는 `gpt-4.1`을 OpenAI로 호출해 생성했습니다.

### 2.4 환경 변수 설정과 모듈 등록

`a2a_app.llm.client` 모듈은 import되는 시점에 환경 변수를 읽어 LLM 클라이언트를 만듭니다. 따라서 **`a2a_app` 모듈을 import하기 전에** 환경 변수를 설정해야 합니다.


```python
import os
import sys

klc_dir = '../../KorLawChestra'  # KorLawChestra 저장소 경로

os.environ['API_BASE_URL'] = 'http://localhost:10003/v1'  # LLM 서버 주소
os.environ['MODEL_NAME'] = 'Qwen/Qwen3.6-35B-A3B-FP8'     # 서버에 등록된(served) 모델 이름
os.environ['OPENAI_API_KEY'] = 'EMPTY'                    # 로컬 서버는 임의 값
os.environ['MAX_MODEL_LEN'] = '131072'                    # 서버의 컨텍스트 길이
os.environ['LLM_SEED'] = '7'                              # 고정 시드 (재현성)

sys.path.insert(0, klc_dir)
```

### 2.5 서버 연결 확인

서버에 연결되지 않아도 이후 단계는 경고만 남기고 넘어갈 수 있으므로, 실행 전에 먼저 확인합니다.


```python
from a2a_app.llm import client as llm_client

served = [m.id for m in llm_client.client.models.list().data]
print('API_BASE_URL :', llm_client.API_BASE_URL)
print('served models:', served)
print('MODEL_NAME   :', llm_client.MODEL_NAME, 'OK' if llm_client.MODEL_NAME in served else '<- 서버에 없는 모델')
print('MAX_MODEL_LEN:', llm_client.MAX_MODEL_LEN)
```

**▼ 실행 결과**

    API_BASE_URL : https://api.openai.com/v1
    served models: ['omni-moderation-latest', 'gpt-5.4-mini', 'gpt-4o-2024-11-20', ...]
    MODEL_NAME   : gpt-4.1 OK
    MAX_MODEL_LEN: 131072


## 3. 판례 데이터 준비<a name="data"></a>

### 3.1 판례 불러오기

HuggingFace의 [한국 법률 공개 데이터(판례)](https://huggingface.co/datasets/joonhok-exo-ai/korean_law_open_data_precedents) 데이터셋(라이선스: OpenRAIL)에서 판례 한 건을 불러옵니다.

예제 판례는 **서울지방법원 2003. 7. 8. 선고 2003노4336 판결**입니다. 피고인이 뇌물공여의사표시와 여신전문금융업법위반으로 유죄를 선고받고 항소한 사건입니다. 항소심은 뇌물공여의사표시 부분의 항소이유는 배척하고 여신전문금융업법위반 부분의 항소이유는 받아들여, 원심을 파기하고 일부 유죄·일부 무죄를 선고했습니다.


```python
from datasets import load_dataset

DATASET_ID = 'joonhok-exo-ai/korean_law_open_data_precedents'
DATASET_REVISION = '0e2049bf3f3bae288b40e95a0553923d8d5246c0'  # 2026-10-11 버전
CASE_ID = 69530  # 판례정보일련번호

ds = load_dataset(
    DATASET_ID,
    revision=DATASET_REVISION,
    data_files='data/train-00000-of-00005.parquet',
    split='train',
)
record = ds.filter(lambda x: x == CASE_ID, input_columns='판례정보일련번호')[0]

# KorLawChestra 입력 형식: 판결문 전문은 'text', 나머지 메타데이터는 원래 필드명 그대로
case = dict(record)
case['text'] = case.pop('전문')

print(case['법원명'], case['사건번호'], case['선고일자'], case['사건명'])
print('판결문 길이:', len(case['text']), '자')
```

**▼ 실행 결과**

    서울지법 2003노4336 20030708 뇌물공여의사표시·여신전문금융업법위반
    판결문 길이: 4086 자


직접 준비한 판결문을 쓰려면 `{'text': 판결문 전문}` 형태의 dict를 만들면 됩니다. `사건번호`, `법원명`, `선고일자`, `참조조문`, `판결요지` 같은 메타데이터가 있으면 사건 정보와 법령 검증이 더 정확해집니다.

### 3.2 사건 헤더 생성

법원명·사건번호·선고일·심급 같은 사건 식별 정보는 메타데이터에서 코드로처리됩니다. 이 헤더는 이후 모든 프롬프트에 들어가고, 검증 단계에서 기준값으로 쓰입니다.


```python
from a2a_app.llm import prompts_new as pn

header = pn.build_case_header(case)
for key in ['official_citation', 'court_name', 'case_number', 'decision_date',
            'case_type', 'instance_label', 'lower_court_term']:
    print(f'{key:18s}: {header[key]}')
print('official_statutes :', pn.parse_official_statutes(header['official_statutes_raw']))
```

**▼ 실행 결과**

    official_citation : 서울지법 2003. 7. 8. 선고 2003노4336 판결
    court_name        : 서울지법
    case_number       : 2003노4336
    decision_date     : 2003. 7. 8.
    case_type         : 형사
    instance_label    : 항소심
    lower_court_term  : 원심
    official_statutes : ['여신전문금융업법 제2조 제5호', '여신전문금융업법 제70조 제2항 제3호']


### 3.3 규칙 기반 섹션 분리

섹션 분리 에이전트는 먼저 판결문의 표제(【주 문】, 【이 유】, 법령의 적용, 무죄부분 등)를 기준으로 원문을 그대로 잘라 섹션을 나눕니다. LLM은 주문을 구조화하는 데만 쓰이고, 표제를 찾지 못한 판결문만 LLM으로 섹션을 나눕니다. 아래는 에이전트가 내부에서 쓰는 분리 함수를 직접 호출한 결과입니다.


```python
from a2a_app.agents.workers import split_sections_by_markers

sections = split_sections_by_markers(case['text'])
for s in sections:
    print(f"{s['section_id']:16s} {len(s['text']):>5,}자  {s['title']}")

print('\n[주문]')
print(next(s['text'] for s in sections if s['section_id'] == 'SEC_ORDER'))
```

**▼ 실행 결과**

    SEC_ORDER          227자  주문
    SEC_REASON       3,083자  이유
    SEC_FACTS          347자  범죄사실 및 증거의 요지
    SEC_APPLIED_LAW    143자  법령의 적용
    SEC_ACQUITTAL      144자  무죄부분
    
    [주문]
    원심판결을 파기한다.
    피고인을 벌금 5,000,000원에 처한다.
    피고인이 위 벌금을 납입하지 아니하는 경우 40,000원을 1일로 환산한 기간 피고인을 노역장에 유치한다.
    원심판결 선고 전의 구금일수 65일을 위 벌금에 관한 노역장유치기간에 산입한다.
    압수된 한국은행 1만 원권 600매(증 제1호)를 몰수한다.
    위 벌금 상당액의 가납을 명한다.
    이 사건 공소사실 중 여신전문금융업법위반의 점은 각 무죄.


## 4. 실행 계획 수립<a name="plan"></a>

### 4.1 에이전트 Capability Card

각 워커 에이전트는 필요한 입력(`required_inputs`)과 산출물(`produces`)을 Capability Card로 공개합니다. PlanningAgent는 이 카드를 보고 실행 계획을 세웁니다.


```python
from a2a_app.agents import registry as R

for card in R.all_cards():
    inputs = ', '.join(card['required_inputs'])
    print(f"{card['name']:15s} {inputs:42s} -> {card['produces']:12s} {card['title']}")
```

**▼ 실행 결과**

    section         case_text                                  -> sections     ① 섹션 분리
    segment         sections                                   -> segments     ② 세그먼트 분리
    claim           segments                                   -> claims       ③ Claim 추출
    provenance      segments, claims                           -> provenance   ④ Provenance 매핑
    issue_map       segments, claims, provenance               -> issue_map    ⑤ 쟁점 지도
    legal_ref       sections, claims                           -> legal_refs   ⑥ 법령·선례
    report_planner  claims, issue_map, legal_refs              -> report_plan  ⑦ 보고서 플랜
    report          report_plan, claims, provenance, segments  -> report       ⑧ 보고서 작성


### 4.2 표준 실행 계획

카드의 입력·산출물 관계로부터 코드가 의존성을 계산한 표준 파이프라인입니다. PlanningAgent가 계획 수립에 실패하면 이 계획으로 대체합니다.


```python
from a2a_app.orchestrator.planner import default_plan

for t in default_plan().tasks:
    print(f"{t.task_id:>3s}  {t.agent:15s} <- {', '.join(t.depends_on) or '-'}")
```

**▼ 실행 결과**

     t1  section         <- -
     t2  segment         <- t1
     t3  claim           <- t2
     t4  provenance      <- t2, t3
     t5  issue_map       <- t2, t3, t4
     t6  legal_ref       <- t1, t3
     t7  report_planner  <- t3, t5, t6
     t8  report          <- t2, t3, t4, t7


### 4.3 PlanningAgent로 실행 계획 수립

Blackboard에 판결문과 사건 헤더를 넣고, PlanningAgent에게 보고서 목표를 전달해 실행 계획을 세웁니다. temperature를 0으로 두고 고정 시드를 쓰면(일관성 모드) 같은 판례에서 같은 결과를 얻을 수 있습니다.


```python
from a2a_app.core.blackboard import Blackboard
from a2a_app.core import schemas as S
from a2a_app.agents.workers import ART_CASE_TEXT
from a2a_app.orchestrator.planner import PlanningAgent

USER_GOAL = '법률 실무자를 위한 판례 해설 보고서'
TEMPERATURE = 0.0  # 일관성 모드

bb = Blackboard()
bb.set(ART_CASE_TEXT, case['text'])  # 판결문 전문
bb.set(S.ART_CASE_HEADER, header)    # 확정된 사건 헤더

plan = PlanningAgent().make_plan(
    bb, USER_GOAL, temperature=TEMPERATURE, max_tokens=2048,
    on_note=lambda msg, level: print(f'[{level}] {msg}'),
)

print(f'[{plan.plan_id}] {plan.goal}')
print('strategy:', plan.strategy)
for t in plan.tasks:
    deps = ', '.join(t.depends_on) or '-'
    print(f'{t.task_id:>3s}  {t.agent:15s} <- {deps:14s} {t.reason}')
```

**▼ 실행 결과**

    [PLAN_001] 법률 실무자를 위한 판례 해설 보고서를 정확하게 산출한다.
    strategy: 판례 원문을 구조화하고, 논증과 근거를 체계적으로 추출한 뒤, 보고서를 작성하고 반드시 검증을 거칩니다. 쟁점 지도 등 부가 분석은 생략하되, provenance와 검증 태스크는 필수로 포함하여 신뢰성을 확보합니다.
     t1  section         <- -              판례 원문을 표준 구조 섹션으로 분리하여 후속 분석의 기초를 마련합니다.
     t2  segment         <- t1             분리된 섹션을 논리적 세그먼트로 나누어 세부 분석이 가능하도록 합니다.
     t3  claim           <- t2             각 세그먼트에서 핵심 논증(Claim)을 추출하여 판례의 주요 판단을 구조화합니다.
     t4  provenance      <- t2, t3         추출된 Claim의 근거가 되는 원문 세그먼트를 정확히 매핑하여 인용의 신뢰성을 높입니다.
     t5  issue_map       <- t2, t3, t4
     t6  legal_ref       <- t1, t3
     t7  report_planner  <- t3, t5, t6
     t8  report          <- t2, t3, t4, t7 구조화된 논증과 근거를 바탕으로 최종 판례 해설 보고서를 작성합니다.


## 5. 계획 실행<a name="execute"></a>

Executor는 의존성이 충족된 태스크부터 실행합니다. 태스크가 실패하면 PlanningAgent가 재시도·건너뛰기·재계획 중 하나를 결정합니다. 진행 상황은 Streamlit UI 대신 `ExecutionEvents`를 상속해 출력합니다.


```python
import time
from a2a_app.orchestrator.executor import Executor, ExecutionEvents


class PrintEvents(ExecutionEvents):
    """실행 과정을 콘솔에 출력합니다."""

    def task_started(self, task):
        self.t0 = time.time()
        print(f'[시작] {task.task_id} {task.agent}')

    def task_note(self, task, message, level):
        print(f'       ({level}) {message}')

    def task_finished(self, task, result):
        print(f'[완료] {task.task_id} {task.agent} ({time.time() - self.t0:.1f}s)')

    def task_failed(self, task, error):
        print(f'[실패] {task.task_id} {task.agent}: {error[:200]}')

    def task_skipped(self, task, reason):
        print(f'[건너뜀] {task.task_id} {task.agent}: {reason}')

    def replan_decision(self, task, decision):
        print(f"       재계획 결정: {decision.get('decision')} ({decision.get('reason')})")


MAX_TOKENS = 65000  # 출력 토큰 상한. 프롬프트가 길면 컨텍스트 한도에 맞춰 자동으로 줄어듭니다.

Executor(temperature=TEMPERATURE, max_tokens=MAX_TOKENS).run(plan, bb, PrintEvents())
print('\n상태  :', {t.agent: t.status for t in plan.tasks})
print('산출물:', bb.keys())
```

**▼ 실행 결과**

    [시작] t1 section
           (info) 섹션은 규칙 기반으로 분리(원문 그대로) — LLM은 주문/verdict만 추출해 속도↑
    [완료] t1 section (5.2s)
    [시작] t2 segment
    [완료] t2 segment (11.9s)
    [시작] t3 claim
    [완료] t3 claim (9.5s)
    [시작] t4 provenance
    [완료] t4 provenance (10.3s)
    [시작] t5 issue_map
    [완료] t5 issue_map (7.8s)
    [시작] t6 legal_ref
    [완료] t6 legal_ref (6.6s)
    [시작] t7 report_planner
    [완료] t7 report_planner (4.2s)
    [시작] t8 report
    [완료] t8 report (17.1s)
    
    상태  : {'section': 'done', 'segment': 'done', 'claim': 'done', 'provenance': 'done', 'issue_map': 'done', 'legal_ref': 'done', 'report_planner': 'done', 'report': 'done'}
    산출물: ['case_text', 'case_header', 'verdict', 'sections', 'segments', 'claims', 'provenance', 'issue_map', 'legal_refs', 'report_plan', 'report']


## 6. 중간 산출물: 결론의 근거 추적<a name="artifacts"></a>

모든 산출물은 Blackboard에 JSON으로 남습니다. 이를 따라가면 보고서의 결론이 어떤 판단과 원문 구간에서 나왔는지 확인할 수 있습니다.

### 6.1 판결 결과(verdict)

주문을 구조화한 결과입니다. 보고서는 결론을 서술할 때 이 값을 사용합니다.


```python
import json

print(json.dumps(bb.get(S.ART_VERDICT), ensure_ascii=False, indent=2))
for g in (bb.get(S.ART_SECTIONS) or {}).get('appeal_grounds', []):
    print(f"[항소이유] {g.get('ground')} -> {g.get('resolution')}")
```

**▼ 실행 결과**

    {
      "reversal": true,
      "reversal_scope": "partial",
      "remand": false,
      "sentence": "벌금 5,000,000원",
      "detention_credit_days": 65,
      "guilty_counts": [
        "뇌물공여의사표시"
      ],
      "acquitted_counts": [
        "여신전문금융업법위반"
      ],
      "dismissed_counts": [],
      "source_quotes": [
        "원심판결을 파기한다.",
        "피고인을 벌금 5,000,000원에 처한다.",
        "피고인이 위 벌금을 납입하지 아니하는 경우 40,000원을 1일로 환산한 기간 피고인을 노역장에 유치한다.",
        "원심판결 선고 전의 구금일수 65일을 위 벌금에 관한 노역장유치기간에 산입한다.",
        "압수된 한국은행 1만 원권 600매(증 제1호)를 몰수한다.",
        "위 벌금 상당액의 가납을 명한다.",
        "이 사건 공소사실 중 여신전문금융업법위반의 점은 각 무죄."
      ]
    }
    [항소이유] 사실오인(뇌물공여의사표시) -> reject
    [항소이유] 사실오인(여신전문금융업법위반) -> accept
    [항소이유] 양형부당 -> not_decided


### 6.2 Claim과 원문 근거(Provenance)

Claim은 판결의 핵심 판단이고, Provenance는 각 Claim의 근거가 되는 원문 구간입니다. 근거는 세그먼트 ID와 원문 부분 문자열(`match_text`)로 기록되며, `citation_status`로 그 문자열이 실제 원문에 있는지 코드로 확인할 수 있습니다. 결과는 `exact`(일치), `spacing`(띄어쓰기만 다름), `missing`(원문에 없음) 중 하나입니다.


```python
from a2a_app.agents.workers import citation_status


def evidence_text(ev):
    """evidence에서 (인용 문자열, 등장 순번)을 꺼냅니다."""
    span = ev.get('span')
    if isinstance(span, dict):
        text, occurrence = span.get('match_text'), span.get('occurrence')
    else:
        text, occurrence = span, None
    text = ev.get('match_text') or text or ''
    return text.strip(), ev.get('occurrence') or occurrence or 1


seg_text = {s.get('seg_id'): s.get('text', '') for s in (bb.get(S.ART_SEGMENTS) or {}).get('segments', [])}
provenance = {p.get('claim_id'): p for p in (bb.get(S.ART_PROVENANCE) or {}).get('provenance', [])}

for c in (bb.get(S.ART_CLAIMS) or {}).get('claims', []):
    p = provenance.get(c.get('claim_id'), {})
    print(f"[{c.get('claim_id')}] ({c.get('type')}) {c.get('text')}")
    print(f"    근거 수준: {p.get('overall_support_level', '-')}")
    for ev in p.get('evidences', []):
        quote, occurrence = evidence_text(ev)
        status = citation_status(seg_text.get(ev.get('seg_id'), ''), quote, occurrence) if quote else '-'
        print(f"    - {ev.get('seg_id')} {ev.get('relation')} [{status}] {quote[:60]}")
```

**▼ 실행 결과**

    [claim_1] (disposition) 원심판결을 파기한다.
        근거 수준: strong
        - reason_7 supported [exact] 따라서 피고인의 항소는 이유 있으므로 형사소송법 제364조 제6항에 의하여 원심판결을 파기하고, 변론을 거쳐
    [claim_2] (disposition) 피고인을 벌금 5,000,000원에 처한다.
        근거 수준: strong
        - order_2 quoted [exact] 피고인을 벌금 5,000,000원에 처한다.
    [claim_3] (holding) 이 사건 공소사실 중 여신전문금융업법위반의 점은 각 무죄.
        근거 수준: strong
        - order_7 quoted [exact] 이 사건 공소사실 중 여신전문금융업법위반의 점은 각 무죄.
        - acq_1 supported [exact] 파기사유에서 본 바와 같이 위 공소사실은 범죄사실의 증명이 없는 경우에 해당하므로 형사소송법 제325조 후단
    [claim_4] (issue_fact) 피고인은 경찰관에게 100만 원권 돈다발 6개를 제시하며 뇌물공여의 의사를 표시하였다.
        근거 수준: strong
        - fact_1 supported [exact] 피고인이 운영하는 주식회사 한솔금은 사무실에서 피고인에 대한 여신전문금융업법위반 혐의를 포착하여 그 곳 금고
        - reason_2 supported [exact] 피고인은 여신전문금융업법위반의 혐의를 포착하고 금고 안에 무엇이 들어 있는지 확인하고자 금고문을 열어 줄 것
    [claim_5] (evidence_eval) 공소외 1, 공소외 2 작성의 각 진술서는 뇌물공여의사표시 사실을 인정하기에 충분하다.
        근거 수준: strong
        - reason_2 supported [exact] 특히 공소외 1, 공소외 2 작성의 각 진술서의 각 기재에 의하면, 피고인은 여신전문금융업법위반의 혐의를 포
        - fact_2 supported [exact] 1. 공소외 1, 공소외 2 작성의 각 진술서
    [claim_6] (legal_principle) 여신전문금융업법 제70조 제2항 제3호의 '신용카드에 의한 거래를 대행시킨다'는 것은 결제대행업체가 신용카드회원으로부터 신용카드를 제시받아 결제하도록 하는 것을 말한다.
        근거 수준: strong
        - reason_4 supported [exact] 여기에서 ‘신용카드에 의한 거래를 대행시킨다’는 것은 같은 법 제2조 제5호가 ‘신용카드가맹점’의 정의를 ㉮
    [claim_7] (reviewing_court_rationale) 피고인은 금을 매입하는 형태를 취하였으므로 '물품의 판매 또는 용역의 제공 등을 가장한 것'에 해당될 여지가 없다.
        근거 수준: strong
        - reason_5 supported [exact] 피고인은 공소외 3 등 고객들로부터 금을 교부받고, 동인들에게 그 금의 수량에 따라 금원을 지급하였다는 것으
    [claim_8] (reviewing_court_rationale) 피고인이 신용카드에 의한 거래를 하거나 대행시킨 것에 해당될 여지도 없다.
        근거 수준: strong
        - reason_5 supported [exact] 또한 공소사실 기재에 의하면 위 고객들과 신용카드에 의하여 거래를 한 당사자는 주식회사 케이에프골드이지 피고
    [claim_9] (reviewing_court_rationale) 피고인이 케이에프골드와 사전 공모하였다고 볼 증거는 없다.
        근거 수준: strong
        - reason_5 supported [exact] 기록을 살펴보아도 피고인이 위 회사와 위와 같은 사전 공모하에 위와 같은 행위를 하였다고 볼 증거는 없다.
    [claim_10] (error_of_law) 원심은 사실을 오인하였거나 여신전문금융업법의 법리를 오해한 잘못을 저질렀다.
        근거 수준: strong
        - reason_6 quoted [exact] 이와 달리 유죄를 선고한 원심은 사실을 오인하였거나 여신전문금융업법의 법리를 오해한 잘못을 저질렀다 할 것이


### 6.3 쟁점 지도

쟁점마다 법원이 상소인의 주장을 어떻게 처리했는지(인용·기각 등)와 관련 Claim을 정리합니다.


```python
from a2a_app.core.schemas import RESOLUTION_LABELS

issue_map = bb.get(S.ART_ISSUE_MAP) or {}
print('핵심 쟁점:', issue_map.get('main_issue'))
for issue in issue_map.get('issues', []):
    resolution = RESOLUTION_LABELS.get(issue.get('resolution'), issue.get('resolution'))
    print(f"\n[{issue.get('issue_id')}] {issue.get('title')} ({resolution})")
    print(f"    {issue.get('description')}")
    print(f"    관련 claim: {', '.join(issue.get('related_claims') or [])}")
```

**▼ 실행 결과**

    핵심 쟁점: 여신전문금융업법위반 공소사실이 법리 및 사실에 비추어 무죄로 판단될 수 있는지 여부
    
    [I1] 여신전문금융업법위반 무죄 판단 (인용)
        피고인은 여신전문금융업법위반 공소사실에 대해, 금을 매입하는 형태를 취하였으므로 '물품의 판매 또는 용역의 제공 등을 가장한 것'에 해당하지 않고, 신용카드에 의한 거래의 당사자나 결제대행업체도 아니며, 케이에프골드와의 사전 공모도 인정되지 않는다고 주장하였다. 서울지법은 피고인이 여신전문금융업법 제70조 제2항 제3호의 구성요건에 해당하지 않고, 범죄사실의 증명이 없으므로 무죄를 선고하였다.
        관련 claim: claim_3, claim_6, claim_7, claim_8, claim_9, claim_10
    
    [I2] 뇌물공여의사표시 유죄 인정 (기각)
        피고인은 경찰관에게 100만 원권 돈다발 6개를 제시하며 뇌물공여의 의사를 표시한 사실이 없다고 주장하였다. 서울지법은 공소외 1, 2의 진술서 등 증거에 의해 피고인의 뇌물공여의사표시 사실을 충분히 인정할 수 있으므로 피고인의 주장을 배척하고 유죄로 판단하였다.
        관련 claim: claim_4, claim_5


### 6.4 법령·선례

조문 본문은 생성하지 않습니다. 판결문이나 공식 참조조문·참조판례에서 근거를 찾지 못한 조문과 선례는 후처리에서 제거됩니다.


```python
refs = bb.get(S.ART_LEGAL_REFS) or {}
for s in refs.get('statutes', []):
    print(f"[법령] {s.get('citation')} ({s.get('origin')}): {s.get('usage_in_case')}")
for p in refs.get('precedents', []):
    print(f"[선례] {p.get('citation')} ({p.get('relation')}): {p.get('relevance')}")
for d in refs.get('doctrines', []):
    print(f"[법리] {d.get('name')}: {d.get('statement')}")
```

**▼ 실행 결과**

    [법령] 여신전문금융업법 제2조 제5호 (official_reference): 여신전문금융업법 제70조 제2항 제3호의 '신용카드에 의한 거래를 대행시킨다'의 의미 해석의 근거로 참조되었다.
    [법령] 여신전문금융업법 제70조 제2항 제3호 (official_reference): 피고인의 행위가 여신전문금융업법 제70조 제2항 제3호의 구성요건에 해당하는지 여부가 쟁점이 되었으나, 법원은 해당 조항의 요건에 해당하지 않는다고 판단하여 무죄를 선고하였다.
    [법령] 형법 제133조 제1항 (applied_law_section): 뇌물공여의사표시 부분에 대한 벌금형의 법적 근거로 적용되었다.
    [법령] 형법 제129조 (applied_law_section): 뇌물공여의사표시 부분에 대한 벌금형의 법적 근거로 적용되었다.
    [법령] 형법 제70조 (applied_law_section): 벌금 미납 시 노역장 유치의 근거로 적용되었다.
    [법령] 형법 제69조 제2항 (applied_law_section): 벌금 미납 시 노역장 유치의 기간 산정 근거로 적용되었다.
    [법령] 형법 제57조 (applied_law_section): 미결구금일수 산입의 근거로 적용되었다.
    [법령] 형법 제134조 전문 (applied_law_section): 몰수의 근거로 적용되었다.
    [법령] 형사소송법 제334조 제1항 (applied_law_section): 가납명령의 근거로 적용되었다.
    [법령] 형사소송법 제325조 후단 (body_mention): 여신전문금융업법위반 공소사실에 대해 범죄사실의 증명이 없는 경우에 해당하여 무죄를 선고하는 근거로 적용되었다.
    [법리] 여신전문금융업법 제70조 제2항 제3호의 '신용카드에 의한 거래를 대행시킨다'의 의미: 여기에서 ‘신용카드에 의한 거래를 대행시킨다’는 것은 같은 법 제2조 제5호가 ‘신용카드가맹점’의 정의를 ㉮ 신용카드업자와의 계약에 따라 신용카드회원·직불카드회원 또는 선불카드소지자(이하 ‘신용카드회원 등’이라 한다)에 대하여 신용카드·직불카드 또는 선불카드(이하 ‘신용카드 등’이라 한다)에 의한 거래에 의하여 물품의 판매 또는 용역의 제공 등을 하는 자, ㉯ 신용카드업자와의 계약에 따라 신용카드회원등에게 물품의 판매 또는 용역의 제공 등을 하는 자를 위하여 신용카드등에 의한 거래를 대행하는 자(이하 ‘결제대행업체’라 한다)로 규정하고 있는 점에 비추어 보면 물품을 판매하거나 용역을 제공하고 결제대행업체로 하여금 신용카드회원으로부터 신용카드를 제시받아 결제하도록 하는 것을 말한다고 할 것이다.
    [법리] 여신전문금융업법 제70조 제2항 제3호의 적용범위에 관한 법리: 피고인은 공소외 3 등 고객들로부터 금을 교부받고, 동인들에게 그 금의 수량에 따라 금원을 지급하였다는 것으로서, 피고인이 고객들로부터 금을 매입하는 형태를 취하고 있으므로 피고인이 여신전문금융업법 제70조 제2항 제3호에서 말하는 ‘물품의 판매 또는 용역의 제공 등을 가장한’ 것에 해당될 여지가 없고, 또한 공소사실 기재에 의하면 위 고객들과 신용카드에 의하여 거래를 한 당사자는 주식회사 케이에프골드이지 피고인이 아니라는 것이고, 주식회사 케이에프골드가 피고인을 위한 여신전문금융업법상의 결제대행업체라고 볼 수도 없으므로 피고인이 위 규정에서 말하는 ‘신용카드에 의한 거래를 하거나 신용카드에 의한 거래를 대행시킨’ 것에 해당될 여지도 없다.


## 7. 보고서 검증·교정<a name="verify"></a>

보고서 초안은 검증 루프(Act-Evaluate-Refine)를 거칩니다.

1. 규칙기반 게이트가 원문을 그대로 옮긴 문장, 반복 문장, 본문에 끼워 넣은 선례 표기를 제거합니다.
2. 검증 에이전트가 판결 결과와의 정합성, 법원 호칭, 법리 환각, 누락 등을 점검합니다. 인용 무결성·원문 전사·조문 환각은 LLM 판단 대신 코드가 원문과 직접 대조한 결과를 씁니다.
3. 위반이 있는 섹션만 다시 생성하고 재검증합니다(최대 2라운드).

### 7.1 검증 루프 실행


```python
import copy
from a2a_app.orchestrator import review

assert bb.has(S.ART_REPORT), '보고서가 생성되지 않았습니다. 5절의 실행 로그를 확인하세요.'

# 교정 전 보고서 스냅샷 (검증 루프는 이 스냅샷과 비교해 실제로 바뀐 교정만 기록합니다)
bb.set(S.ART_REPORT_PRE, copy.deepcopy(bb.get(S.ART_REPORT)))

verify = review.run_review_loop(
    bb, temperature=TEMPERATURE, max_tokens=6000,
    on_note=lambda msg, level: print(f'[{level}] {msg}'),
)
```

**▼ 실행 결과**

    [warning] 위반/전사 2개 섹션 교정 (round 1)
    [warning] 위반/전사 2개 섹션 교정 (round 2)


### 7.2 검증 결과와 교정 내역

`applied_fixes`는 검증 과정에서 실제로 내용이 바뀐 섹션의 교정 내역이고, `findings`는 최종 보고서에 남은 지적입니다. `source`가 `code`인 지적은 코드가 원문과 대조해 찾은 것입니다.


```python
findings = verify.get('findings', [])
applied = verify.get('applied_fixes', [])
print('통과:', bool(verify.get('passed')) and not findings)
print('지표:', verify.get('metrics'))

print('\n[교정 내역]')
for fix in applied:
    print(f"- {fix.get('sec_id')} {fix.get('check')}: {fix.get('problem')}")
    print(f"    -> {fix.get('reason')}")

print('\n[남은 지적]')
for f in findings:
    print(f"- {f.get('sec_id')} {f.get('severity')}/{f.get('check')} ({f.get('source', 'llm')}): {f.get('found')}")
```

**▼ 실행 결과**

    통과: False
    지표: {'citation_exact_match_rate': 1.0, 'statute_coverage_rate': 1.0, 'verdict_accuracy': 'pass', 'court_reference_accuracy': 'pass'}
    
    [교정 내역]
    - S0 coverage_gap: 서울지법은 원심판결을 일부 파기하고, 뇌물공여의사표시 부분에 대해 벌금 5,000,000원을 선고하였다. 여신전문금융업법위반 공소사실은 무죄로 판단되었다. 본 사건의 핵심 쟁점은 여신전문금융업법상 거래의 실질과 결제대행의 주체에 관한 해석, 그리고 뇌물공여의사표시 사실인정의 증거기준에 있다.
        -> S0 결론 요약에 노역장 유치, 미결구금일수 산입, 몰수, 가납명령 등 판결 주문의 모든 주요 처분 내용을 포함하여 재작성하시오.
    - S2 coverage_gap: 한편, 뇌물공여의사표시 부분에 대해서는 공소외 1, 2의 진술서 등 증거에 의해 피고인이 경찰관에게 돈다발을 제시하며 뇌물공여의 의사를 표시한 사실이 충분히 인정된다고 판단하였다.
        -> S2에서 뇌물공여의사표시 유죄 판단 근거와 함께, 노역장 유치, 미결구금일수 산입, 몰수, 가납명령 등 판결 주문의 처분 근거와 내용을 추가하여 재작성하시오.
    - S0 verdict_consistency: 서울지법은 원심판결을 일부 파기하고, 뇌물공여의사표시 부분에 대해 벌금 5,000,000원을 선고하였다. 피고인이 벌금을 납입하지 않을 경우 40,000원을 1일로 환산하여 노역장에 유치하도록 하였으며, 원심판결 선고 전의 구금일수 65일을 노역장유치기간에 산입하였다. 압수된 한국은행 1만 원권 600매는 몰수하고, 벌금 상당액의 가납을 명하였다. 여신전문금융업법위반 공소사실은 범죄사실의 증명이 없다고 보아 무죄로 판단하였다.
        -> S0 결론에서 여신전문금융업법위반은 무죄, 뇌물공여의사표시는 유죄(벌금 5,000,000원)로 각각 판단되었음을 명확히 구분하여 서술하고, 원심판결이 일부 파기된 점을 분명히 밝히시오.
    
    [남은 지적]


`[남은 지적]`은 교정을 마친 최종 보고서에 남아 있는 지적(`findings`)이며, 비어 있으면 최종 보고서에서 확인된 위반이 없다는 뜻입니다.

이 실행에서 `통과`가 `False`로 나온 것은 마지막 재검증에서 LLM이 S0·S2 섹션에 '양형부당 주장이 배척된 사실이 빠졌다'는 지적 2건을 냈기 때문입니다. 하지만 이 판결은 원심판결을 파기하면서 양형부당 주장은 판단하지 않았고(6.1의 `not_decided`), 선고형은 이미 보고서 본문에 있습니다. KorLawChestra는 선고형이 본문에 있음을 코드로 확인하면 선고형과 관련된 누락 지적을 오탐으로 보고 `findings`에서 제외하므로, 이 두 지적은 `[남은 지적]`에 나오지 않습니다. 제외되기 전의 LLM 지적은 `verify['violations']`에서 볼 수 있습니다.

### 7.3 교정 전/후 비교


```python
def section_texts(report):
    """섹션별 본문 텍스트를 모읍니다."""
    texts = {}
    for sec in (report or {}).get('sections', []):
        parts = []
        for blk in sec.get('content_blocks', []):
            parts.append(blk.get('text') or '')
            parts += [it.get('text', '') for it in blk.get('items') or []]
        texts[sec.get('sec_id')] = ' '.join(p for p in parts if p)
    return texts


before = section_texts(bb.get(S.ART_REPORT_PRE))
after = section_texts(bb.get(S.ART_REPORT))
for sec_id, text in after.items():
    if ''.join(text.split()) != ''.join(before.get(sec_id, '').split()):
        print(f'=== {sec_id} ===')
        print('[교정 전]', before.get(sec_id, '')[:300])
        print('[교정 후]', text[:300], '\n')
```

**▼ 실행 결과**

    === S0 ===
    [교정 전] 서울지법은 원심판결을 일부 파기하고, 뇌물공여의사표시 부분에 대해 벌금 5,000,000원을 선고하였다. 여신전문금융업법위반 공소사실은 무죄로 판단되었다. 본 사건의 핵심 쟁점은 여신전문금융업법상 거래의 실질과 결제대행의 주체에 관한 해석, 그리고 뇌물공여의사표시 사실인정의 증거기준에 있다. 실무적으로는 유사 사안에서 거래형태의 실질과 사전 공모의 입증, 진술서의 증명력에 대한 엄격한 판단이 요구된다.
    [교정 후] 서울지법은 원심판결을 일부 파기하였다. 뇌물공여의사표시 부분에 대해서는 유죄로 인정하여 피고인에게 벌금 5,000,000원을 선고하였고, 벌금 미납 시 노역장 유치 및 미결구금일수 65일 산입, 압수물 몰수, 벌금 가납을 명하였다. 반면, 여신전문금융업법위반 공소사실은 범죄사실의 증명이 없다고 보아 무죄로 판단하였다. 본 사건의 핵심 쟁점은 여신전문금융업법상 거래 구조와 결제대행 주체의 해석, 그리고 뇌물공여의사표시 사실인정의 증거기준에 있다. 실무적으로는 거래형태의 실질, 사전 공모 입증, 진술서 증명력에 대한 엄격한 판단이 요구
    
    === S2 ===
    [교정 전] 서울지법은 여신전문금융업법 제70조 제2항 제3호의 '신용카드에 의한 거래를 대행시킨다'는 의미를 결제대행업체가 신용카드회원으로부터 신용카드를 제시받아 결제하도록 하는 것으로 해석하였다. 이 조항의 적용범위는 실질적 거래주체와 결제대행의 구조에 따라 엄격히 한정된다고 보았다. 이 사건에서 피고인은 고객들로부터 금을 매입하는 형태를 취하였고, 신용카드 거래의 당사자는 케이에프골드로 확인되었다. 피고인이 결제대행업체로서 신용카드 거래를 대행하거나, 물품의 판매 또는 용역의 제공을 가장한 행위를 하였다고 볼 수 없으며, 케이에프골드와의
    [교정 후] 서울지법은 뇌물공여의사표시 혐의에 대해, 피고인과 변호인이 사실오인을 주장하였으나, 공소외 1, 2의 진술서 등 증거에 의해 피고인이 경찰관에게 100만 원권 돈다발 6개를 제시하며 뇌물공여의 의사를 표시한 사실이 충분히 인정된다고 판단하였다. 이에 따라 피고인 및 변호인의 주장은 받아들여지지 않았고, 유죄가 인정되어 벌금 5,000,000원이 선고되었다. 벌금형이 선고됨에 따라, 피고인이 벌금을 납입하지 않을 경우 40,000원을 1일로 환산하여 노역장에 유치하도록 하였고, 원심판결 선고 전의 구금일수 65일을 노역장유치기간에 산


## 8. 최종 보고서<a name="report"></a>

보고서 JSON을 Markdown으로 변환해 출력합니다. 문단마다 붙은 원문 인용은 번호로 표시하고, 원문에서 확인되지 않는 인용(`missing`)은 표시하지 않습니다.


```python
from IPython.display import Markdown, display


def report_to_markdown(bb):
    report = bb.get(S.ART_REPORT) or {}
    header = bb.get(S.ART_CASE_HEADER) or {}
    seg_text = {s.get('seg_id'): s.get('text', '') for s in (bb.get(S.ART_SEGMENTS) or {}).get('segments', [])}

    lines, notes = [f"### {report.get('title') or '판례 해설 보고서'}"], []
    if report.get('subtitle'):
        lines.append(f"*{report['subtitle']}*")
    if header.get('official_citation'):
        lines.append(f"`{header['official_citation']}`")
    for sec in report.get('sections', []):
        lines.append(f"\n#### {sec.get('title') or sec.get('sec_id')}\n")
        for blk in sec.get('content_blocks', []):
            quotes = []
            for cit in blk.get('citations') or []:
                for ev in cit.get('evidence') or []:
                    quote, occurrence = evidence_text(ev)
                    if quote and citation_status(seg_text.get(ev.get('seg_id'), ''), quote, occurrence) != 'missing':
                        quotes.append(f"{ev.get('seg_id')}: “{' '.join(quote.split())}”")
            mark = ''
            if quotes:
                notes.append(' / '.join(dict.fromkeys(quotes)))
                mark = f' [{len(notes)}]'
            if blk.get('type') in ('bullet_list', 'checklist'):
                items = blk.get('items') or []
                lines += [f"- {it.get('text', '')}{mark if i == 0 else ''}" for i, it in enumerate(items)]
            elif blk.get('type') == 'callout_box':
                lines.append(f"> {blk.get('text', '')}{mark}")
            else:
                lines.append(f"{blk.get('text', '')}{mark}")
            lines.append('')
    if notes:
        lines.append('#### 원문 인용\n')
        lines += [f'{i}. {note}' for i, note in enumerate(notes, 1)]
    return '\n'.join(lines)


display(Markdown(report_to_markdown(bb)))
```

**▼ 실행 결과**

아래는 위 코드가 출력한 최종 보고서 예시입니다.

### 여신전문금융업법위반 무죄 및 뇌물공여의사표시 유죄 판단의 법리와 실무적 함의
`서울지법 2003. 7. 8. 선고 2003노4336 판결`

#### 개요 및 핵심 결론

> 서울지법은 원심판결을 일부 파기하였다. 뇌물공여의사표시 부분에 대해서는 유죄로 인정하여 피고인에게 벌금 5,000,000원을 선고하였고, 벌금 미납 시 노역장 유치 및 미결구금일수 65일 산입, 압수물 몰수, 벌금 가납을 명하였다. 반면, 여신전문금융업법위반 공소사실은 범죄사실의 증명이 없다고 보아 무죄로 판단하였다. 본 사건의 핵심 쟁점은 여신전문금융업법상 거래 구조와 결제대행 주체의 해석, 그리고 뇌물공여의사표시 사실인정의 증거기준에 있다. 실무적으로는 거래형태의 실질, 사전 공모 입증, 진술서 증명력에 대한 엄격한 판단이 요구된다. [1]


#### 사건 배경 및 쟁점

피고인은 주식회사 한솔금은을 운영하며, 금을 매입하는 과정에서 여신전문금융업법위반 및 뇌물공여의사표시 혐의로 기소되었다. 사건은 피고인이 경찰관에게 금고 내 금품을 확인받는 과정에서 돈다발을 제시하며 뇌물공여의 의사를 표시한 사실과, 신용카드 결제 구조를 이용한 자금 융통 행위가 여신전문금융업법 위반에 해당하는지 여부가 쟁점이 되었다.

원심은 여신전문금융업법위반과 뇌물공여의사표시 모두를 유죄로 인정하고 징역형 및 몰수를 선고하였다. 이에 피고인과 변호인은 사실오인 및 양형부당을 이유로 항소하였으며, 서울지법은 여신전문금융업법위반 부분의 법리 및 사실 판단, 뇌물공여의사표시 사실인정의 증거기준을 주요 쟁점으로 삼아 심리하였다.


#### 법원의 판단 및 법리

서울지법은 뇌물공여의사표시 혐의에 대해, 피고인과 변호인이 사실오인을 주장하였으나, 공소외 1, 2의 진술서 등 증거에 의해 피고인이 경찰관에게 100만 원권 돈다발 6개를 제시하며 뇌물공여의 의사를 표시한 사실이 충분히 인정된다고 판단하였다. 이에 따라 피고인 및 변호인의 주장은 받아들여지지 않았고, 유죄가 인정되어 벌금 5,000,000원이 선고되었다. [2]

벌금형이 선고됨에 따라, 피고인이 벌금을 납입하지 않을 경우 40,000원을 1일로 환산하여 노역장에 유치하도록 하였고, 원심판결 선고 전의 구금일수 65일을 노역장유치기간에 산입하였다. 또한, 압수된 한국은행 1만 원권 600매는 몰수하고, 벌금 상당액의 가납을 명하였다. 이러한 처분은 형법 및 형사소송법 관련 조항에 근거한 것이다. [3]

여신전문금융업법위반 공소사실에 대해서는, 서울지법은 피고인이 금을 매입하는 형태를 취하였고 신용카드 거래의 당사자나 결제대행업체에 해당하지 않으며, 케이에프골드와의 사전 공모도 인정되지 않는다고 보았다. 이에 따라 해당 부분은 범죄사실의 증명이 없으므로 무죄로 판단하였고, 원심의 사실오인 및 법리오해를 이유로 원심판결을 파기하였다. [4]


#### 판단의 사정범위 및 한계

- 파기·무죄 부분: 여신전문금융업법위반 — 이 부분에 한하여 무죄로 판단되었다.
- 유지·유죄 부분: 뇌물공여의사표시 — 유죄가 그대로 유지되었다 (관련 항소이유는 배척됨: 뇌물공여의사표시 유죄 인정).
- 이 판결은 여신전문금융업법위반의 무죄가 뇌물공여의사표시의 성립까지 부정함을 의미하지 않는다. 즉 참가자의 전면적 면책으로 읽어서는 안 된다.


#### 실무적 시사점

- 여신전문금융업법위반 공소사실에서는 거래의 실질적 구조와 결제대행의 주체, 사전 공모의 입증이 엄격히 요구된다. [5]
- 뇌물공여의사표시 범죄에서는 진술서 등 간접증거만으로도 사실인정이 가능하므로, 증거의 신빙성에 대한 다각적 검토가 중요하다.
- 신용카드 결제 구조를 이용한 자금 융통 행위가 모두 여신전문금융업법위반에 해당하는 것은 아니며, 구성요건 해당성 판단에 있어 구체적 사실관계 분석이 필수적이다.

#### 원문 인용

1. order_1: “원심판결을 파기한다.” / order_2: “피고인을 벌금 5,000,000원에 처한다.” / order_7: “이 사건 공소사실 중 여신전문금융업법위반의 점은 각 무죄.” / order_3: “피고인이 위 벌금을 납입하지 아니하는 경우 40,000원을 1일로 환산한 기간 피고인을 노역장에 유치한다.” / order_4: “원심판결 선고 전의 구금일수 65일을 위 벌금에 관한 노역장유치기간에 산입한다.” / order_5: “압수된 한국은행 1만 원권 600매(증 제1호)를 몰수한다.” / order_6: “위 벌금 상당액의 가납을 명한다.”
2. fact_1: “피고인은 2003. 3. 11. 15:10경 서울 종로구 봉익동 23 보석빌딩 203호에 있는 피고인이 운영하는 주식회사 한솔금은 사무실에서 피고인에 대한 여신전문금융업법위반 혐의를 포착하여 그 곳 금고 안에 무엇이 들어있는지 확인하고자 금고문을 열어줄 것을 요구하는 강서경찰서 수사과 경장 공소외 1에게 1백만 원권 돈 다발 6개를 들어 "이걸 가져가시고 없던 것으로 해 주십시오, 한 번만 봐 주십시오."라고 말하여 경찰관의 직무에 관하여 뇌물공여의 의사를 표시하였다.” / reason_2: “특히 공소외 1, 공소외 2 작성의 각 진술서의 각 기재에 의하면, 피고인은 여신전문금융업법위반의 혐의를 포착하고 금고 안에 무엇이 들어 있는지 확인하고자 금고문을 열어 줄 것을 요구하는 강서경찰서 수사과 경장 공소외 1에게 100만 원권 돈다발 6개를 제시하며 "이걸 가져가시고 없던 것으로 해 주십시오. 한번 만 봐 주십시오."라고 말하여 경찰관의 직무에 관하여 뇌물공여의 의사표시를 한 사실을 충분히 인정할 수 있으므로 위 주장은 이유가 없다.” / fact_2: “1. 공소외 1, 공소외 2 작성의 각 진술서”
3. order_2: “피고인을 벌금 5,000,000원에 처한다.” / order_3: “피고인이 위 벌금을 납입하지 아니하는 경우 40,000원을 1일로 환산한 기간 피고인을 노역장에 유치한다.” / order_4: “원심판결 선고 전의 구금일수 65일을 위 벌금에 관한 노역장유치기간에 산입한다.” / order_5: “압수된 한국은행 1만 원권 600매(증 제1호)를 몰수한다.” / order_6: “위 벌금 상당액의 가납을 명한다.”
4. reason_5: “피고인은 공소외 3 등 고객들로부터 금을 교부받고, 동인들에게 그 금의 수량에 따라 금원을 지급하였다는 것으로서, 피고인이 고객들로부터 금을 매입하는 형태를 취하고 있으므로 피고인이 여신전문금융업법 제70조 제2항 제3호에서 말하는 ‘물품의 판매 또는 용역의 제공 등을 가장한’ 것에 해당될 여지가 없고” / reason_5: “또한 공소사실 기재에 의하면 위 고객들과 신용카드에 의하여 거래를 한 당사자는 주식회사 케이에프골드이지 피고인이 아니라는 것이고, 주식회사 케이에프골드가 피고인을 위한 여신전문금융업법상의 결제대행업체라고 볼 수도 없으므로 피고인이 위 규정에서 말하는 ‘신용카드에 의한 거래를 하거나 신용카드에 의한 거래를 대행시킨’ 것에 해당될 여지도 없다.” / reason_5: “기록을 살펴보아도 피고인이 위 회사와 위와 같은 사전 공모하에 위와 같은 행위를 하였다고 볼 증거는 없다.” / reason_6: “이와 달리 유죄를 선고한 원심은 사실을 오인하였거나 여신전문금융업법의 법리를 오해한 잘못을 저질렀다 할 것이므로, 이 점을 지적하는 항소이유 주장은 이유가 있고”
5. reason_4: “여기에서 ‘신용카드에 의한 거래를 대행시킨다’는 것은 같은 법 제2조 제5호가 ‘신용카드가맹점’의 정의를 ㉮ 신용카드업자와의 계약에 따라 신용카드회원·직불카드회원 또는 선불카드소지자(이하 ‘신용카드회원 등’이라 한다)에 대하여 신용카드·직불카드 또는 선불카드(이하 ‘신용카드 등’이라 한다)에 의한 거래에 의하여 물품의 판매 또는 용역의 제공 등을 하는 자, ㉯ 신용카드업자와의 계약에 따라 신용카드회원등에게 물품의 판매 또는 용역의 제공 등을 하는 자를 위하여 신용카드등에 의한 거래를 대행하는 자(이하 ‘결제대행업체’라 한다)로 규정하고 있는 점에 비추어 보면 물품을 판매하거나 용역을 제공하고 결제대행업체로 하여금 신용카드회원으로부터 신용카드를 제시받아 결제하도록 하는 것을 말한다고 할 것이다.” / reason_2: “특히 공소외 1, 공소외 2 작성의 각 진술서의 각 기재에 의하면, 피고인은 여신전문금융업법위반의 혐의를 포착하고 금고 안에 무엇이 들어 있는지 확인하고자 금고문을 열어 줄 것을 요구하는 강서경찰서 수사과 경장 공소외 1에게 100만 원권 돈다발 6개를 제시하며 "이걸 가져가시고 없던 것으로 해 주십시오. 한번 만 봐 주십시오."라고 말하여 경찰관의 직무에 관하여 뇌물공여의 의사표시를 한 사실을 충분히 인정할 수 있으므로 위 주장은 이유가 없다.”


## 9. 정리<a name="next"></a>

이 튜토리얼에서는 KorLawChestra를 노트북에서 실행해 판결문으로부터 해설 보고서를 만들었습니다. 그리고 보고서의 결론이 어떤 판단(Claim)과 원문 구간(Provenance)에 근거하는지, 검증 루프가 무엇을 왜 고쳤는지 확인했습니다.

- 전체 과정을 한 번에 실행하려면 같은 폴더의 [`kor_law_chestra_example.py`](kor_law_chestra_example.py)를 사용하세요.

  ```bash
  python kor_law_chestra_example.py --klc_dir ../../KorLawChestra \
      --model_name <served-model-name> --output_dir outputs
  ```

- 보고서 설정 변경이나 PDF 내보내기 같은 대화형 기능은 KorLawChestra의 Streamlit 앱(`streamlit run a2a_app/app.py`)에서 쓸 수 있습니다. 이때는 KorLawChestra의 `requirements.txt` 전체를 설치해야 합니다.

**References**
- KorLawChestra github (https://github.com/ETRI-XAINLP/KorLawChestra)
- 이형직\*, 김민호, 김현, 김현기, 노지현, 배용진, 장명길, 배경만, "에이전트 기반 한국어 판례 설명 기술," [Online] https://github.com/ETRI-XAINLP/KorLawChestra, 2026
- 한국 법률 공개 데이터(판례) (https://huggingface.co/datasets/joonhok-exo-ai/korean_law_open_data_precedents)
