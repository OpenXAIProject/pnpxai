'''
이 스크립트는 ETRI의 판례 분석 멀티에이전트 오케스트레이터 "KorLawChestra"를 이용해
판결문으로부터 원문 근거가 연결된 판례 해설 보고서를 생성하는 과정을 소개합니다.
단계별 설명은 kor_law_chestra_example.md를 참고하세요. 출력 제목의 번호는 md의 절 번호와 같습니다.

스크립트 실행 전 다음 단계의 준비가 필요합니다:
- Clone the repo: git clone https://github.com/ETRI-XAINLP/KorLawChestra
  (확인된 버전: git -C KorLawChestra checkout f3eb39f25062e86ce9dc1f72ad80be42c78bf179)
- Install packages: pip install "openai>=1.40" datasets  (Python 3.10 이상)
- OpenAI 호환 LLM 추론 서버(vLLM 또는 sglang)를 실행해 주세요.
  서버 설정은 KorLawChestra README의 "LLM 서버 실행" 절을 참고하세요.

실행 예:
    python kor_law_chestra_example.py --klc_dir ../../KorLawChestra \
        --api_base_url http://localhost:10003/v1 --model_name <served-model-name> \
        --output_dir outputs

License
- KorLawChestra는 CC BY-NC 4.0(© ETRI)으로 배포되며 비상업적 용도로만 사용할 수 있습니다.
  이 스크립트는 KorLawChestra의 코드를 포함하지 않고, 별도로 내려받은 저장소를 import해 호출합니다.

References
- KorLawChestra (https://github.com/ETRI-XAINLP/KorLawChestra)
- 한국 법률 공개 데이터(판례) (https://huggingface.co/datasets/joonhok-exo-ai/korean_law_open_data_precedents)
'''

import argparse
import copy
import json
import os
import sys
import time


parser = argparse.ArgumentParser(description='KorLawChestra 판례 해설 보고서 생성 예제')
parser.add_argument('--klc_dir', type=str, required=True, help='KorLawChestra 저장소 경로')
parser.add_argument('--api_base_url', type=str, default='http://localhost:10003/v1', help='OpenAI 호환 LLM 서버 주소')
parser.add_argument('--model_name', type=str, required=True, help='서버에 등록된(served) 모델 이름')
parser.add_argument('--api_key', type=str, default='EMPTY', help='LLM 서버 인증키 (로컬 서버는 임의 값)')
parser.add_argument('--max_model_len', type=int, default=131072, help='서버의 컨텍스트 길이')
parser.add_argument('--seed', type=int, default=7, help='고정 시드. -1이면 사용하지 않음')
parser.add_argument('--temperature', type=float, default=0.0, help='0이면 일관성 모드(greedy)')
parser.add_argument('--max_tokens', type=int, default=65000, help='워커 출력 토큰 상한')
parser.add_argument('--case_id', type=int, default=69530, help='데이터셋의 판례정보일련번호 (기본: 서울지법 2003노4336)')
parser.add_argument('--data_file', type=str, default='data/train-00000-of-00005.parquet', help='case_id가 들어 있는 데이터셋 parquet 파일')
parser.add_argument('--case_json', type=str, default=None, help='KorLawChestra 입력 형식([{"text": ...}]) JSON. 지정하면 데이터셋 대신 사용')
parser.add_argument('--case_index', type=int, default=0, help='--case_json에서 분석할 판례 순번')
parser.add_argument('--goal', type=str, default='법률 실무자를 위한 판례 해설 보고서', help='PlanningAgent에 전달할 보고서 목표')
parser.add_argument('--no_verify', action='store_true', help='검증·교정 루프를 건너뜀')
parser.add_argument('--output_dir', type=str, default=None, help='산출물(blackboard.json, plan.json, report.md) 저장 경로')


DATASET_ID = 'joonhok-exo-ai/korean_law_open_data_precedents'
DATASET_REVISION = '0e2049bf3f3bae288b40e95a0553923d8d5246c0'  # 2026-10-11 버전

HEADER_KEYS = ['official_citation', 'court_name', 'case_number', 'decision_date',
               'case_type', 'instance_label', 'lower_court_term']


def register_korlawchestra(args):
    '''KorLawChestra를 import할 수 있도록 환경 변수와 경로를 설정합니다.

    a2a_app.llm.client는 import 시점에 환경 변수를 읽어 LLM 클라이언트를 만들므로,
    a2a_app 모듈을 import하기 전에 호출해야 합니다.
    '''
    klc_dir = os.path.abspath(args.klc_dir)
    if not os.path.isdir(os.path.join(klc_dir, 'a2a_app')):
        raise FileNotFoundError(f'KorLawChestra 저장소를 찾을 수 없습니다: {klc_dir}')
    os.environ['API_BASE_URL'] = args.api_base_url
    os.environ['MODEL_NAME'] = args.model_name
    os.environ['OPENAI_API_KEY'] = args.api_key
    os.environ['MAX_MODEL_LEN'] = str(args.max_model_len)
    os.environ['LLM_SEED'] = str(args.seed)
    sys.path.insert(0, klc_dir)


def print_title(title):
    print(f'\n{"=" * 20} {title} {"=" * 20}')


def print_note(message, level):
    print(f'[{level}] {message}')


def check_server():
    '''LLM 서버에 연결되는지, 지정한 모델이 서빙 중인지 확인합니다.'''
    from a2a_app.llm import client as llm_client

    served = [m.id for m in llm_client.client.models.list().data]
    print('API_BASE_URL :', llm_client.API_BASE_URL)
    print('served models:', served)
    print('MODEL_NAME   :', llm_client.MODEL_NAME, 'OK' if llm_client.MODEL_NAME in served else '<- 서버에 없는 모델')
    print('MAX_MODEL_LEN:', llm_client.MAX_MODEL_LEN)
    if llm_client.MODEL_NAME not in served:
        raise ValueError(f'서버에 {llm_client.MODEL_NAME!r} 모델이 없습니다. --model_name을 확인하세요.')


def load_case(args):
    '''KorLawChestra 입력 형식의 판례 하나를 반환합니다. 판결문 전문은 'text' 키에 들어갑니다.'''
    if args.case_json:
        with open(args.case_json, encoding='utf-8') as f:
            case = json.load(f)[args.case_index]
    else:
        from datasets import load_dataset

        ds = load_dataset(DATASET_ID, revision=DATASET_REVISION, data_files=args.data_file, split='train')
        case_id = args.case_id
        matched = ds.filter(lambda x: x == case_id, input_columns='판례정보일련번호')
        if len(matched) == 0:
            raise ValueError(f'{args.data_file}에서 판례정보일련번호 {case_id}를 찾을 수 없습니다.')
        case = dict(matched[0])
        case['text'] = case.pop('전문')  # 나머지 메타데이터는 원래 필드명 그대로 사용
    case['text'] = (case.get('text') or '').strip()
    if not case['text']:
        raise ValueError("판례에 'text'(판결문 전문)가 없습니다.")
    return case


def make_print_events():
    '''Streamlit UI 대신 실행 과정을 콘솔에 출력하는 이벤트 핸들러를 만듭니다.'''
    from a2a_app.orchestrator.executor import ExecutionEvents

    class PrintEvents(ExecutionEvents):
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

    return PrintEvents()


def show_plan(plan):
    print(f'[{plan.plan_id}] {plan.goal}')
    print('strategy:', plan.strategy)
    for t in plan.tasks:
        deps = ', '.join(t.depends_on) or '-'
        print(f'{t.task_id:>3s}  {t.agent:15s} <- {deps:14s} {t.reason}')


def evidence_text(ev):
    '''evidence에서 (인용 문자열, 등장 순번)을 꺼냅니다.'''
    span = ev.get('span')
    if isinstance(span, dict):
        text, occurrence = span.get('match_text'), span.get('occurrence')
    else:
        text, occurrence = span, None
    text = ev.get('match_text') or text or ''
    return text.strip(), ev.get('occurrence') or occurrence or 1


def segment_texts(bb):
    from a2a_app.core import schemas as S

    return {s.get('seg_id'): s.get('text', '') for s in (bb.get(S.ART_SEGMENTS) or {}).get('segments', [])}


def show_verdict(bb):
    from a2a_app.core import schemas as S

    print(json.dumps(bb.get(S.ART_VERDICT), ensure_ascii=False, indent=2))
    for g in (bb.get(S.ART_SECTIONS) or {}).get('appeal_grounds', []):
        print(f"[항소이유] {g.get('ground')} -> {g.get('resolution')}")


def show_claims(bb):
    '''Claim마다 원문 근거(Provenance)와 그 인용이 원문에 실제로 있는지를 출력합니다.'''
    from a2a_app.core import schemas as S
    from a2a_app.agents.workers import citation_status

    seg_text = segment_texts(bb)
    provenance = {p.get('claim_id'): p for p in (bb.get(S.ART_PROVENANCE) or {}).get('provenance', [])}
    for c in (bb.get(S.ART_CLAIMS) or {}).get('claims', []):
        p = provenance.get(c.get('claim_id'), {})
        print(f"[{c.get('claim_id')}] ({c.get('type')}) {c.get('text')}")
        print(f"    근거 수준: {p.get('overall_support_level', '-')}")
        for ev in p.get('evidences', []):
            quote, occurrence = evidence_text(ev)
            status = citation_status(seg_text.get(ev.get('seg_id'), ''), quote, occurrence) if quote else '-'
            print(f"    - {ev.get('seg_id')} {ev.get('relation')} [{status}] {quote[:60]}")


def show_issue_map(bb):
    from a2a_app.core import schemas as S

    issue_map = bb.get(S.ART_ISSUE_MAP) or {}
    print('핵심 쟁점:', issue_map.get('main_issue'))
    for issue in issue_map.get('issues', []):
        resolution = S.RESOLUTION_LABELS.get(issue.get('resolution'), issue.get('resolution'))
        print(f"\n[{issue.get('issue_id')}] {issue.get('title')} ({resolution})")
        print(f"    {issue.get('description')}")
        print(f"    관련 claim: {', '.join(issue.get('related_claims') or [])}")


def show_legal_refs(bb):
    from a2a_app.core import schemas as S

    refs = bb.get(S.ART_LEGAL_REFS) or {}
    for s in refs.get('statutes', []):
        print(f"[법령] {s.get('citation')} ({s.get('origin')}): {s.get('usage_in_case')}")
    for p in refs.get('precedents', []):
        print(f"[선례] {p.get('citation')} ({p.get('relation')}): {p.get('relevance')}")
    for d in refs.get('doctrines', []):
        print(f"[법리] {d.get('name')}: {d.get('statement')}")


def show_verify(verify):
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


def section_texts(report):
    '''섹션별 본문 텍스트를 모읍니다.'''
    texts = {}
    for sec in (report or {}).get('sections', []):
        parts = []
        for blk in sec.get('content_blocks', []):
            parts.append(blk.get('text') or '')
            parts += [it.get('text', '') for it in blk.get('items') or []]
        texts[sec.get('sec_id')] = ' '.join(p for p in parts if p)
    return texts


def show_report_diff(bb):
    from a2a_app.core import schemas as S

    before = section_texts(bb.get(S.ART_REPORT_PRE))
    after = section_texts(bb.get(S.ART_REPORT))
    for sec_id, text in after.items():
        if ''.join(text.split()) != ''.join(before.get(sec_id, '').split()):
            print(f'=== {sec_id} ===')
            print('[교정 전]', before.get(sec_id, '')[:300])
            print('[교정 후]', text[:300], '\n')


def report_to_markdown(bb):
    '''보고서 JSON을 Markdown으로 변환합니다. 원문에서 확인되지 않는 인용은 표시하지 않습니다.'''
    from a2a_app.core import schemas as S
    from a2a_app.agents.workers import citation_status

    report = bb.get(S.ART_REPORT) or {}
    header = bb.get(S.ART_CASE_HEADER) or {}
    seg_text = segment_texts(bb)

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


def save_outputs(bb, plan, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'blackboard.json'), 'w', encoding='utf-8') as f:
        json.dump(bb.as_dict(), f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(output_dir, 'plan.json'), 'w', encoding='utf-8') as f:
        json.dump(plan.to_dict(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, 'report.md'), 'w', encoding='utf-8') as f:
        f.write(report_to_markdown(bb))
    print(f'산출물을 {os.path.abspath(output_dir)}에 저장했습니다.')


def main(args):
    register_korlawchestra(args)
    from a2a_app.core.blackboard import Blackboard
    from a2a_app.core import schemas as S
    from a2a_app.agents.workers import ART_CASE_TEXT
    from a2a_app.llm import prompts_new as pn
    from a2a_app.orchestrator.planner import PlanningAgent
    from a2a_app.orchestrator.executor import Executor
    from a2a_app.orchestrator import review

    print_title('2.5 서버 연결 확인')
    check_server()

    print_title('3.1 판례 불러오기 / 3.2 사건 헤더')
    case = load_case(args)
    header = pn.build_case_header(case)  # 사건 식별 정보는 LLM이 아니라 메타데이터에서 확정
    meta = [str(case[key]) for key in ('법원명', '사건번호', '선고일자', '사건명') if case.get(key)]
    print(' '.join(meta) or '(메타데이터 없음)')
    print('판결문 길이:', len(case['text']), '자')
    for key in HEADER_KEYS:
        print(f'{key:18s}: {header[key]}')

    bb = Blackboard()
    bb.set(ART_CASE_TEXT, case['text'])
    bb.set(S.ART_CASE_HEADER, header)

    print_title('4.3 PlanningAgent로 실행 계획 수립')
    plan = PlanningAgent().make_plan(
        bb, args.goal, temperature=min(args.temperature, 0.3), max_tokens=2048, on_note=print_note,
    )
    show_plan(plan)

    print_title('5. 계획 실행')
    Executor(temperature=args.temperature, max_tokens=args.max_tokens).run(plan, bb, make_print_events())
    print('\n상태  :', {t.agent: t.status for t in plan.tasks})
    print('산출물:', bb.keys())
    if not bb.has(S.ART_REPORT):
        raise RuntimeError('보고서가 생성되지 않았습니다. 위 실행 로그를 확인하세요.')

    print_title('6.1 판결 결과(verdict)')
    show_verdict(bb)
    print_title('6.2 Claim과 원문 근거(Provenance)')
    show_claims(bb)
    print_title('6.3 쟁점 지도')
    show_issue_map(bb)
    print_title('6.4 법령·선례')
    show_legal_refs(bb)

    if not args.no_verify:
        print_title('7.1 검증 루프 실행')
        # 교정 전 보고서 스냅샷 (검증 루프는 이 스냅샷과 비교해 실제로 바뀐 교정만 기록)
        bb.set(S.ART_REPORT_PRE, copy.deepcopy(bb.get(S.ART_REPORT)))
        verify = review.run_review_loop(
            bb, temperature=args.temperature, max_tokens=min(args.max_tokens, 6000), on_note=print_note,
        )
        print_title('7.2 검증 결과와 교정 내역')
        show_verify(verify)
        print_title('7.3 교정 전/후 비교')
        show_report_diff(bb)

    print_title('8. 최종 보고서')
    print(report_to_markdown(bb))

    if args.output_dir:
        save_outputs(bb, plan, args.output_dir)


if __name__ == '__main__':
    args = parser.parse_args()
    main(args)
