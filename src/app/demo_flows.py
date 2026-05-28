from __future__ import annotations

import re
from dataclasses import dataclass


CONTACT_RE = re.compile(
    r"(1[3-9]\d{9}|微信[:：]?\s*[\w\-]{4,}|电话|手机号|联系方式|联系我|加我|回访|家长[:：])"
)


@dataclass(frozen=True)
class DemoFlowReply:
    answer: str
    flow_id: str
    stage: str
    recommended_action: str = "answer"
    lead_capture_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class DemoTurn:
    stage: str
    answer: str
    recommended_action: str = "answer"
    lead_capture_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class DemoFlow:
    flow_id: str
    title: str
    triggers: tuple[str, ...]
    demo_questions: tuple[str, ...]
    problem_summary: str
    turns: tuple[DemoTurn, ...]


DEMO_FLOWS: tuple[DemoFlow, ...] = (
    DemoFlow(
        flow_id="high_school_decline_math",
        title="高一数学成绩下滑：诊断到留资",
        triggers=("上高中", "高中后", "高中过后", "高中以后", "成绩下降", "高一数学", "函数几何"),
        demo_questions=(
            "老师，孩子上高中过后成绩下降怎么办？",
            "高一，主要是数学，初中还可以，现在函数和几何跟不上，最近70多分。",
            "他平时作业写得很慢，周二周四晚上可以，周末也能安排一次。",
            "可以，你先让老师联系我吧，手机号是13800138000。",
        ),
        problem_summary="高一数学从初中到高中出现断层，先诊断薄弱模块，再做同步巩固和专题补弱。",
        turns=(
            DemoTurn(
                stage="diagnosis_questions",
                answer=(
                    "您好，高中后成绩下滑挺常见，先别急着报很多课，最好先看是哪一科、哪一块开始掉队。\n\n"
                    "您方便说一下孩子现在高几、主要是哪门课下降、最近大概多少分吗？如果能说一下具体卡在哪里，比如函数、几何、阅读、物理电学这类，我就能先帮您判断适合怎么补。"
                ),
                lead_capture_fields=("年级", "学科", "薄弱模块", "最近成绩"),
            ),
            DemoTurn(
                stage="course_recommendation",
                answer=(
                    "明白了。高一数学70多分，函数和几何跟不上，一般不建议直接刷难题，先把校内同步内容稳住，再单独补函数和几何这两块。\n\n"
                    "比较合适的是先上一节诊断课，看最近试卷和错题，再排4周左右的小周期。前面先补基础和方法，后面再做同类题巩固。孩子平时哪几个晚上方便？周末能不能安排一次？"
                ),
                lead_capture_fields=("可上课时间", "作业压力", "班型偏好"),
            ),
            DemoTurn(
                stage="schedule_and_lead_capture",
                answer=(
                    "可以，这个时间比较好排。建议先按周二、周四晚上各一次来走，每次90分钟；周末先不固定加课，等诊断后看孩子作业压力再定。\n\n"
                    "前两周重点放在函数和几何的基础题、典型题，后两周再做错题复盘和小测。您这边留个手机号或微信，我让顾问按高一数学、函数几何薄弱这个方向帮您匹配老师。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "核心诉求", "回访时间偏好"),
            ),
            DemoTurn(
                stage="contact_received",
                answer=(
                    "收到，信息已经记录。稍后我们会安排专人联系您，先了解孩子最近的数学试卷、函数和几何具体薄弱点，再给您匹配合适的老师和上课时间。\n\n"
                    "如果方便，您可以提前准备一张最近的试卷或错题照片，老师判断会更准一些。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "核心诉求", "回访时间偏好"),
            ),
        ),
    ),
    DemoFlow(
        flow_id="junior_math_foundation",
        title="初二数学基础薄弱：从同步巩固到错题复盘",
        triggers=("初二数学", "初一数学", "初三数学", "数学基础一般", "数学基础差", "几何证明"),
        demo_questions=(
            "老师，孩子初二数学基础一般，先建议什么课程？",
            "初二，数学70分左右，几何证明和函数都不太会，考试基础题也会错。",
            "我们周三晚上和周六上午有时间，想先看看一个月有没有变化。",
            "可以，微信是 parent-math88，麻烦安排老师联系。",
        ),
        problem_summary="初中数学基础薄弱不直接拔高，先同步巩固、错题归因，再做几何/函数专题。",
        turns=(
            DemoTurn(
                stage="diagnosis_questions",
                answer=(
                    "您好，初二数学如果基础一般，通常先做同步巩固更稳，不建议一开始就上拔高。\n\n"
                    "您方便说一下孩子最近数学大概多少分吗？主要是计算、几何证明、函数，还是应用题比较吃力？我先根据薄弱点帮您判断课程怎么排。"
                ),
                lead_capture_fields=("年级", "最近成绩", "薄弱模块"),
            ),
            DemoTurn(
                stage="course_recommendation",
                answer=(
                    "这种情况先别急着补很多内容，基础题会错，说明要先查漏洞。建议先看一次错题，把计算、几何证明和函数分开判断，然后按同步内容往回补。\n\n"
                    "如果想看一个月变化，可以先排4周：一边跟学校进度，一边补几何和函数。孩子周中和周末一般哪些时间方便？"
                ),
                lead_capture_fields=("可上课时间", "目标周期"),
            ),
            DemoTurn(
                stage="schedule_and_lead_capture",
                answer=(
                    "周三晚上和周六上午挺合适。可以周三跟同步和错题，周六做几何或函数专题，这样节奏不会太赶。\n\n"
                    "建议先试4周，看基础题正确率和作业速度有没有改善。您留一下手机号或微信，我让顾问按初二数学、几何函数薄弱这个方向给您匹配老师。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "薄弱模块", "可上课时间"),
            ),
            DemoTurn(
                stage="contact_received",
                answer=(
                    "收到，信息已经记录。稍后我们会安排专人联系您，确认孩子最近试卷、几何和函数的具体情况，再给您推荐老师和4周安排。\n\n"
                    "第一次沟通时可以准备几道典型错题，老师会更容易判断孩子到底卡在哪一步。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "薄弱模块", "可上课时间"),
            ),
        ),
    ),
    DemoFlow(
        flow_id="english_reading_writing",
        title="高中英语阅读写作：从丢分题型到训练节奏",
        triggers=("英语下降", "英语写作", "读后续写", "阅读理解", "完形填空", "高中英语"),
        demo_questions=(
            "老师，高二英语阅读和读后续写总丢分怎么办？",
            "高二，英语105分左右，阅读错得多，读后续写也写不出来。",
            "周一周五晚上可以，孩子词汇量也一般，想先提到115分左右。",
            "可以，电话是13900139000，麻烦让英语老师联系我。",
        ),
        problem_summary="高中英语阅读写作要分清词汇、长难句、阅读方法和输出结构，不能只背模板。",
        turns=(
            DemoTurn(
                stage="diagnosis_questions",
                answer=(
                    "您好，阅读和读后续写丢分，要先看是词汇不够、长难句看不懂，还是写作没思路。\n\n"
                    "您方便说一下孩子现在英语大概多少分吗？阅读主要错得多，还是读后续写写不出来？我先帮您判断是补阅读方法，还是补写作表达。"
                ),
                lead_capture_fields=("年级", "分数段", "丢分题型"),
            ),
            DemoTurn(
                stage="course_recommendation",
                answer=(
                    "105分左右说明基础还可以，主要是阅读和写作在拖分。想先到115分，方向是对的，不需要大而全地补。\n\n"
                    "建议一边练阅读定位和长难句，一边练读后续写的情节展开和句子表达。词汇如果也一般，就每天配一点高频词复盘。孩子一周能安排几次课？周中晚上方便吗？"
                ),
                lead_capture_fields=("可上课时间", "目标分数", "词汇情况"),
            ),
            DemoTurn(
                stage="schedule_and_lead_capture",
                answer=(
                    "周一、周五晚上可以，那就先按每周2次排。一次重点做阅读和长难句，一次重点做读后续写和表达，不建议把内容塞太满。\n\n"
                    "先做4周比较合适，目标是让阅读少错几道，作文结构更完整。您留一下手机号或微信，我让顾问按高二英语阅读写作方向给您匹配老师。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "目标分数", "可上课时间"),
            ),
            DemoTurn(
                stage="contact_received",
                answer=(
                    "收到，信息已经记录。稍后我们会安排专人联系您，先看孩子最近英语试卷和一篇读后续写，再给您推荐适合的老师和4周安排。\n\n"
                    "如果方便，把最近写过的一篇作文准备好，老师能更快判断是结构、词汇还是表达问题。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "目标分数", "可上课时间"),
            ),
        ),
    ),
    DemoFlow(
        flow_id="physics_exam_sprint",
        title="初三物理冲刺：模块定位到短周期安排",
        triggers=("物理冲刺", "物理提分", "中考物理", "高考物理", "物理不会", "电学实验"),
        demo_questions=(
            "老师，初三物理冲刺怎么安排？",
            "初三，物理65分左右，电学和实验题弱，马上要一模了。",
            "孩子周末有时间，平时只能安排一个晚上，想短期先提到75分。",
            "可以，我微信是 physics-parent，麻烦安排老师联系。",
        ),
        problem_summary="物理冲刺先定位力学/电学/实验题模块，再用短周期题型训练和错题复盘提分。",
        turns=(
            DemoTurn(
                stage="diagnosis_questions",
                answer=(
                    "您好，初三物理冲刺要先看失分点，不然只是刷题，效率不一定高。\n\n"
                    "您方便说一下孩子最近物理大概多少分吗？主要是力学、电学、实验题，还是综合题比较弱？另外下一次考试大概什么时候？"
                ),
                lead_capture_fields=("年级", "分数段", "薄弱模块", "考试时间"),
            ),
            DemoTurn(
                stage="course_recommendation",
                answer=(
                    "明白。65分左右，电学和实验题弱，短期先冲到75分，可以先抓这两块，不用全书重新讲。\n\n"
                    "电学重点看电路识别、欧姆定律和动态电路；实验题重点练表达和数据分析。每次课讲完马上做同类题，下一次先复盘错题。孩子平时和周末能安排几次课？"
                ),
                lead_capture_fields=("可上课时间", "目标分数"),
            ),
            DemoTurn(
                stage="schedule_and_lead_capture",
                answer=(
                    "平时一个晚上加周末，可以先做3周冲刺。建议每周2次，每次90分钟，先补电学基础和实验题表达，最后一周做综合卷复盘。\n\n"
                    "这个安排主要是先把容易拿回来的基础分和中档分抓住。您留一下手机号或微信，我让顾问按初三物理一模冲刺给您匹配老师。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "考试时间", "可上课时间"),
            ),
            DemoTurn(
                stage="contact_received",
                answer=(
                    "收到，信息已经记录。稍后我们会安排专人联系您，确认一模时间、最近物理试卷和电学实验题的失分点，再给您匹配适合冲刺阶段的老师。\n\n"
                    "建议提前准备最近一套卷子，尤其是电学和实验题部分，老师第一次沟通会更准。"
                ),
                recommended_action="lead_capture",
                lead_capture_fields=("联系方式", "年级", "学科", "考试时间", "可上课时间"),
            ),
        ),
    ),
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _find_triggered_flow(message: str) -> DemoFlow | None:
    normalized = _normalize(message)
    for flow in DEMO_FLOWS:
        if flow.flow_id == "high_school_decline_math" and all(term in normalized for term in ("高中", "下降")):
            return flow
        if any(_normalize(term) in normalized for term in flow.triggers):
            return flow
    return None


def _assistant_marker(turn: DemoTurn) -> str:
    return turn.answer[:36]


def _find_active_flow(history: list[dict]) -> DemoFlow | None:
    joined = "\n".join(str(item.get("content", "")) for item in history[-8:])
    for flow in DEMO_FLOWS:
        if any(_assistant_marker(turn) in joined for turn in flow.turns):
            return flow
    return None


def _count_prior_demo_assistant_turns(history: list[dict], flow: DemoFlow) -> int:
    count = 0
    for item in history:
        if item.get("role") != "assistant":
            continue
        content = str(item.get("content", ""))
        if any(_assistant_marker(turn) in content for turn in flow.turns):
            count += 1
    return count


def resolve_demo_flow_reply(message: str, history: list[dict]) -> DemoFlowReply | None:
    flow = _find_active_flow(history) or _find_triggered_flow(message)
    if flow is None:
        return None

    prior_turns = _count_prior_demo_assistant_turns(history, flow)
    if CONTACT_RE.search(message):
        turn = flow.turns[-1]
    else:
        turn = flow.turns[min(prior_turns, len(flow.turns) - 2)]

    return DemoFlowReply(
        answer=turn.answer,
        flow_id=flow.flow_id,
        stage=turn.stage,
        recommended_action=turn.recommended_action,
        lead_capture_fields=turn.lead_capture_fields,
    )


def demo_flow_catalog() -> list[dict[str, object]]:
    return [
        {
            "flow_id": flow.flow_id,
            "title": flow.title,
            "demo_questions": list(flow.demo_questions),
            "problem_summary": flow.problem_summary,
        }
        for flow in DEMO_FLOWS
    ]
