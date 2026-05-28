from __future__ import annotations

import json
from pathlib import Path


AUDIO_PROFILES = [
    "clean_standard",
    "noise_white",
    "device_phone",
    "accent_liaoning",
]


def _build_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []

    def add_case(
        category: str,
        text: str,
        expected_keywords: list[str],
        expected_intent: str,
    ) -> None:
        case_id = f"stt100-{len(cases) + 1:03d}"
        audio_profile = AUDIO_PROFILES[len(cases) % len(AUDIO_PROFILES)]
        cases.append(
            {
                "id": case_id,
                "category": category,
                "text": text,
                "expected_keywords": expected_keywords,
                "expected_intent": expected_intent,
                "audio_profile": audio_profile,
            }
        )

    course_consult = [
        ("你好，我想问下初二数学现在适合先上什么课？", ["初二", "数学", "什么课"], "course_consult"),
        ("麻烦问一下，初三英语基础一般，应该先从哪种课程开始？", ["初三", "英语", "课程"], "course_consult"),
        ("那个我咨询下，高一物理成绩不稳定，怎么安排课程更合适？", ["高一", "物理", "安排"], "course_consult"),
        ("我想了解一下高二化学基础偏弱，先补基础还是直接提分？", ["高二", "化学", "补基础"], "course_consult"),
        ("帮我看看，初一语文阅读和写作都一般，建议先上什么班？", ["初一", "语文", "什么班"], "course_consult"),
        ("您好，我想咨询高三数学冲刺的话，第一阶段先怎么学？", ["高三", "数学", "冲刺"], "course_consult"),
        ("想问下孩子初二英语词汇薄弱，课程上一般怎么安排？", ["初二", "英语", "安排"], "course_consult"),
        ("我这边想了解，高二生物基础不牢，适合先上哪一类课程？", ["高二", "生物", "课程"], "course_consult"),
        ("能不能帮我看看，初三物理电学差一点，建议怎么开始？", ["初三", "物理", "怎么开始"], "course_consult"),
        ("我想先问问，高一数学函数学得吃力，先报什么课程比较好？", ["高一", "数学", "函数"], "course_consult"),
    ]
    for text, keywords, intent in course_consult:
        add_case("course_consult", text, keywords, intent)

    price_quote = [
        ("你好，我想问下同步巩固怎么收费，每小时多少钱？", ["同步巩固", "收费", "每小时"], "price_quote"),
        ("麻烦问一下，专题提分班一般怎么计费？", ["专题提分", "计费"], "price_quote"),
        ("那个初二数学一对一现在什么价位？", ["初二", "数学", "一对一"], "price_quote"),
        ("我想了解一下，英语写作专项是按课时收费吗？", ["英语", "写作", "收费"], "price_quote"),
        ("帮我看看，考前冲刺课程大概多少钱一小时？", ["考前冲刺", "多少钱", "一小时"], "price_quote"),
        ("您好，小班课和一对一收费差得多吗？", ["小班", "一对一", "收费"], "price_quote"),
        ("想问下，高一物理补习通常是什么收费标准？", ["高一", "物理", "收费标准"], "price_quote"),
        ("我这边咨询下，初三英语冲刺班有没有价格区间？", ["初三", "英语", "价格"], "price_quote"),
        ("能不能说一下，试听诊断这块收费不收费？", ["试听", "诊断", "收费"], "price_quote"),
        ("我想先问问，数学专题课和同步课哪个费用更高？", ["数学", "专题", "费用"], "price_quote"),
    ]
    for text, keywords, intent in price_quote:
        add_case("price_quote", text, keywords, intent)

    trial_diagnosis = [
        ("你好，如果先安排试听诊断，需要提前准备什么？", ["试听", "诊断", "准备"], "trial_diagnosis"),
        ("麻烦问一下，试听课之前家长要先提供哪些信息？", ["试听", "家长", "信息"], "trial_diagnosis"),
        ("那个我想咨询下，诊断课一般怎么安排流程？", ["诊断", "安排", "流程"], "trial_diagnosis"),
        ("我想了解一下，孩子第一次来试听前要不要先测水平？", ["试听", "测水平"], "trial_diagnosis"),
        ("帮我看看，初二数学试听通常会看哪些内容？", ["初二", "数学", "试听"], "trial_diagnosis"),
        ("您好，安排英语诊断的话，是先沟通还是先上课？", ["英语", "诊断", "沟通"], "trial_diagnosis"),
        ("想问下，试听结束后多久能出课程建议？", ["试听", "课程建议"], "trial_diagnosis"),
        ("我这边想了解，诊断课老师会先看薄弱点吗？", ["诊断", "老师", "薄弱点"], "trial_diagnosis"),
        ("能不能说一下，试听和正式课的区别主要在哪？", ["试听", "正式课", "区别"], "trial_diagnosis"),
        ("我想先问问，如果做学情诊断，需要孩子本人到场吗？", ["学情", "诊断", "到场"], "trial_diagnosis"),
    ]
    for text, keywords, intent in trial_diagnosis:
        add_case("trial_diagnosis", text, keywords, intent)

    contact = [
        ("你好，可以加我微信，晚点联系我吗？", ["微信", "联系"], "human_or_contact"),
        ("麻烦回头给我打个电话，我现在先记一下。", ["电话", "打个电话"], "human_or_contact"),
        ("那个你们方便留个联系方式吗，我想详细聊。", ["联系方式", "详细聊"], "human_or_contact"),
        ("我这边先留个微信，你们顾问后面联系我。", ["微信", "顾问", "联系"], "human_or_contact"),
        ("能不能晚饭后再给我回电，现在不太方便。", ["回电", "不太方便"], "human_or_contact"),
        ("我想让课程顾问直接联系我一下。", ["课程顾问", "联系"], "human_or_contact"),
        ("方便加我一下微信吗，我把孩子情况发过去。", ["微信", "孩子情况"], "human_or_contact"),
        ("电话联系我比较方便，微信不一定看得到。", ["电话", "微信"], "human_or_contact"),
        ("你先记下我的联系方式，后面再细聊。", ["联系方式", "细聊"], "human_or_contact"),
        ("我想预约回访，麻烦明天下午联系我。", ["回访", "明天下午", "联系"], "human_or_contact"),
    ]
    for text, keywords, intent in contact:
        add_case("contact", text, keywords, intent)

    course_cycle = [
        ("你好，同步巩固一般建议先上几周？", ["同步巩固", "几周"], "course_consult"),
        ("麻烦问一下，专题提分通常学多久能看到变化？", ["专题提分", "多久"], "course_consult"),
        ("那个考前冲刺课程一般怎么安排周期？", ["考前冲刺", "周期"], "course_consult"),
        ("我想了解一下，英语写作专项通常要学几个阶段？", ["英语", "写作", "阶段"], "course_consult"),
        ("帮我看看，补基础的话一开始建议上多久？", ["补基础", "多久"], "course_consult"),
        ("您好，一对一课程一般先排多少次比较合适？", ["一对一", "多少次"], "course_consult"),
        ("想问下，小班课通常一个周期是几周？", ["小班", "周期", "几周"], "course_consult"),
        ("我这边想问，初三数学冲刺建议先学多长时间？", ["初三", "数学", "多长时间"], "course_consult"),
        ("能不能说一下，物理提分课程的周期一般多长？", ["物理", "提分", "周期"], "course_consult"),
        ("我想先问问，化学专题班通常先报几周更合适？", ["化学", "专题", "几周"], "course_consult"),
    ]
    for text, keywords, intent in course_cycle:
        add_case("course_cycle", text, keywords, intent)

    weakness = [
        ("你好，孩子几何题型比较薄弱，想先补基础。", ["几何", "题型", "补基础"], "course_consult"),
        ("麻烦问一下，英语写作总是拿不到分，这种怎么补？", ["英语", "写作", "怎么补"], "course_consult"),
        ("那个初二数学函数老出错，适合怎么学？", ["初二", "数学", "函数"], "course_consult"),
        ("我想了解一下，孩子物理电学特别弱，课程上怎么补？", ["物理", "电学", "怎么补"], "course_consult"),
        ("帮我看看，语文阅读理解丢分多，适合报什么课？", ["语文", "阅读理解", "什么课"], "course_consult"),
        ("您好，化学方程式总记不住，先补什么内容更好？", ["化学", "方程式", "补"], "course_consult"),
        ("想问下，数学计算经常粗心，课程上怎么安排？", ["数学", "计算", "安排"], "course_consult"),
        ("我这边咨询下，英语口语开不了口，适合哪种训练？", ["英语", "口语", "训练"], "course_consult"),
        ("能不能帮我看看，生物实验题总是失分怎么处理？", ["生物", "实验题", "失分"], "course_consult"),
        ("我想先问问，孩子作文不会展开，先上什么课比较合适？", ["作文", "什么课"], "course_consult"),
    ]
    for text, keywords, intent in weakness:
        add_case("weakness", text, keywords, intent)

    schedule_teacher = [
        ("你好，周末下午能安排老师吗？", ["周末", "安排", "老师"], "schedule_teacher"),
        ("麻烦问一下，下周一晚上有没有合适的上课时间？", ["下周一", "上课时间"], "schedule_teacher"),
        ("那个我想咨询下，能不能固定周三给孩子上课？", ["固定", "周三", "上课"], "schedule_teacher"),
        ("我想了解一下，初三数学能指定经验多一点的老师吗？", ["初三", "数学", "老师"], "schedule_teacher"),
        ("帮我看看，晚上七点以后还能安排课程吗？", ["晚上七点", "安排课程"], "schedule_teacher"),
        ("您好，我们只方便周末上午上课，这个好安排吗？", ["周末上午", "安排"], "schedule_teacher"),
        ("想问下，一对一能不能尽量固定同一个老师？", ["一对一", "固定", "老师"], "schedule_teacher"),
        ("我这边想了解，英语课安排在周五晚上一小时可以吗？", ["英语", "周五晚上", "一小时"], "schedule_teacher"),
        ("能不能说一下，老师和时间一般多久能排好？", ["老师", "时间", "多久"], "schedule_teacher"),
        ("我想先问问，如果想下周开始上课，现在能安排吗？", ["下周", "开始上课", "安排"], "schedule_teacher"),
    ]
    for text, keywords, intent in schedule_teacher:
        add_case("schedule_teacher", text, keywords, intent)

    writing_or_english = [
        ("你好，初二英语写作想专项提升，怎么安排更合适？", ["初二", "英语", "写作"], "course_consult"),
        ("麻烦问一下，英语口语专项一般怎么上课？", ["英语", "口语", "上课"], "course_consult"),
        ("那个我咨询下，作文总写不长，适合报什么课？", ["作文", "什么课"], "course_consult"),
        ("我想了解一下，读后续写薄弱的话先练什么？", ["读后续写", "先练"], "course_consult"),
        ("帮我看看，英语单词会背但写作不会用怎么办？", ["英语", "写作", "怎么办"], "course_consult"),
        ("您好，孩子口语发音不太准，课程上怎么练？", ["口语", "发音", "怎么练"], "course_consult"),
        ("想问下，初三英语作文冲刺有没有专项课？", ["初三", "英语", "专项课"], "course_consult"),
        ("我这边想了解，语文作文素材积累少怎么补？", ["语文", "作文", "积累"], "course_consult"),
        ("能不能帮我看看，英语阅读还行但写作很差，先学什么？", ["英语", "写作", "先学"], "course_consult"),
        ("我想先问问，口语和写作能不能一起安排？", ["口语", "写作", "一起安排"], "course_consult"),
    ]
    for text, keywords, intent in writing_or_english:
        add_case("writing_or_english", text, keywords, intent)

    mixed_multi_condition = [
        ("你好，孩子初二数学和英语都想补，但时间不多，怎么选？", ["初二", "数学", "英语"], "course_consult"),
        ("麻烦问一下，预算有限的话，一对一和小班怎么取舍？", ["预算", "一对一", "小班"], "course_consult"),
        ("那个我咨询下，初三冲刺想提分，但孩子现在也有点排斥补课。", ["初三", "冲刺", "提分"], "course_consult"),
        ("我想了解一下，英语写作和数学函数能不能一起安排？", ["英语", "数学", "一起安排"], "course_consult"),
        ("帮我看看，孩子基础一般，周末只有半天，适合什么班型？", ["基础一般", "周末", "班型"], "course_consult"),
        ("您好，初一语文和英语都弱，先抓哪一科更合适？", ["初一", "语文", "英语"], "course_consult"),
        ("想问下，孩子既想补基础又想冲刺考试，这种怎么规划？", ["补基础", "冲刺", "规划"], "course_consult"),
        ("我这边咨询下，预算控制在一周两节课内，能怎么安排？", ["预算", "一周两节课", "安排"], "course_consult"),
        ("能不能帮我看看，孩子周中忙，周末想学两门课怎么排？", ["周中", "周末", "两门课"], "course_consult"),
        ("我想先问问，如果先试数学，再加英语写作，会不会太赶？", ["数学", "英语写作", "太赶"], "course_consult"),
    ]
    for text, keywords, intent in mixed_multi_condition:
        add_case("mixed_multi_condition", text, keywords, intent)

    emotional_hesitation = [
        ("你好，我们之前也补过课，效果一般，现在有点犹豫。", ["补过课", "效果一般", "犹豫"], "course_consult"),
        ("麻烦问一下，孩子现在有点抵触补课，这种还适合报班吗？", ["抵触补课", "报班"], "course_consult"),
        ("那个我想咨询下，怕花了钱还是没效果怎么办？", ["花了钱", "没效果"], "course_consult"),
        ("我想了解一下，孩子最近状态不太好，先上课会不会压力更大？", ["状态不太好", "压力"], "course_consult"),
        ("帮我看看，之前换过老师，现在不太敢轻易报课。", ["换过老师", "报课"], "course_consult"),
        ("您好，孩子成绩忽高忽低，我有点拿不准要不要现在补。", ["成绩", "要不要", "现在补"], "course_consult"),
        ("想问下，如果孩子自己不太配合，课程还值得安排吗？", ["不太配合", "安排"], "course_consult"),
        ("我这边咨询下，怕安排太多课孩子更焦虑，这种怎么办？", ["安排太多课", "焦虑"], "course_consult"),
        ("能不能帮我看看，我们现在先试听会不会更稳一点？", ["试听", "更稳"], "trial_diagnosis"),
        ("我想先问问，家长比较犹豫的时候第一步通常怎么做？", ["家长", "犹豫", "第一步"], "course_consult"),
    ]
    for text, keywords, intent in emotional_hesitation:
        add_case("emotional_hesitation", text, keywords, intent)

    if len(cases) != 100:
        raise RuntimeError(f"Expected 100 cases, got {len(cases)}")
    return cases


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "eval" / "stt_eval_cases_100.json"
    cases = _build_cases()
    output_path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(cases)} cases -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
