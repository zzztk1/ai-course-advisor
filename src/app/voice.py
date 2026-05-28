from __future__ import annotations

import asyncio
import os
import re
import subprocess
import tempfile
from threading import Thread


class VoiceHandler:
    def __init__(self):
        self.whisper_model = None

    def _load_whisper(self) -> bool:
        if self.whisper_model is None:
            try:
                import whisper

                whisper_model_name = os.getenv("WHISPER_MODEL", "base").strip() or "base"
                self.whisper_model = whisper.load_model(whisper_model_name)
            except ImportError:
                print("Whisper is not installed. Run: pip install openai-whisper")
                return False
        return True

    @staticmethod
    def _initial_prompt() -> str:
        return (
            "这是家教选课咨询场景。常见词包括初一、初二、初三、高一、高二、高三，"
            "数学、英语、语文、物理、化学、生物、同步巩固、专题提分、考前冲刺、"
            "试听、诊断、一对一、小班、题型、每小时、微信、电话、学道家教。"
        )

    @staticmethod
    def _prepare_audio(audio_path: str, enhanced: bool = False) -> tuple[str, str | None]:
        cleanup_path: str | None = None
        prepared_audio_path = audio_path
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as prepared_file:
                cleanup_path = prepared_file.name

            command = [
                "ffmpeg",
                "-y",
                "-i",
                audio_path,
            ]
            if enhanced:
                command.extend(
                    [
                        "-af",
                        "highpass=f=120,lowpass=f=7600,afftdn=nf=-25",
                    ]
                )
            command.extend(["-ac", "1", "-ar", "16000", cleanup_path])

            subprocess.run(command, check=True, capture_output=True)
            prepared_audio_path = cleanup_path
        except Exception:
            prepared_audio_path = audio_path
        return prepared_audio_path, cleanup_path

    def _transcribe_once(self, prepared_audio_path: str, beam_size: int, best_of: int) -> str | None:
        try:
            result = self.whisper_model.transcribe(
                prepared_audio_path,
                language="zh",
                task="transcribe",
                fp16=False,
                temperature=0,
                beam_size=beam_size,
                best_of=best_of,
                condition_on_previous_text=False,
                initial_prompt=self._initial_prompt(),
            )
            return str(result["text"]).strip()
        except Exception as error:
            print(f"Whisper STT error: {error}")
            return None

    @staticmethod
    def _fallback_stt() -> str:
        return "[语音识别不可用，请安装 whisper 依赖]"

    @staticmethod
    def normalize_tts_text(text: str) -> str:
        cleaned = text.replace("**", "").replace("__", "").replace("`", "")
        cleaned = cleaned.replace("#", "").replace("*", "")
        cleaned = cleaned.replace("•", "").replace("●", "")
        cleaned = "\n".join(line.strip() for line in cleaned.splitlines() if line.strip())
        return cleaned.strip()

    @staticmethod
    def normalize_transcript(text: str) -> str:
        cleaned = (text or "").strip()

        replacements = {
            "自询": "咨询",
            "自寻": "咨询",
            "词询": "咨询",
            "词寻": "咨询",
            "资询": "咨询",
            "资刑": "咨询",
            "次询": "咨询",
            "资讯": "咨询",
            "咨巡": "咨询",
            "美小时": "每小时",
            "每晓时": "每小时",
            "元美小时": "元每小时",
            "同步工固": "同步巩固",
            "同步攻固": "同步巩固",
            "专题提升": "专题提分",
            "专题提粉": "专题提分",
            "识听": "试听",
            "考前中刺": "考前冲刺",
            "一对意": "一对一",
            "小板": "小班",
            "问信": "微信",
            "教我微信": "加我微信",
            "学道加教": "学道家教",
            "提形": "题型",
            "题形": "题型",
            "提醒": "题型",
            "几合": "几何",
            "架位": "价位",
            "受费标准": "收费标准",
            "课成建议": "课程建议",
            "想想细聊": "详细聊",
            "续聊": "细聊",
            "练习我": "联系我",
            "结段": "阶段",
            "不基础": "补基础",
            "不击处": "补基础",
            "不击书": "补基础",
            "先生什么课": "先上什么课",
            "月读": "阅读",
            "越读": "阅读",
            "做文": "作文",
            "初学": "数学",
            "韩述": "函数",
            "继不住": "记不住",
            "实验体": "实验题",
            "班行": "班型",
            "再家英语写作": "再加英语写作",
            "太感": "太赶",
            "不过课": "补过课",
            "底出补课": "抵触补课",
            "合报吧吗": "适合报班吗",
            "更闻一点": "更稳一点",
            "小问下": "想问下",
            "想问一下": "想问下",
            "麻烦问一下": "麻烦问下",
            "问一下": "问下",
            "基础一班": "基础一般",
            "都一班": "都一般",
            "骗弱": "偏弱",
            "词会": "词汇",
            "价格去见": "价格区间",
            "实现沟通": "先沟通",
            "电话连续我": "电话联系我",
            "详细聊": "想详细聊",
            "往上后": "晚饭后",
            "加微笑微信": "加我一下微信",
            "交微笑微信": "加我一下微信",
            "寒数": "函数",
            "数学寒，数学的吃力": "数学函数学得吃力",
            "数学寒、数学的吃力": "数学函数学得吃力",
            "拿不到粉": "拿不到分",
            "怎么補": "怎么补",
            "先不什么": "先补什么",
            "不记处": "补基础",
            "机雷手": "积累少",
            "補": "补",
            "7点": "七点",
            "一个周七": "一个周期",
            "不弱": "薄弱",
            "积分少": "积累少",
            "积雷少": "积累少",
            "积雷手": "积累少",
            "原讯我": "联系我",
            "原讯方式": "联系方式",
            "原讯": "联系",
        }
        for source, target in replacements.items():
            cleaned = cleaned.replace(source, target)

        regex_replacements = {
            r"怎么机会": "怎么计费",
            r"专题提分版": "专题提分班",
            r"读后[，,]?许许": "读后续写",
            r"安排太多[，,]?可孩子": "安排太多课孩子",
            r"孩子初二[，,]?数学": "孩子初二数学",
            r"什么班行": "什么班型",
            r"总是十分": "总是失分",
            r"英语写作响": "英语写作想",
            r"适合线上哪一类课程": "适合先上哪一类课程",
            r"数学寒[，,]数学的吃力": "数学函数学得吃力",
            r"数学寒、数学的吃力": "数学函数学得吃力",
            r"先怎么询": "先怎么学",
            r"我详细聊": "我想详细聊",
        }
        for pattern, target in regex_replacements.items():
            cleaned = re.sub(pattern, target, cleaned)

        punctuation_map = {
            "、": "，",
            ",": "，",
            "?": "？",
            "!": "！",
        }
        for source, target in punctuation_map.items():
            cleaned = cleaned.replace(source, target)

        cleaned = re.sub(r"\s+", "", cleaned)
        cleaned = re.sub(r"([，。？！]){2,}", r"\1", cleaned)

        if cleaned.endswith("联系我") and not cleaned.endswith(("联系我。", "联系我？")):
            cleaned += "。"
        if cleaned.endswith("几周") and not cleaned.endswith(("几周？", "几周。")):
            cleaned += "？"
        if cleaned.endswith("怎么安排") and not cleaned.endswith(("怎么安排？", "怎么安排。")):
            cleaned += "。"
        if cleaned.endswith("补基础") and not cleaned.endswith(("补基础。", "补基础？")):
            cleaned += "。"

        return cleaned.strip("，")

    @staticmethod
    def _needs_retry(normalized_text: str) -> bool:
        if not normalized_text:
            return True

        suspicious_patterns = [
            "原讯",
            "不击",
            "资刑",
            "咨巡",
            "教我微信",
        ]
        if any(pattern in normalized_text for pattern in suspicious_patterns):
            return True

        domain_keywords = [
            "咨询",
            "微信",
            "试听",
            "诊断",
            "同步巩固",
            "每小时",
            "考前冲刺",
            "几何",
            "题型",
            "补基础",
            "初二",
            "数学",
        ]
        return not any(keyword in normalized_text for keyword in domain_keywords)

    def transcribe_raw(self, audio_path: str) -> str | None:
        if not self._load_whisper():
            return self._fallback_stt()

        fast_audio_path, fast_cleanup_path = self._prepare_audio(audio_path, enhanced=False)
        enhanced_audio_path: str | None = None
        enhanced_cleanup_path: str | None = None

        try:
            fast_result = self._transcribe_once(
                fast_audio_path,
                beam_size=int(os.getenv("WHISPER_BEAM_SIZE_FAST", "1").strip() or "1"),
                best_of=int(os.getenv("WHISPER_BEST_OF_FAST", "1").strip() or "1"),
            )
            normalized_fast = self.normalize_transcript(fast_result or "")
            if fast_result and not self._needs_retry(normalized_fast):
                return fast_result

            enhanced_audio_path, enhanced_cleanup_path = self._prepare_audio(audio_path, enhanced=True)
            enhanced_result = self._transcribe_once(
                enhanced_audio_path,
                beam_size=int(os.getenv("WHISPER_BEAM_SIZE_ENHANCED", "5").strip() or "5"),
                best_of=int(os.getenv("WHISPER_BEST_OF_ENHANCED", "5").strip() or "5"),
            )
            return enhanced_result or fast_result
        finally:
            for cleanup_path in (fast_cleanup_path, enhanced_cleanup_path):
                if cleanup_path and os.path.exists(cleanup_path):
                    try:
                        os.remove(cleanup_path)
                    except OSError:
                        pass

    def speech_to_text(self, audio_path: str) -> str | None:
        raw_text = self.transcribe_raw(audio_path)
        if raw_text is None:
            return None
        return self.normalize_transcript(raw_text)

    def text_to_speech(self, text: str, voice: str = "zh-CN-XiaoyiNeural") -> str | None:
        try:
            import edge_tts
        except ImportError:
            print("edge-tts is not installed. Run: pip install edge-tts")
            return None

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3", prefix="ai_customer_service_tts_") as temp_file:
            output_path = temp_file.name
        normalized_text = self.normalize_tts_text(text)
        rate = os.getenv("EDGE_TTS_RATE", "+15%").strip() or "+15%"

        async def _generate() -> None:
            communicate = edge_tts.Communicate(normalized_text, voice, rate=rate)
            await communicate.save(output_path)

        def _run_async_safely() -> None:
            try:
                asyncio.get_running_loop()
                thread_error: dict[str, Exception] = {}

                def _thread_runner() -> None:
                    try:
                        asyncio.run(_generate())
                    except Exception as error:  # pragma: no cover - defensive path
                        thread_error["error"] = error

                thread = Thread(target=_thread_runner, daemon=True)
                thread.start()
                thread.join()
                if "error" in thread_error:
                    raise thread_error["error"]
            except RuntimeError:
                asyncio.run(_generate())

        try:
            _run_async_safely()
            return output_path
        except Exception as error:
            print(f"Edge-TTS error: {error}")
            return None
