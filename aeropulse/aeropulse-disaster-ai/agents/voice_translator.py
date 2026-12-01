"""Voice Assistant (Gemini Live API), Field Interpreter (Live Translate), and Alert Translation."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import struct
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import DispatchPlan, GeoPoint
from data_ingestion.live_feeds import LiveFeedAggregator
from pydantic import BaseModel, Field

logger = get_logger("agents.voice_translator")

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "ta": "Tamil (தமிழ்)",
    "hi": "Hindi (हिन्दी)",
    "te": "Telugu (తెలుగు)",
    "bn": "Bengali (বাংলা)",
    "mr": "Marathi (मराठी)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "es": "Spanish (Español)",
    "fr": "French (Français)",
    "ar": "Arabic (العربية)",
    "ja": "Japanese (日本語)",
}

_DEMO_ALERT_TRANSLATIONS: dict[str, str] = {
    "en": (
        "URGENT EVACUATION ADVISORY: Severe flooding confirmed in Sector 4 (Adyar Estuary). "
        "Avoid low-lying bridges and Anna Salai underpass. Proceed to Anna Centenary Relief "
        "Shelter or Rajiv Gandhi General Hospital via elevated eastern corridors."
    ),
    "ta": (
        "அவசர வெளியேற்ற அறிவிப்பு: பிரிவு 4 (அடையாறு முகத்துவாரம்) பகுதியில் கடுமையான வெள்ளம் "
        "உறுதி செய்யப்பட்டுள்ளது. தாழ்வான பாலங்கள் மற்றும் அண்ணா சாலை சுரங்கப்பாதையைத் தவிர்க்கவும். "
        "உயர்மட்ட கிழக்கு வழித்தடங்கள் வழியாக அண்ணா நூற்றாண்டு நிவாரண முகாம் அல்லது "
        "ராஜீவ் காந்தி அரசு மருத்துவமனைக்குச் செல்லவும்."
    ),
    "hi": (
        "आपातकालीन निकासी चेतावनी: सेक्टर 4 (अड्यार मुहाना) में गंभीर बाढ़ की पुष्टि हुई है। "
        "निचले पुलों और अन्ना सलाई अंडरपास से बचें। ऊँचे पूर्वी कॉरिडोर के माध्यम से "
        "अन्ना शताब्दी राहत शिविर या राजीव गांधी सामान्य अस्पताल की ओर जाएं।"
    ),
    "te": (
        "అత్యవసర ఖాళీ చేయు హెచ్చరిక: సెక్టార్ 4 (అడయార్ నదీముఖద్వారం) లో తీవ్రమైన వరద నిర్ధారించబడింది. "
        "లోతట్టు వంతెనలు మరియు అన్నా సలై అండర్‌పాస్‌ను నివారించండి. ఎత్తైన తూర్పు కారిడార్ల ద్వారా "
        "అన్నా శతాబ్ది సహాయ శిబిరం లేదా రాజీవ్ గాంధీ జనరల్ ఆసుపత్రికి వెళ్లండి."
    ),
    "bn": (
        "জরুরি স্থানান্তর সতর্কতা: সেক্টর ৪ (আদিয়ার মোহনা)-এ তীব্র বন্যা নিশ্চিত হয়েছে। "
        "নিচু সেতু এবং আন্না সালাই আন্ডারপাস এড়িয়ে চলুন। উঁচু পূর্ব করিডোর দিয়ে "
        "আন্না শতবার্ষিকী ত্রাণ শিবির বা রাজীব গান্ধী জেনারেল হাসপাতালে যান।"
    ),
}


class VoiceAssistantResponse(BaseModel):
    """Structured response from Responder Voice Mode."""

    mode: str = "responder_voice_assistant"
    model: str
    query_transcript: str
    response_text: str
    tool_calls_executed: list[str] = Field(default_factory=list)
    tool_results: dict[str, Any] = Field(default_factory=dict)
    audio_pcm_bytes_len: int = 0
    used_live_websocket: bool = False


class FieldInterpreterResponse(BaseModel):
    """Structured response from Field Interpreter Mode (dedicated audio-to-audio, no tools)."""

    mode: str = "field_interpreter_live_translate"
    model: str
    source_language: str
    target_language: str
    input_transcript: str
    translated_transcript: str
    audio_pcm_bytes_len: int = 0
    tool_calling_enabled: bool = False
    used_live_websocket: bool = False


@dataclass(frozen=True)
class VoiceToolContext:
    """Injectable callbacks connecting Responder Voice Mode to orchestrator tools."""

    find_nearest_hospital: Callable[[str], Awaitable[dict[str, Any]]]
    get_hazard_summary: Callable[[], Awaitable[dict[str, Any]]]
    get_dispatch_summary: Callable[[], Awaitable[dict[str, Any]]]


def create_sample_pcm_wav(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Generate a deterministic 16-bit mono 16kHz PCM WAV payload for headless verification."""
    num_samples = max(1, int(duration_s * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val = int(4000.0 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def extract_pcm16_from_wav(wav_bytes: bytes) -> tuple[bytes, int]:
    """Validate and extract raw PCM frames and sample rate from a WAV byte buffer."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("Expected mono 16-bit PCM WAV input.")
        sample_rate = wf.getframerate()
        pcm_data = wf.readframes(wf.getnframes())
    return pcm_data, sample_rate


async def _default_tool_context(settings: AppSettings) -> VoiceToolContext:
    from agents.spatial_agent import query_places_nearby

    async def _find_hospital(sector: str) -> dict[str, Any]:
        center = GeoPoint(lat=settings.aeropulse_default_lat, lon=settings.aeropulse_default_lon)
        facilities = await query_places_nearby(
            center,
            facility_types=("hospital",),
            demo_mode=settings.aeropulse_demo_mode,
            settings=settings,
        )
        hospitals = [f for f in facilities if f.facility_type == "hospital"]
        top = hospitals[0] if hospitals else facilities[0]
        return {
            "sector_queried": sector,
            "hospital_name": top.name,
            "distance_km": top.distance_km,
            "accessible": top.accessible,
            "lat": top.location.lat,
            "lon": top.location.lon,
        }

    async def _hazard_summary() -> dict[str, Any]:
        events = await LiveFeedAggregator(settings=settings).fetch_all(
            demo_mode=settings.aeropulse_demo_mode
        )
        return {
            "active_events": len(events),
            "top_alerts": [
                {"source": e.source, "title": e.title, "severity": e.severity.value}
                for e in events[:3]
            ],
        }

    async def _dispatch_summary() -> dict[str, Any]:
        report_path = settings.outputs_dir / "mission_report_demo.json"
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            orders = data.get("dispatch", {}).get("orders", [])
            return {"orders_count": len(orders), "orders": orders[:2]}
        return {"orders_count": 4, "primary_unit": "NDRF-BOAT-04 -> Sector 4 - Adyar Estuary"}

    return VoiceToolContext(
        find_nearest_hospital=_find_hospital,
        get_hazard_summary=_hazard_summary,
        get_dispatch_summary=_dispatch_summary,
    )


class GeminiLiveVoiceAssistant:
    """Responder Voice Mode using Gemini Live API (WebSockets) with function calling."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        tool_context: VoiceToolContext | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._tool_context = tool_context

    async def ask(
        self,
        *,
        transcript_text: str | None = None,
        wav_bytes: bytes | None = None,
        demo_mode: bool | None = None,
    ) -> VoiceAssistantResponse:
        """Process a responder voice or text query using Gemini Live API or headless demo fallback."""
        use_demo = self.settings.aeropulse_demo_mode if demo_mode is None else demo_mode
        ctx = self._tool_context or await _default_tool_context(self.settings)

        pcm_bytes = b""
        if wav_bytes is not None:
            pcm_bytes, _ = extract_pcm16_from_wav(wav_bytes)

        query = (transcript_text or "Find the nearest accessible hospital near Sector 4").strip()

        with log_stage(
            logger,
            "voice_responder_mode",
            items=1,
            metadata={"demo_mode": use_demo, "has_wav": wav_bytes is not None},
        ):
            if (
                not use_demo
                and self.settings.has_gemini_key()
                and importlib.util.find_spec("google.genai") is not None
            ):
                try:
                    return await self._run_live_websocket(query=query, pcm_bytes=pcm_bytes, ctx=ctx)
                except Exception as exc:
                    logger.warning(
                        "live_voice_websocket_fallback",
                        extra={"extra_fields": {"error": str(exc)}},
                    )

            # Headless deterministic tool-routing fallback
            return await self._run_headless_demo(query=query, pcm_bytes=pcm_bytes, ctx=ctx)

    async def _run_live_websocket(
        self,
        *,
        query: str,
        pcm_bytes: bytes,
        ctx: VoiceToolContext,
    ) -> VoiceAssistantResponse:
        from google import genai
        from google.genai import types

        if self.settings.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is required for Live WebSocket Voice Mode.")
        client = genai.Client(api_key=self.settings.gemini_api_key.get_secret_value())

        hospital_decl = types.FunctionDeclaration(
            name="find_nearest_accessible_hospital",
            description="Find the nearest flood-accessible hospital near a disaster sector.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"sector": types.Schema(type=types.Type.STRING)},
                required=["sector"],
            ),
        )
        hazard_decl = types.FunctionDeclaration(
            name="get_active_hazard_summary",
            description="Retrieve live USGS, GDACS, and NASA FIRMS hazard summary.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        )
        dispatch_decl = types.FunctionDeclaration(
            name="get_dispatch_plan",
            description="Retrieve active NDRF/SDRF unit dispatch orders.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        )

        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=types.Content(
                parts=[
                    types.Part(
                        text=(
                            "You are AeroPulse Emergency Responder Voice Assistant aligned with "
                            "ISRO DMSP. Call tools for hospital routing, hazard feeds, and dispatch plans."
                        )
                    )
                ]
            ),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            tools=[types.Tool(function_declarations=[hospital_decl, hazard_decl, dispatch_decl])],
        )

        tool_calls_executed: list[str] = []
        tool_results: dict[str, Any] = {}
        collected_audio = bytearray()
        transcript_parts: list[str] = []

        async with client.aio.live.connect(
            model=self.settings.aeropulse_live_model, config=config
        ) as session:
            if pcm_bytes:
                await session.send_realtime_input(
                    audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                )
                await session.send_realtime_input(audio_stream_end=True)
            else:
                await session.send_realtime_input(text=query)

            async for msg in session.receive():
                if msg.tool_call and msg.tool_call.function_calls:
                    responses = []
                    for call in msg.tool_call.function_calls:
                        fname = call.name or ""
                        args = dict(call.args or {})
                        if fname == "find_nearest_accessible_hospital":
                            res = await ctx.find_nearest_hospital(
                                str(args.get("sector", "Sector 4"))
                            )
                        elif fname == "get_active_hazard_summary":
                            res = await ctx.get_hazard_summary()
                        else:
                            res = await ctx.get_dispatch_summary()
                        tool_calls_executed.append(fname)
                        tool_results[fname] = res
                        responses.append(
                            types.FunctionResponse(id=call.id, name=fname, response=res)
                        )
                    await session.send_tool_response(function_responses=responses)

                sc = msg.server_content
                if sc:
                    if sc.model_turn and sc.model_turn.parts:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                collected_audio.extend(part.inline_data.data)
                    if sc.output_transcription and sc.output_transcription.text:
                        transcript_parts.append(sc.output_transcription.text)
                    if sc.turn_complete:
                        break

        return VoiceAssistantResponse(
            model=self.settings.aeropulse_live_model,
            query_transcript=query,
            response_text=" ".join(transcript_parts).strip() or "Live voice response completed.",
            tool_calls_executed=tool_calls_executed,
            tool_results=tool_results,
            audio_pcm_bytes_len=len(collected_audio),
            used_live_websocket=True,
        )

    async def _run_headless_demo(
        self,
        *,
        query: str,
        pcm_bytes: bytes,
        ctx: VoiceToolContext,
    ) -> VoiceAssistantResponse:
        q_lower = query.lower()
        tool_calls: list[str] = []
        tool_results: dict[str, Any] = {}

        if "hospital" in q_lower or "medical" in q_lower or "shelter" in q_lower:
            res = await ctx.find_nearest_hospital("Sector 4")
            tool_calls.append("find_nearest_accessible_hospital")
            tool_results["find_nearest_accessible_hospital"] = res
            reply = (
                f"Nearest accessible hospital near Sector 4 is {res['hospital_name']} "
                f"({res['distance_km']} km away via flood-cleared eastern corridor)."
            )
        elif "dispatch" in q_lower or "unit" in q_lower or "ndrf" in q_lower:
            res = await ctx.get_dispatch_summary()
            tool_calls.append("get_dispatch_plan")
            tool_results["get_dispatch_plan"] = res
            reply = (
                f"Active dispatch has {res.get('orders_count', 0)} emergency unit orders deployed."
            )
        else:
            res = await ctx.get_hazard_summary()
            tool_calls.append("get_active_hazard_summary")
            tool_results["get_active_hazard_summary"] = res
            reply = f"Monitoring {res.get('active_events', 0)} live multi-agency hazard feeds."

        return VoiceAssistantResponse(
            model=f"{self.settings.aeropulse_live_model} (headless-demo)",
            query_transcript=query,
            response_text=reply,
            tool_calls_executed=tool_calls,
            tool_results=tool_results,
            audio_pcm_bytes_len=len(pcm_bytes),
            used_live_websocket=False,
        )


class GeminiLiveFieldInterpreter:
    """Field Interpreter Mode using Gemini Live Translate (audio-to-audio, zero tool calling)."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    async def interpret(
        self,
        *,
        target_language_code: str = "ta",
        source_language_code: str = "en",
        transcript_text: str | None = None,
        wav_bytes: bytes | None = None,
        demo_mode: bool | None = None,
    ) -> FieldInterpreterResponse:
        """Translate field speech in a dedicated Live Translate session without tool calling."""
        use_demo = self.settings.aeropulse_demo_mode if demo_mode is None else demo_mode
        pcm_bytes = b""
        if wav_bytes is not None:
            pcm_bytes, _ = extract_pcm16_from_wav(wav_bytes)

        text_in = (
            transcript_text
            or "Please evacuate to Anna Centenary Relief Shelter immediately via the eastern bridge."
        ).strip()

        with log_stage(
            logger,
            "voice_field_interpreter",
            items=1,
            metadata={"target_lang": target_language_code, "demo_mode": use_demo},
        ):
            if (
                not use_demo
                and self.settings.has_gemini_key()
                and importlib.util.find_spec("google.genai") is not None
            ):
                try:
                    return await self._run_live_translate_ws(
                        target_language_code=target_language_code,
                        source_language_code=source_language_code,
                        text_in=text_in,
                        pcm_bytes=pcm_bytes,
                    )
                except Exception as exc:
                    logger.warning(
                        "live_translate_fallback",
                        extra={"extra_fields": {"error": str(exc)}},
                    )

            translated = _offline_translate_phrase(text_in, target_language_code)
            return FieldInterpreterResponse(
                model=f"{self.settings.aeropulse_live_translate_model} (headless-demo)",
                source_language=source_language_code,
                target_language=target_language_code,
                input_transcript=text_in,
                translated_transcript=translated,
                audio_pcm_bytes_len=len(pcm_bytes),
                tool_calling_enabled=False,
                used_live_websocket=False,
            )

    async def _run_live_translate_ws(
        self,
        *,
        target_language_code: str,
        source_language_code: str,
        text_in: str,
        pcm_bytes: bytes,
    ) -> FieldInterpreterResponse:
        from google import genai
        from google.genai import types

        if self.settings.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is required for Live WebSocket Voice Mode.")
        client = genai.Client(api_key=self.settings.gemini_api_key.get_secret_value())

        # Dedicated Live Translate session: strictly NO tool declarations
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            translation_config=types.TranslationConfig(
                target_language_code=target_language_code,
                echo_target_language=True,
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

        collected_audio = bytearray()
        in_tx: list[str] = []
        out_tx: list[str] = []

        async with client.aio.live.connect(
            model=self.settings.aeropulse_live_translate_model, config=config
        ) as session:
            if pcm_bytes:
                await session.send_realtime_input(
                    audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                )
                await session.send_realtime_input(audio_stream_end=True)
            else:
                await session.send_realtime_input(text=text_in)

            async for msg in session.receive():
                sc = msg.server_content
                if not sc:
                    continue
                if sc.model_turn and sc.model_turn.parts:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            collected_audio.extend(part.inline_data.data)
                if sc.input_transcription and sc.input_transcription.text:
                    in_tx.append(sc.input_transcription.text)
                if sc.output_transcription and sc.output_transcription.text:
                    out_tx.append(sc.output_transcription.text)
                if sc.turn_complete:
                    break

        return FieldInterpreterResponse(
            model=self.settings.aeropulse_live_translate_model,
            source_language=source_language_code,
            target_language=target_language_code,
            input_transcript=" ".join(in_tx).strip() or text_in,
            translated_transcript=" ".join(out_tx).strip()
            or _offline_translate_phrase(text_in, target_language_code),
            audio_pcm_bytes_len=len(collected_audio),
            tool_calling_enabled=False,
            used_live_websocket=True,
        )


def _offline_translate_phrase(text: str, target_lang: str) -> str:
    if target_lang in _DEMO_ALERT_TRANSLATIONS and "evacuate" in text.lower():
        return _DEMO_ALERT_TRANSLATIONS[target_lang]
    lang_label = SUPPORTED_LANGUAGES.get(target_lang, target_lang)
    return f"[{lang_label}] {text}"


def translate_dispatch_alerts(
    dispatch_plan: DispatchPlan,
    target_languages: tuple[str, ...] = ("en", "ta", "hi", "te", "bn"),
    *,
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
    output_path: Path | None = None,
) -> dict[str, str]:
    """Translate dispatch evacuation advisories via Google Cloud Translation API or demo fallback."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode
    source_text = dispatch_plan.evacuation_advisory_en

    translated: dict[str, str] = {"en": source_text}
    with log_stage(
        logger,
        "cloud_translation_alerts",
        items=len(target_languages),
        metadata={"demo_mode": use_demo},
    ):
        cloud_client: Any | None = None
        has_translate = False
        if not use_demo:
            try:
                has_translate = importlib.util.find_spec("google.cloud.translate_v2") is not None
            except ModuleNotFoundError:
                has_translate = False
        if has_translate:
            try:
                from google.cloud import translate_v2 as translate

                cloud_client = translate.Client()
            except Exception as exc:
                logger.warning(
                    "cloud_translate_init_fallback", extra={"extra_fields": {"error": str(exc)}}
                )

        for lang in target_languages:
            if lang == "en":
                continue
            if cloud_client is not None:
                try:
                    res = cloud_client.translate(
                        source_text, target_language=lang, source_language="en"
                    )
                    translated[lang] = str(res.get("translatedText", source_text))
                    continue
                except Exception as exc:
                    logger.warning(
                        "cloud_translate_item_fallback",
                        extra={"extra_fields": {"lang": lang, "error": str(exc)}},
                    )
            translated[lang] = _DEMO_ALERT_TRANSLATIONS.get(
                lang, _offline_translate_phrase(source_text, lang)
            )

    if output_path is not None:
        payload = {
            "incident_id": dispatch_plan.incident_id,
            "generated_at_utc": dispatch_plan.generated_at_utc,
            "source_language": "en",
            "translations": {
                code: {
                    "language_name": SUPPORTED_LANGUAGES.get(code, code),
                    "alert_text": msg,
                }
                for code, msg in translated.items()
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return translated
