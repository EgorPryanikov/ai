import whisper
import os
import shutil
import torch
import librosa
from openai import OpenAI
import re
import time
import subprocess

import soundfile as sf
from pydub import AudioSegment
from omnivoice import OmniVoice

os.environ["USE_HUB_KERNELS"] = "0"


def format_time(seconds: float) -> str:
    """Секунды -> HH:MM:SS,mmm (формат SRT)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt(result: dict, output_path: str) -> None:
    """Сохранить сегменты Whisper в файл SRT."""
    lines = []
    for idx, seg in enumerate(result["segments"], start=1):
        start = format_time(seg["start"])
        end = format_time(seg["end"])
        text = seg["text"].strip()
        lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def generate_txt_with_timestamps(result: dict, output_path: str) -> None:
    """Сохранить TXT с таймкодами (формат: [start --> end] text)."""
    lines = []
    for seg in result["segments"]:
        start = format_time(seg["start"])
        end = format_time(seg["end"])
        text = seg["text"].strip()
        lines.append(f"[{start} --> {end}] {text}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def translate_with_deepseek(
    txt_path: str,
    output_txt_path: str,
    output_srt_path: str,
    prompt: str = (
        "Переведи текст с английского на русский. Технические термины не переводи. "
        "Выведи ТОЛЬКО переведённый текст в том же формате (строки с таймкодами "
        "в квадратных скобках сохрани без изменений). Не добавляй никаких вводных, "
        "заключительных фраз, комментариев или пояснений."
    ),
    model: str = "claude-opus-5.5",
    base_url: str = "https://tyler-tokens.life/v1",
    api_key: str | None = None,
) -> None:
    """
    Отправить содержимое output.txt в OpenAI-совместимый эндпоинт
    (tyler-tokens.life) и сохранить перевод в TXT и SRT.
    """
    if api_key is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Не задан API-ключ. Передайте api_key=... или установите "
            "DEEPSEEK_API_KEY в окружении."
        )

    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()

    if not content.strip():
        raise ValueError(f"Файл {txt_path} пуст")

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": f"{prompt}\n\n{content}",
            }
        ],
        max_tokens=16384,   # чтобы ответ не обрезался по дефолтному лимиту
        temperature=0.2,
    )

    translated = resp.choices[0].message.content.strip()

    # Сохранить переведённый TXT как есть, без фильтрации
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(translated)

    # Построить SRT из переведённого TXT
    srt_lines = []
    idx = 1
    for line in translated.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and " --> " in line and "]" in line:
            bracket_end = line.index("]")
            time_range = line[1:bracket_end]
            text = line[bracket_end + 1:].strip()
            if text:
                srt_lines.append(str(idx))
                srt_lines.append(time_range)
                srt_lines.append(text)
                srt_lines.append("")
                idx += 1
    with open(output_srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_lines))

def video_to_text(
    video_path: str,
    model_size: str = "base",
    language: str | None = None,
    keep_audio: bool = False,
    audio_path: str = "temp_audio.wav",
    srt_path: str | None = "output.srt",
    txt_path: str | None = "output.txt",
    word_timestamps: bool = False,
) -> dict:
    # 0. Проверка входного файла
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Видеофайл не найден: {video_path}")

    # 1. Проверка наличия FFmpeg
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg не найден. Установите его: "
            "Ubuntu/Debian: sudo apt install ffmpeg | "
            "macOS: brew install ffmpeg | "
            "Windows: https://ffmpeg.org/download.html"
        )

    # 2. Извлечение аудиодорожки из MP4
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-i", video_path,
                "-vn",
                "-ar", "16000",
                "-ac", "1",
                "-c:a", "pcm_s16le",
                audio_path,
                "-y",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Ошибка FFmpeg при извлечении аудио:\n{e.stderr.decode()}")

    # 3. Транскрибация через Whisper
    try:
        model = whisper.load_model(model_size)
        result = model.transcribe(
            audio_path,
            language=language,
            fp16=False,
            word_timestamps=word_timestamps,
        )
    finally:
        # 4. Удаление временного аудио
        if not keep_audio and os.path.exists(audio_path):
            os.remove(audio_path)

    # 5. Сохранение результатов
    if srt_path:
        generate_srt(result, srt_path)
    if txt_path:
        generate_txt_with_timestamps(result, txt_path)

    return result

def parse_srt_for_dubbing(srt_path: str):
    """
    Читает SRT и возвращает список кортежей:
    [(start_sec, end_sec, text), ...]
    """
    with open(srt_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]

    # Отфильтровываем строки, которые являются только номером последовательности
    # (чистое число без таймкода)
    cleaned = []
    for ln in lines:
        if re.fullmatch(r"\d+", ln.strip()):
            continue
        cleaned.append(ln.strip())

    segments = []
    i = 0
    while i < len(cleaned) - 1:
        time_line = cleaned[i]
        text_line = cleaned[i + 1]

        # Парсим таймкод формата HH:MM:SS,mmm --> HH:MM:SS,mmm
        m = re.match(
            r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
            r"(\d{2}):(\d{2}):(\d{2}),(\d{3})",
            time_line,
        )
        if not m:
            i += 1
            continue

        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        start = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000
        end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000

        segments.append((start, end, text_line))
        i += 2

    return segments


def adjust_speed(input_wav, output_wav, factor):
    # atempo поддерживает диапазон 0.5–2.0, для выхода за пределы нужно объединять в цепочку
    filters = []
    temp = factor
    while temp > 2.0:
        filters.append("atempo=2.0")
        temp /= 2.0
    while temp < 0.5:
        filters.append("atempo=0.5")
        temp /= 0.5
    filters.append(f"atempo={temp}")
    filter_str = ",".join(filters)

    subprocess.run([
        "ffmpeg", "-i", input_wav,
        "-filter:a", filter_str,
        output_wav, "-y"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def dub_srt_with_omnivoice(
    srt_path: str,
    ref_audio: str,
    ref_text: str,
    output_result: str = "out_result.wav",
    model_name: str = "./omnivoice-model",
    device: str = "cuda:0",
    trim_seconds: float = 0,
):
    """
    1. Парсит SRT → сегменты (start, end, text)
    2. Для каждого сегмента:
       - OmniVoice генерирует озвучку
       - Сжимает до целевой длительности (end - start)
    3. Склеивает все сегменты в out_result.wav
    """
    start_time = time.perf_counter()
    print(f"Начало озвучки: {time.strftime('%H:%M:%S')}")

    # Загрузка модели один раз
    model = OmniVoice.from_pretrained(
        model_name,
        device_map=device,
        dtype=torch.float16,
    )

    segments = parse_srt_for_dubbing(srt_path)
    if not segments:
        raise ValueError("SRT не содержит валидных сегментов")

    segments_audio = []
    cursor_ms = 0

    prompt = model.create_voice_clone_prompt(
        ref_audio=ref_audio,
        ref_text=ref_text,
    )

    for idx, (start, end, text) in enumerate(segments, start=1):
        target_duration = end - start
        start_ms = int(start * 1000)
        end_ms = int(end * 1000)
        target_ms = int(target_duration * 1000)
        print(f"[{idx}/{len(segments)}] Озвучка: {text[:50]}... "
              f"(цель: {target_duration:.2f}s)")

        # 1. Генерация
        torch.cuda.empty_cache()
        audio = model.generate(text=text, voice_clone_prompt=prompt)
        torch.cuda.empty_cache()
        temp_raw = f"temp_raw_{idx}.wav"
        sf.write(temp_raw, audio[0], 24000)

        # 2. Загружаем аудио
        y, sr = librosa.load(temp_raw, sr=None)

        # Если задано ручное обрезание
        if idx >= 2 and trim_seconds > 0:
            trim_samples = int(sr * trim_seconds)
            y = y[trim_samples:]

        # 3. Удаляем тишину в НАЧАЛЕ и КОНЦЕ
        # Внутренние паузы речи сохраняются!
        y_trimmed, trim_range = librosa.effects.trim(
            y,
            top_db=35,
            frame_length=1024,
            hop_length=256
        )

        temp_clean = f"temp_clean_{idx}.wav"
        sf.write(temp_clean, y_trimmed, sr)

        seg_audio = AudioSegment.from_file(
            temp_clean,
            format="wav"
        )

        # 4. Подгоняем уже очищенное аудио под тайминг SRT
        actual_duration = len(seg_audio) / 1000.0
        MAX_SPEED_CHANGE = 0.3   # максимум ±30%

        if actual_duration > 0 and target_duration > 0:
            # желаемый коэффициент, чтобы точно попасть в target_duration
            speed_factor = actual_duration / target_duration

            # ограничиваем: не быстрее 1.2 и не медленнее 1/1.2 ≈ 0.8333
            min_factor = 1.0 / (1.0 + MAX_SPEED_CHANGE)   # 0.8333...
            max_factor = 1.0 + MAX_SPEED_CHANGE           # 1.2

            if speed_factor < min_factor:
                speed_factor = min_factor
            elif speed_factor > max_factor:
                speed_factor = max_factor

            if abs(speed_factor - 1.0) > 0.001:
                temp_fast = f"temp_fast_{idx}.wav"
                adjust_speed(temp_clean, temp_fast, speed_factor)
                seg_audio = AudioSegment.from_file(temp_fast, format="wav")
                os.remove(temp_fast)
                print(
                    f"    Скорость x{speed_factor:.3f}: "
                    f"{actual_duration:.2f}s → {len(seg_audio) / 1000:.2f}s"
                )


        # 5. Точное выравнивание длительности
        if len(seg_audio) > target_ms:
            seg_audio = seg_audio[:target_ms]
        elif len(seg_audio) < target_ms:
            seg_audio += AudioSegment.silent(duration=target_ms - len(seg_audio))

        # 6. Удаляем временные файлы
        os.remove(temp_raw)
        os.remove(temp_clean)

        # 7. Склейка по таймкодам
        gap_before_ms = start_ms - cursor_ms

        if gap_before_ms > 0:
            segments_audio.append(AudioSegment.silent(duration=gap_before_ms))

        segments_audio.append(seg_audio)
        cursor_ms = max(cursor_ms, start_ms) + len(seg_audio)

    # после цикла
    combined = sum(segments_audio, AudioSegment.empty())
    elapsed = time.perf_counter() - start_time
    combined.export(output_result, format="wav")
    print(f"Готово: {output_result}")
    print(f"Общее время работы: {elapsed:.2f} с ({elapsed / 60:.2f} мин)")

# Пример использования
if __name__ == "__main__":
    # result = video_to_text(
    #     video_path="/content/video.mp4",
    #     model_size="small",
    #     language="en",
    #     keep_audio=False,
    #     srt_path="output.srt",
    #     txt_path="output.txt",
    #     word_timestamps=False,
    # )
    
    # for seg in result["segments"]:
    #     print(f"[{format_time(seg['start'])} --> {format_time(seg['end'])}] {seg['text'].strip()}")
    
    # # + перевод через tyler-tokens.life
    # translate_with_deepseek(
    #     txt_path="output.txt",
    #     output_txt_path="output_ru.txt",
    #     output_srt_path="output_ru.srt",
    #     model="claude-opus-5.5",
    #     base_url="https://tyler-tokens.life/v1",
    #     api_key="sk-tyl-8b18cba065f5e47ba4256ec827a6d054976dabb52c172558",  # лучше через env
    # )
    # print("Перевод сохранён: output_ru.txt, output_ru.srt")

    dub_srt_with_omnivoice(
        srt_path="output_ru.srt",
        ref_audio="ref.wav",
        ref_text="Thank you for your investment into the Spring Boot Microservices course."
                 "Well, this course is not just a course, and I would like to tell you that this is a complete experience.",
        output_result="/content/out_result.wav",
        model_name="k2-fsa/OmniVoice"
    )
