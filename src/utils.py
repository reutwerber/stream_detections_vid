def ms_to_hhmmss_ms(ms: float) -> str:
    total_ms = int(round(ms))
    hours = total_ms // 3_600_000
    minutes = (total_ms // 60_000) % 60
    seconds = (total_ms // 1_000) % 60
    millis = total_ms % 1_000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
